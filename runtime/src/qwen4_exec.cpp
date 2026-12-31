#include "qwen4.h"

#include <ace.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/registry.h"

namespace agserve::runtime {

namespace {

using core::ComputeModule;
using core::OpCall;
using core::OpCode;
using core::Status;
using core::StatusCode;

float Iq4NlCode(int i) {
    static const float code[16] = {
        -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
        1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f,
    };
    return code[i];
}

// ---------------------------------------------------------------------------
// Optional per-phase timing (Q4_EXEC_TIMING=1). Accumulates wall time of the
// major executor phases across waves and prints one line per wave, so a
// decode step's cost can be attributed (attention vs MoE vs copies vs head).
// Note: with async launch enabled, GPU phases measure enqueue time only.
// ---------------------------------------------------------------------------
struct PhaseTiming {
    // Field order matches the print order in RunWave; `wave` comes last so the
    // long integer does not shift the double offsets.
    double upload = 0, embed = 0, ple = 0, hcsub_attn = 0, attn_core = 0,
           inject = 0, hcsub_ffn = 0, moe = 0, moe_router = 0, moe_slice_gpu = 0,
           moe_slice_cpu = 0, moe_copy = 0, moe_merge = 0, head = 0, total = 0;
    double moe_slice_gpu_gu = 0, moe_slice_gpu_down = 0;  // hot-slice kind split
    long wave = 0;
};

PhaseTiming& Pt() {
    static PhaseTiming t;
    return t;
}

bool TimingOn() {
    static bool on = [] {
        const char* e = std::getenv("Q4_EXEC_TIMING");
        return e && std::atoi(e) == 1;
    }();
    return on;
}

struct PhaseClock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double* acc;
    explicit PhaseClock(double* a) : acc(a) {}
    ~PhaseClock() {
        *acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

double g_op_time[32] = {0};
long g_op_count[32] = {0};

void DequantIq4NlRow(const uint8_t* src, float* dst, int n_heads, int head_dim) {
    int blocks = head_dim / 32;
    int row_bytes = blocks * 18;
    for (int h = 0; h < n_heads; ++h) {
        const uint8_t* row = src + h * row_bytes;
        float* out = dst + h * head_dim;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 18;
            unsigned short bits = static_cast<unsigned short>(p[0] | (p[1] << 8));
            float d = ace_detail_f16_to_f32(bits);
            for (int j = 0; j < 16; ++j) {
                out[b * 32 + j] = d * Iq4NlCode(p[2 + j] & 15);
                out[b * 32 + 16 + j] = d * Iq4NlCode(p[2 + j] >> 4);
            }
        }
    }
}

void PleHashRows(const Qwen4Config& cfg, const std::vector<int32_t>& tokens,
                 const std::array<int32_t, 2>& ctx, uint32_t* out) {
    const int n = static_cast<int>(tokens.size());
    const int c = 2;
    const int ngram = 3;
    const int heads_per = 8;
    const int n_heads = 16;
    int eos = cfg.ple_eos;
    std::vector<int32_t> hist(static_cast<size_t>(c) + n);
    hist[0] = ctx[0];
    hist[1] = ctx[1];
    for (int i = 0; i < n; ++i) hist[static_cast<size_t>(c + i)] = tokens[static_cast<size_t>(i)];
    for (int i = 0; i < n; ++i) {
        int p = c + i;
        int64_t sh[3];
        for (int s = 0; s < ngram; ++s) {
            bool ok = p - s >= 0;
            for (int q = p - s; ok && q < p; ++q) {
                if (hist[static_cast<size_t>(q)] == eos) ok = false;
            }
            sh[s] = ok ? hist[static_cast<size_t>(p - s)] : eos;
        }
        for (int g = 2; g <= ngram; ++g) {
            uint64_t mixed = static_cast<uint64_t>(sh[0]) * cfg.ple_multipliers[0];
            for (int pos = 1; pos < g; ++pos) {
                mixed ^= static_cast<uint64_t>(sh[pos]) * cfg.ple_multipliers[pos];
            }
            for (int hh = 0; hh < heads_per; ++hh) {
                int head = (g - 2) * heads_per + hh;
                out[static_cast<size_t>(i) * n_heads + head] = static_cast<uint32_t>(
                    mixed % cfg.ple_vocab_sizes[static_cast<size_t>(head)] +
                    cfg.ple_offsets[static_cast<size_t>(head)]);
            }
        }
    }
}

// Map core::QuantFormat to the internal format ids used by the gemm and MoE
// device kernels.
int ToKernelFmt(core::QuantFormat f) {
    switch (f) {
        case core::QuantFormat::kQ8_0: return 0;
        case core::QuantFormat::kQ4_0: return 1;
        case core::QuantFormat::kQ4_K: return 2;
        case core::QuantFormat::kQ5_K: return 3;
        case core::QuantFormat::kQ6_K: return 4;
        case core::QuantFormat::kQ5_0: return 5;
        case core::QuantFormat::kIQ4_XS: return 6;
        case core::QuantFormat::kIQ4_NL: return 7;
        case core::QuantFormat::kBF16: return 8;
        default: return -1;
    }
}

}  // namespace

Status Qwen4Executor::Alloc(int dev, size_t bytes, std::unique_ptr<DeviceBuffer>* out) {
    Status st;
    *out = DeviceBuffer::Allocate(Dev(dev), bytes, &st);
    return st;
}

Status Qwen4Executor::CallOp(int dev, OpCode op, const void* args) {
    auto* reg = &core::ModuleRegistry::Instance();
    ComputeModule* mod = reg->ModuleForOp(op);
    if (!mod) {
        return Status::Error(StatusCode::kFailedPrecondition,
                             std::string("missing compute module for ") + core::OpCodeName(op));
    }
    OpCall call;
    call.op = op;
    call.device = reinterpret_cast<core::DeviceHandle>(Dev(dev).handle);
    call.args = args;
    if (TimingOn()) {
        auto t0 = std::chrono::steady_clock::now();
        Status st = mod->Execute(call);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int oi = static_cast<int>(op);
        if (oi >= 0 && oi < 32) {
            g_op_time[oi] += dt;
            g_op_count[oi] += 1;
        }
        return st;
    }
    return mod->Execute(call);
}

Status Qwen4Executor::WeightBuffer(int dev, const Q4Tensor& w, const DeviceBuffer** out) {
    if (w.buf) {
        *out = w.buf.get();
        return Status::Ok();
    }
    if (!w.host) {
        return Status::Error(StatusCode::kInternal, "Qwen4 tensor has neither device nor host data");
    }
    // Host-resident weight: stage it into the next slot of the owning device's
    // staging pool. Round-robin keeps simultaneously-needed weights (staged by
    // consecutive calls) in distinct buffers; each slot grows on demand to the
    // largest tensor that has used it.
    Workspace& wsd = ws_[static_cast<size_t>(dev)];
    const int slot = wsd.weight_stage_idx % Workspace::kWeightStagePool;
    ++wsd.weight_stage_idx;
    std::unique_ptr<DeviceBuffer>& stage = wsd.weight_pool[slot];
    if (!stage || stage->bytes() < w.host_bytes) {
        Status st;
        stage = DeviceBuffer::Allocate(Dev(dev), w.host_bytes, &st);
        if (!stage) return st;
    }
    Status st = stage->Upload(w.host, w.host_bytes);
    if (!st.ok()) return st;
    *out = stage.get();
    return Status::Ok();
}

Status Qwen4Executor::StagedInt32(int dev, const std::vector<int32_t>& values,
                                  const DeviceBuffer** out) {
    if (values.empty()) {
        return Status::Error(StatusCode::kInvalidArgument, "empty staged int32 list");
    }
    const size_t bytes = values.size() * sizeof(int32_t);
    Workspace& wsd = ws_[static_cast<size_t>(dev)];
    if (!wsd.int_stage || wsd.int_stage->bytes() < bytes) {
        Status st;
        wsd.int_stage = DeviceBuffer::Allocate(Dev(dev), bytes, &st);
        if (!wsd.int_stage) return st;
    }
    Status st = wsd.int_stage->Upload(values.data(), bytes);
    if (!st.ok()) return st;
    *out = wsd.int_stage.get();
    return Status::Ok();
}

Status Qwen4Executor::RunGemm(int m, int n, int k, const Q4Tensor& w,
                              const DeviceBuffer& x, DeviceBuffer* y) {
    int dev = w.device;
    Workspace& wsd = ws_[static_cast<size_t>(dev)];
    const DeviceBuffer* weight = nullptr;
    Status ws = WeightBuffer(dev, w, &weight);
    if (!ws.ok()) return ws;
    core::GemmArgs args;
    args.x = x.handle();
    args.weight = weight->handle();
    args.bias = wsd.zero_bias->handle();
    args.y = y->handle();
    args.scratch = wsd.scratch->handle();
    args.xq = wsd.gemm_xq->handle();
    args.xs = wsd.gemm_xs->handle();
    args.xsum = wsd.gemm_xsum->handle();
    args.m = m;
    args.n = n;
    args.k = k;
    args.scratch_elems = wsd.scratch_floats;
    args.format = w.format;
    // Reuse the int8 activation quantization produced by the previous GEMM
    // when this call reads the exact same input buffer/shape on the same
    // device (e.g. GDN/QSA input projections, HC down+inject, shared expert).
    if (w.format == core::QuantFormat::kQ8_0 && m >= 16 && k <= 8192 && (k % 256) == 0 &&
        wsd.gemm_xq && wsd.gemm_xs && wsd.gemm_xsum) {
        core::BufferHandle xh = x.handle();
        if (xq_valid_ && xq_dev_ == dev && xq_m_ == m && xq_k_ == k && xq_x_ == xh) {
            args.xq_reuse = 1;
        }
        xq_valid_ = true;
        xq_dev_ = dev;
        xq_m_ = m;
        xq_k_ = k;
        xq_x_ = xh;
    }
    return CallOp(dev, OpCode::kGemm, &args);
}

Status Qwen4Executor::RunEmbed(int m, const DeviceBuffer& tokens, DeviceBuffer* out) {
    const DeviceBuffer* emb = nullptr;
    Status st = WeightBuffer(0, model_.token_embd, &emb);
    if (!st.ok()) return st;
    core::EmbeddingArgs args;
    args.token_ids = tokens.handle();
    args.weight = emb->handle();
    args.out = out->handle();
    args.n_tokens = m;
    args.vocab = model_.cfg.vocab;
    args.dim = model_.cfg.hidden;
    args.format = model_.token_embd.format;
    return CallOp(0, OpCode::kEmbedding, &args);
}

Status Qwen4Executor::EmbedIds(const DeviceBuffer& token_ids, int n_tokens, DeviceBuffer* out) {
    return RunEmbed(n_tokens, token_ids, out);
}

Status Qwen4Executor::OutputLogits(int rows, const DeviceBuffer& x, DeviceBuffer* logits) {
    return RunGemm(rows, model_.cfg.vocab, model_.cfg.hidden, model_.output, x, logits);
}

Status Qwen4Executor::SetMropeTable(int slot, const std::vector<int32_t>& table) {
    if (ws_.empty() || !ws_[0].mrope_table) {
        return Status::Error(StatusCode::kFailedPrecondition, "Qwen4 mrope workspace missing");
    }
    if (slot < 0 || slot >= max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 mrope slot out of range");
    }
    const size_t cells = static_cast<size_t>(model_.cfg.max_positions) * 3;
    if (table.size() != cells) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 mrope table size mismatch");
    }
    const size_t bytes = cells * sizeof(int32_t);
    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    auto view = ws_[0].mrope_table->View(static_cast<size_t>(slot) * bytes, bytes);
    if (!view) return Status::Error(StatusCode::kInternal, "Qwen4 mrope table view failed");
    Status st = view->Upload(table.data(), bytes);
    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    if (!st.ok()) return st;
    if (slot_has_mrope_.size() < static_cast<size_t>(max_seqs_)) {
        slot_has_mrope_.resize(static_cast<size_t>(max_seqs_), 0);
    }
    slot_has_mrope_[static_cast<size_t>(slot)] = 1;
    return Status::Ok();
}

void Qwen4Executor::ClearMropeSlot(int slot) {
    if (slot < 0 || slot >= max_seqs_) return;
    if (slot_has_mrope_.size() > static_cast<size_t>(slot)) {
        slot_has_mrope_[static_cast<size_t>(slot)] = 0;
    }
}

Status Qwen4Executor::EnableTapCapture(const std::vector<int32_t>& tap_layers) {
    tap_layers_ = tap_layers;
    layer_tap_slot_.assign(static_cast<size_t>(model_.cfg.n_layers), -1);
    tap_count_ = static_cast<int>(tap_layers.size());
    for (size_t i = 0; i < tap_layers.size(); ++i) {
        const int32_t l = tap_layers[i];
        if (l < 0 || l >= model_.cfg.n_layers) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "Qwen4 tap layer out of range");
        }
        layer_tap_slot_[static_cast<size_t>(l)] = static_cast<int32_t>(i);
    }
    if (tap_count_ == 0) return Status::Ok();
    if (ws_.empty()) return Status::Error(StatusCode::kInternal, "Qwen4 workspace missing");
    const size_t bytes = static_cast<size_t>(tap_count_) *
                         static_cast<size_t>(max_tokens_) *
                         static_cast<size_t>(model_.cfg.hidden) * sizeof(float);
    return Alloc(0, bytes, &ws_[0].taps);
}

core::Result<std::unique_ptr<Qwen4Executor>> Qwen4Executor::Create(
    const Qwen4Model& model, const Qwen4Placement& place, int max_tokens,
    int max_seqs, int max_blocks_per_seq, int kv_block_size,
    const Qwen4KvCache& kv) {
    if (place.devices.empty()) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 executor requires a device");
    }
    // Asynchronous launch mode is the default: kernels are enqueued on
    // per-device fast streams and the host only syncs at buffer readback or
    // copy points, removing the per-launch round trip that dominates
    // small-batch decode on GPU devices. AGSERVE_ASYNC_LAUNCH=0 opts out for
    // debugging.
    {
        bool want_async = true;
        if (const char* async_env = std::getenv("AGSERVE_ASYNC_LAUNCH")) {
            want_async = (std::atoi(async_env) != 0);
        }
        modules::EnableAsyncLaunch(want_async);
    }
    auto exec = std::unique_ptr<Qwen4Executor>(new Qwen4Executor(model, place, kv));
    if (model.ple_device < 0 ||
        static_cast<size_t>(model.ple_device) >= place.devices.size()) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 invalid PLE device index");
    }
    exec->ple_dev_ = model.ple_device;
    exec->max_tokens_ = max_tokens;
    exec->max_seqs_ = max_seqs;
    // Speculative verify windows sample up to 32 rows of logits in one wave,
    // independent of the concurrent-sequence limit.
    exec->max_logit_rows_ = std::max(max_seqs, 32);
    exec->max_blocks_per_seq_ = max_blocks_per_seq;
    exec->block_size_ = kv_block_size;
    const Qwen4Config& cfg = model.cfg;
    exec->width_cap_ = std::min<int>(cfg.idx_top_k + cfg.idx_block - 1, cfg.max_positions);
    int idx_pooled_rows = (cfg.max_positions + cfg.idx_block - 1) / cfg.idx_block + 2;
    exec->tail_offset_ = 0;
    exec->dead_offset_ = 3 * cfg.idx_dim;
    exec->pooled_offset_ = 4 * cfg.idx_dim;
    exec->pooled_stride_ = cfg.idx_dim;
    exec->idx_state_stride_ = exec->pooled_offset_ + idx_pooled_rows * cfg.idx_dim;
    exec->gdn_state_stride_ = cfg.gdn_hv * cfg.gdn_s * cfg.gdn_s;
    exec->gdn_hist_stride_ = cfg.gdn_conv_dim * 3;
    exec->ple_hist_stride_ = cfg.hc_dim * 9;
    exec->qsa_ord_.assign(model.layers.size(), -1);
    exec->gdn_ord_.assign(model.layers.size(), -1);
    for (int l = 0; l < cfg.n_layers; ++l) {
        if (model.layers[static_cast<size_t>(l)].is_qsa) {
            exec->qsa_ord_[static_cast<size_t>(l)] = static_cast<int>(exec->qsa_layers_.size());
            exec->qsa_layers_.push_back(l);
        } else {
            exec->gdn_ord_[static_cast<size_t>(l)] = static_cast<int>(exec->gdn_layers_.size());
            exec->gdn_layers_.push_back(l);
        }
    }
    // MTP block (appended at index cfg.n_layers) is a QSA layer with its own
    // KV cache layer and indexer state, addressed by ordinal mtp_qsa_ord_.
    if (model.has_mtp && model.layers.size() > static_cast<size_t>(cfg.n_layers)) {
        exec->mtp_qsa_ord_ = static_cast<int>(exec->qsa_layers_.size());
        exec->qsa_ord_[static_cast<size_t>(cfg.n_layers)] = exec->mtp_qsa_ord_;
        exec->qsa_layers_.push_back(cfg.n_layers);
    }

    int M = max_tokens;
    int nb = max_seqs;
    int D = cfg.hidden;
    int HC = cfg.hc_dim;
    int rank = cfg.hc_rank;
    int gdn_val = cfg.gdn_hv * cfg.gdn_s;
    int qsa_out_dim = cfg.qsa_heads * cfg.qsa_head_dim;
    int idx_heads_dim = cfg.idx_heads * cfg.idx_dim;
    exec->ws_.resize(place.devices.size());
    auto alloc_ws = [&](int dev, Workspace& w) -> Status {
    auto A = [&](size_t bytes, std::unique_ptr<DeviceBuffer>* dst) -> Status {
        return exec->Alloc(dev, bytes, dst);
    };
    auto F = [&](size_t elems, std::unique_ptr<DeviceBuffer>* dst) -> Status {
        return A(elems * sizeof(float), dst);
    };
    auto I = [&](size_t elems, std::unique_ptr<DeviceBuffer>* dst) -> Status {
        return A(elems * sizeof(int32_t), dst);
    };
    Status st;
    if (!(st = I(M, &w.tokens)).ok()) return st;
    if (!(st = I(M, &w.positions)).ok()) return st;
    if (!(st = I(M, &w.mrope_base)).ok()) return st;
    if (!(st = I(M, &w.embed_rows)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * D, &w.embed_override)).ok()) return st;
    if (!(st = I(static_cast<size_t>(nb) * static_cast<size_t>(cfg.max_positions) * 3,
                 &w.mrope_table)).ok()) return st;
    if (!(st = I(M, &w.seq_ids)).ok()) return st;
    if (!(st = I(static_cast<size_t>(M) * std::max(1, max_blocks_per_seq), &w.block_table)).ok()) return st;
    if (!(st = I(M, &w.token_state_slot)).ok()) return st;
    if (!(st = I(M, &w.token_local)).ok()) return st;
    if (!(st = I(nb, &w.seq_state_slot)).ok()) return st;
    if (!(st = I(nb, &w.seq_tok_start)).ok()) return st;
    if (!(st = I(nb, &w.seq_tok_count)).ok()) return st;

    if (!(st = F(static_cast<size_t>(M) * D, &w.x)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * HC, &w.h)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * HC, &w.hn)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * rank, &w.t)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * HC, &w.u)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.hc, &w.raw)).ok()) return st;
    // `y` also holds the GDN pre-projection output (hv*S, larger than D).
    if (!(st = F(static_cast<size_t>(M) * std::max(D, gdn_val), &w.y)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * D, &w.mixer_out)).ok()) return st;

    if (!(st = F(static_cast<size_t>(M) * cfg.gdn_conv_dim, &w.qkv)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * gdn_val, &w.z)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.gdn_conv_dim, &w.gdn_h)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * gdn_val, &w.oc)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.gdn_hv, &w.gate)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.gdn_hv, &w.beta)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * 2 * cfg.gdn_hv, &w.ba)).ok()) return st;

    if (!(st = F(static_cast<size_t>(M) * qsa_out_dim * 2, &w.q_full)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.qsa_kv_heads * cfg.qsa_head_dim, &w.k_raw)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.qsa_kv_heads * cfg.qsa_head_dim, &w.v_raw)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * qsa_out_dim, &w.q)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.qsa_kv_heads * cfg.qsa_head_dim, &w.k)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * idx_heads_dim, &w.idx_q_raw)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.idx_dim, &w.idx_k_raw)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * idx_heads_dim, &w.idx_q)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.idx_dim, &w.idx_mean)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * (max_blocks_per_seq + 1), &w.idx_scores)).ok()) return st;
    if (!(st = I(static_cast<size_t>(M) * exec->width_cap_, &w.ids)).ok()) return st;
    if (!(st = I(M, &w.n_ids)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.qsa_heads * exec->width_cap_, &w.attn_w)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * qsa_out_dim, &w.qsa_out)).ok()) return st;

    if (!(st = F(static_cast<size_t>(M) * cfg.n_experts, &w.router_logits)).ok()) return st;
    if (!(st = F(M, &w.shared_logits)).ok()) return st;
    if (!(st = I(static_cast<size_t>(M) * cfg.top_k, &w.moe_idx)).ok()) return st;
    // Split-K partial-sum scratch for the GPU expert GEMVs. Fixed capacity
    // (core::kMoeScratchFloats) covers the worst case for m <= kMoeSplitCapM;
    // larger batches use the plain single-pass kernel and never touch it.
    if (!(st = F(core::kMoeScratchFloats, &w.moe_scratch)).ok()) return st;
    // Chunked expert-GEMV buffers (see RunMoe): a long batch is processed in
    // kMoeMaxChunkM-token chunks; chunk c writes its tokens at fixed row
    // offset c*kMoeMaxChunkM (even for the short last chunk — kernels guard
    // `t < M` so the tail rows are never written), so capacity must cover
    // ceil(max_tokens/kMoeMaxChunkM)*kMoeMaxChunkM rows. RunMoe builds
    // per-chunk views with ace_buffer_offset so each dispatch sees a buffer
    // whose data pointer starts at the chunk.
    // moe_chunk_buf[0..4] = {moe_w, sg, gu, act, ye}. The router (kind 0)
    // writes moe_w/sg per chunk into buf[0]/buf[1], and the full-batch merge
    // reads them back with the same c*kMoeMaxChunkM layout, so both are
    // chunk-stride sized (not M).
    const size_t kChunkRows =
        (static_cast<size_t>(M) + core::kMoeMaxChunkM - 1) / core::kMoeMaxChunkM *
        static_cast<size_t>(core::kMoeMaxChunkM);
    if (!(st = F(kChunkRows * cfg.top_k, &w.moe_chunk_buf[0])).ok()) return st;
    if (!(st = F(kChunkRows, &w.moe_chunk_buf[1])).ok()) return st;
    if (!(st = F(kChunkRows * cfg.top_k * 2 * cfg.inter, &w.moe_chunk_buf[2])).ok()) return st;
    if (!(st = F(kChunkRows * cfg.top_k * cfg.inter, &w.moe_chunk_buf[3])).ok()) return st;
    if (!(st = F(kChunkRows * cfg.top_k * D, &w.moe_chunk_buf[4])).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.inter, &w.sh_g)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.inter, &w.sh_u)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.inter, &w.sh_a)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * D, &w.sh_y)).ok()) return st;

    // PLE workspace lives on the PLE device only (it may be a CPU or a second
    // GPU in multi-device runs).
    if (dev == exec->ple_dev_) {
        if (!(st = F(static_cast<size_t>(M) * cfg.ple_dim, &w.ple_emb)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.ple_key)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * D, &w.ple_val)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.ple_gv)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.ple_gvn)).ok()) return st;
        if (!(st = I(static_cast<size_t>(M) * 16, &w.ple_rows)).ok()) return st;
    }

    // MTP scratch sized for batched prompt prefill (up to M rows); the MTP
    // draft block always runs on the main device.
    if (model.has_mtp && dev == 0) {
        if (!(st = F(static_cast<size_t>(HC), &w.mtp_r)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.mtp_hn)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * D, &w.mtp_en)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * D, &w.mtp_e2)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.mtp_h2)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.mtp_h2a)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.mtp_gx)).ok()) return st;
        if (!(st = I(static_cast<size_t>(M) * cfg.hc, &w.mtp_gidx)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * HC, &w.mtp_hsave)).ok()) return st;
        if (!(st = F(static_cast<size_t>(HC), &w.mtp_out)).ok()) return st;
        if (!(st = F(static_cast<size_t>(nb) * HC, &w.slot_resid)).ok()) return st;
        if (!(st = F(static_cast<size_t>(nb) * HC, &w.slot_resid_save)).ok()) return st;
    }

    // Split-K partials for dense GEMMs only need a few times the GEMM output
    // size; cap the buffer so large max_tokens settings stay bounded.
    int64_t scratch_floats = 16384;
    if (M > 1) {
        int64_t want = static_cast<int64_t>(M) * 2048;
        if (want > 4 * 1024 * 1024) want = 4 * 1024 * 1024;
        if (want > scratch_floats) scratch_floats = want;
    }
    w.scratch_floats = scratch_floats;
    if (!(st = F(static_cast<size_t>(scratch_floats), &w.scratch)).ok()) return st;
    {
        const size_t qk_max = 8192;
        const size_t qblocks = qk_max / 32;
        if (!(st = A(static_cast<size_t>(M) * qk_max, &w.gemm_xq)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * qblocks, &w.gemm_xs)).ok()) return st;
        if (!(st = F(static_cast<size_t>(M) * qblocks, &w.gemm_xsum)).ok()) return st;
    }
    if (!(st = F(cfg.vocab, &w.zero_bias)).ok()) return st;
    st = w.zero_bias->Zero();
    if (!st.ok()) return st;
    if (!(st = F(static_cast<size_t>(exec->max_logit_rows_) * cfg.vocab, &w.logits)).ok()) return st;
    if (!(st = F(static_cast<size_t>(exec->max_logit_rows_) * D, &w.head_in)).ok()) return st;
    if (dev == 0 && model.hot_cold_experts) {
        if (!(st = F(static_cast<size_t>(M) * cfg.top_k * D, &w.ye_other)).ok()) return st;
    }
    return Status::Ok();
    };
    for (size_t d = 0; d < exec->ws_.size(); ++d) {
        Status st = alloc_ws(static_cast<int>(d), exec->ws_[d]);
        if (!st.ok()) return st;
    }

    // Persistent recurrent state: one contiguous buffer per layer on the main
    // device, slots indexed by `slot * stride` to match the compute kernels.
    Workspace& w = exec->ws_[0];
    exec->slot_has_mrope_.assign(static_cast<size_t>(max_seqs), 0);
    Status st;
    auto F = [&](size_t elems, std::unique_ptr<DeviceBuffer>* dst) -> Status {
        return exec->Alloc(0, elems * sizeof(float), dst);
    };
    for (size_t l = 0; l < exec->gdn_layers_.size(); ++l) {
        std::unique_ptr<DeviceBuffer> s, h;
        if (!(st = F(static_cast<size_t>(nb) * exec->gdn_state_stride_, &s)).ok()) return st;
        if (!(st = s->Zero()).ok()) return st;
        if (!(st = F(static_cast<size_t>(nb) * exec->gdn_hist_stride_, &h)).ok()) return st;
        if (!(st = h->Zero()).ok()) return st;
        w.gdn_state.push_back(std::move(s));
        w.gdn_hist.push_back(std::move(h));
    }
    for (size_t l = 0; l < exec->qsa_layers_.size(); ++l) {
        std::unique_ptr<DeviceBuffer> s;
        if (!(st = F(static_cast<size_t>(nb) * exec->idx_state_stride_, &s)).ok()) return st;
        if (!(st = s->Zero()).ok()) return st;
        w.idx_state.push_back(std::move(s));
    }
    // PLE recurrent state lives on the PLE device (with the PLE weights).
    Workspace& pw = exec->ws_[static_cast<size_t>(exec->ple_dev_)];
    if (!(st = exec->Alloc(exec->ple_dev_,
                           static_cast<size_t>(nb) * exec->ple_hist_stride_ * sizeof(float),
                           &pw.ple_hist)).ok()) return st;
    if (!(st = pw.ple_hist->Zero()).ok()) return st;
    if (model.has_mtp) {
        // Single-slot backups for speculative rollback (slot state is saved
        // before a verify window and restored on rejection).
        for (size_t l = 0; l < exec->gdn_layers_.size(); ++l) {
            std::unique_ptr<DeviceBuffer> s, h;
            if (!(st = F(static_cast<size_t>(exec->gdn_state_stride_), &s)).ok()) return st;
            if (!(st = F(static_cast<size_t>(exec->gdn_hist_stride_), &h)).ok()) return st;
            w.bak_gdn_state.push_back(std::move(s));
            w.bak_gdn_hist.push_back(std::move(h));
        }
        for (size_t l = 0; l < exec->qsa_layers_.size(); ++l) {
            std::unique_ptr<DeviceBuffer> s;
            if (!(st = F(static_cast<size_t>(exec->idx_state_stride_), &s)).ok()) return st;
            w.bak_idx_state.push_back(std::move(s));
        }
        if (!(st = exec->Alloc(exec->ple_dev_,
                               static_cast<size_t>(exec->ple_hist_stride_) * sizeof(float),
                               &pw.bak_ple_hist)).ok()) return st;
        if (!(st = w.slot_resid->Zero()).ok()) return st;
        if (!(st = w.slot_resid_save->Zero()).ok()) return st;
    }
    return std::unique_ptr<Qwen4Executor>(std::move(exec));
}

core::Result<std::unique_ptr<Qwen4Executor>> Qwen4Executor::Create(
    const Qwen4Model& model, const AceDeviceRef& dev, int max_tokens,
    int max_seqs, int max_blocks_per_seq, int kv_block_size,
    const Qwen4KvCache& kv) {
    Qwen4Placement place;
    place.devices.push_back(&dev);
    return Create(model, place, max_tokens, max_seqs, max_blocks_per_seq, kv_block_size, kv);
}

void Qwen4Executor::ResetSlot(int slot) {
    if (slot < 0 || slot >= max_seqs_) return;
    auto zero_elems = [](DeviceBuffer& b, int64_t stride, int slot_index) {
        const size_t bytes = static_cast<size_t>(stride) * sizeof(float);
        (void)b.ZeroRange(static_cast<size_t>(slot_index) * bytes, bytes);
    };
    Workspace& w = ws_[0];
    for (auto& b : w.gdn_state) if (b) zero_elems(*b, gdn_state_stride_, slot);
    for (auto& b : w.gdn_hist) if (b) zero_elems(*b, gdn_hist_stride_, slot);
    for (auto& b : w.idx_state) if (b) zero_elems(*b, idx_state_stride_, slot);
    Workspace& pw = ws_[static_cast<size_t>(ple_dev_)];
    if (pw.ple_hist) zero_elems(*pw.ple_hist, ple_hist_stride_, slot);
}

Status Qwen4Executor::PreparePleEmbeddings(const std::vector<int32_t>& tokens,
                                           const std::vector<int32_t>& state_slots,
                                           std::vector<Qwen4SlotState>& slots) {
    int m = static_cast<int>(tokens.size());
    const Qwen4Config& cfg = model_.cfg;
    const int pdev = ple_dev_;
    Workspace& pw = ws_[static_cast<size_t>(pdev)];
    // Hash the n-gram rows (16 per token) on the host; the per-slot context
    // advances identically regardless of where the table is gathered.
    std::vector<int32_t> rows(static_cast<size_t>(m) * 16);
    std::vector<int32_t> one(1);
    for (int t = 0; t < m; ++t) {
        int slot = state_slots[static_cast<size_t>(t)];
        if (slot < 0 || slot >= static_cast<int>(slots.size())) {
            return Status::Error(StatusCode::kInternal, "invalid PLE state slot");
        }
        auto& ctx = slots[static_cast<size_t>(slot)].ple_ctx;
        one[0] = tokens[static_cast<size_t>(t)];
        uint32_t r[16];
        PleHashRows(cfg, one, ctx, r);
        for (int h = 0; h < 16; ++h) {
            rows[static_cast<size_t>(t) * 16 + static_cast<size_t>(h)] =
                static_cast<int32_t>(r[h]);
        }
        ctx[0] = ctx[1];
        ctx[1] = one[0];
    }
    if (model_.ple_table_dev) {
        // Device-resident table: upload the row ids and gather/dequantize on
        // the PLE device (kind 3 of the per_layer_embedding module).
        if (!pw.ple_rows || pw.ple_rows->bytes() < rows.size() * sizeof(int32_t)) {
            return Status::Error(StatusCode::kInternal, "Qwen4 PLE row buffer missing");
        }
        AGSERVE_RETURN_IF_ERROR(pw.ple_rows->Upload(rows.data(), rows.size() * sizeof(int32_t)));
        core::PerLayerEmbeddingArgs args;
        args.table = model_.ple_table_dev->handle();
        args.rows = pw.ple_rows->handle();
        args.emb = pw.ple_emb->handle();
        args.m = m;
        args.d = cfg.ple_dim;
        args.hc = cfg.hc;
        args.kind = 3;
        return CallOp(pdev, OpCode::kPerLayerEmbedding, &args);
    }
    // Host-resident table (CPU PLE, or a GPU without room for the 11.5 GiB
    // table): gather and dequantize the IQ4_NL rows on the host, then upload
    // the [m, ple_dim] matrix to the PLE device.
    std::vector<float> emb(static_cast<size_t>(m) * cfg.ple_dim);
    const uint8_t* base = model_.collection->Data(model_.ple_embeddings);
    if (!base) return Status::Error(StatusCode::kInternal, "null PLE embedding table");
    const size_t row_bytes = static_cast<size_t>(model_.ple_table_row_bytes);
    const uint64_t max_row = static_cast<uint64_t>(model_.ple_table_rows);
    for (int t = 0; t < m; ++t) {
        for (int h = 0; h < 16; ++h) {
            uint64_t row = static_cast<uint64_t>(
                static_cast<uint32_t>(rows[static_cast<size_t>(t) * 16 + static_cast<size_t>(h)]));
            if (row >= max_row) {
                return Status::Error(StatusCode::kInternal, "PLE hash row out of range");
            }
            DequantIq4NlRow(base + static_cast<size_t>(row) * row_bytes,
                            &emb[static_cast<size_t>(t) * cfg.ple_dim + h * 128], 1, 128);
        }
    }
    return pw.ple_emb->Upload(emb.data(), emb.size() * sizeof(float));
}

Status Qwen4Executor::RunPle(int m, int n_batch_seqs, const Q4Layer& lw) {
    const Qwen4Config& cfg = model_.cfg;
    const int pdev = ple_dev_;
    Workspace& pw = ws_[static_cast<size_t>(pdev)];
    const size_t h_bytes = static_cast<size_t>(m) * cfg.hc_dim * sizeof(float);
    // When PLE runs on another device, mirror the residual stream h to it
    // (cross-device copies sync the source stream first) and copy the updated
    // h back after conv_add.
    if (pdev != 0) {
        AGSERVE_RETURN_IF_ERROR(pw.h->CopyFrom(*ws_[0].h, h_bytes));
    }
    Status st = RunGemm(m, cfg.hc_dim, cfg.ple_dim, lw.ple_key, *pw.ple_emb, pw.ple_key.get());
    if (!st.ok()) return st;
    st = RunGemm(m, cfg.hidden, cfg.ple_dim, lw.ple_value, *pw.ple_emb, pw.ple_val.get());
    if (!st.ok()) return st;
    core::PerLayerEmbeddingArgs args;
    args.ple_key = pw.ple_key->handle();
    args.h = pw.h->handle();
    args.ple_val = pw.ple_val->handle();
    const DeviceBuffer* ple_nk = nullptr;
    const DeviceBuffer* ple_nq = nullptr;
    const DeviceBuffer* ple_nc = nullptr;
    const DeviceBuffer* ple_conv = nullptr;
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(pdev, lw.ple_norm_key, &ple_nk));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(pdev, lw.ple_norm_query, &ple_nq));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(pdev, lw.ple_norm_conv, &ple_nc));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(pdev, lw.ple_conv1d, &ple_conv));
    args.norm_key = ple_nk->handle();
    args.norm_query = ple_nq->handle();
    args.norm_conv = ple_nc->handle();
    args.gv = pw.ple_gv->handle();
    args.gvn = pw.ple_gvn->handle();
    args.conv_w = ple_conv->handle();
    args.hist = pw.ple_hist->handle();
    args.token_state_slot = pw.token_state_slot->handle();
    args.token_local = pw.token_local->handle();
    args.seq_state_slot = pw.seq_state_slot->handle();
    args.seq_tok_start = pw.seq_tok_start->handle();
    args.seq_tok_count = pw.seq_tok_count->handle();
    args.m = m;
    args.d = cfg.hidden;
    args.hc = cfg.hc;
    args.hist_stride = ple_hist_stride_;
    args.n_batch_seqs = n_batch_seqs;
    args.eps = cfg.eps;
    args.kind = 0;
    st = CallOp(pdev, OpCode::kPerLayerEmbedding, &args);
    if (!st.ok()) return st;
    args.kind = 1;
    st = CallOp(pdev, OpCode::kPerLayerEmbedding, &args);
    if (!st.ok()) return st;
    args.kind = 2;
    st = CallOp(pdev, OpCode::kPerLayerEmbedding, &args);
    if (!st.ok()) return st;
    if (pdev != 0) {
        AGSERVE_RETURN_IF_ERROR(ws_[0].h->CopyFrom(*pw.h, h_bytes));
    }
    return Status::Ok();
}

Status Qwen4Executor::RunMtpLayer(int m, int n_batch_seqs, const Q4Layer& lw) {
    Workspace& w = ws_[0];
    // Attention sub-layer + QSA + inject.
    AGSERVE_RETURN_IF_ERROR(RunHcSub(m, lw.hc_attn_norm, lw.hc_attn_down,
                                     lw.hc_attn_inject, lw.hc_attn_up, w.y.get()));
    AGSERVE_RETURN_IF_ERROR(RunQsa(mtp_qsa_ord_, m, n_batch_seqs));
    AGSERVE_RETURN_IF_ERROR(RunHcInject(m, w.h.get(), *w.mixer_out));
    // FFN sub-layer + MoE + inject.
    AGSERVE_RETURN_IF_ERROR(RunHcSub(m, lw.hc_ffn_norm, lw.hc_ffn_down,
                                     lw.hc_ffn_inject, lw.hc_ffn_up, w.y.get()));
    AGSERVE_RETURN_IF_ERROR(RunMoe(m, lw));
    return RunHcInject(m, w.h.get(), *w.mixer_out);
}

Status Qwen4Executor::RunMtpStep(int32_t token, int32_t pos, int32_t state_slot,
                                 const std::vector<int32_t>& block_table_host,
                                 const DeviceBuffer* r_row, bool compute_logits,
                                 std::vector<float>* logits_out) {
    const Qwen4Config& cfg = model_.cfg;
    if (!model_.has_mtp || mtp_qsa_ord_ < 0 ||
        model_.layers.size() <= static_cast<size_t>(cfg.n_layers)) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP block not loaded");
    }
    if (r_row == nullptr || (compute_logits && logits_out == nullptr)) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP null argument");
    }
    const Q4Layer& lw = model_.layers[static_cast<size_t>(cfg.n_layers)];
    Workspace& w = ws_[0];
    const int D = cfg.hidden;
    const int HC = cfg.hc_dim;

    // en = RMSNorm(embed[token]; mtp_enorm)
    int32_t tok = token;
    AGSERVE_RETURN_IF_ERROR(w.tokens->Upload(&tok, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(RunEmbed(1, *w.tokens, w.x.get()));
    const DeviceBuffer* en_w = nullptr;
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, model_.mtp_enorm, &en_w));
    core::RMSNormArgs rn;
    rn.x = w.x->handle();
    rn.weight = en_w->handle();
    rn.y = w.mtp_en->handle();
    rn.rows = 1;
    rn.dim = D;
    rn.eps = cfg.eps;
    AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kRMSNorm, &rn));

    // hn = RMSNorm over the flat 4-stream residual (one group of hc_dim)
    const DeviceBuffer* hn_w = nullptr;
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, model_.mtp_hnorm, &hn_w));
    rn.x = r_row->handle();
    rn.weight = hn_w->handle();
    rn.y = w.mtp_hn->handle();
    rn.dim = HC;
    AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kRMSNorm, &rn));

    // e2 = fc_embedding @ en
    AGSERVE_RETURN_IF_ERROR(RunGemm(1, D, D, model_.mtp_fc_emb, *w.mtp_en, w.mtp_e2.get()));

    // Rm_c = fc_hidden @ hn_c + e2  (four streams, stored in w.h row 0)
    for (int c = 0; c < cfg.hc; ++c) {
        auto hn_c = w.mtp_hn->View(static_cast<size_t>(c) * D * sizeof(float),
                                   static_cast<size_t>(D) * sizeof(float));
        auto rm_c = w.h->View(static_cast<size_t>(c) * D * sizeof(float),
                              static_cast<size_t>(D) * sizeof(float));
        if (!hn_c || !rm_c) {
            return Status::Error(StatusCode::kInternal, "Qwen4 MTP stream view failed");
        }
        AGSERVE_RETURN_IF_ERROR(RunGemm(1, D, D, model_.mtp_fc_hid, *hn_c, w.mtp_h2.get()));
        core::AddArgs ad;
        ad.a = w.mtp_h2->handle();
        ad.b = w.mtp_e2->handle();
        ad.out = rm_c->handle();
        ad.n = D;
        AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kAdd, &ad));
    }

    // Upload the single-row batch metadata for the MTP QSA layer.
    AGSERVE_RETURN_IF_ERROR(w.positions->Upload(&pos, sizeof(int32_t)));
    int32_t zero = 0, one = 1;
    AGSERVE_RETURN_IF_ERROR(w.seq_ids->Upload(&zero, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.token_state_slot->Upload(&state_slot, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.token_local->Upload(&zero, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.seq_state_slot->Upload(&state_slot, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.seq_tok_start->Upload(&zero, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.seq_tok_count->Upload(&one, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.block_table->Upload(
        block_table_host.data(), block_table_host.size() * sizeof(int32_t)));
    {
        int32_t mb = -1;
        if (state_slot >= 0 &&
            state_slot < static_cast<int>(slot_has_mrope_.size()) &&
            slot_has_mrope_[static_cast<size_t>(state_slot)]) {
            mb = state_slot * cfg.max_positions;
        }
        wave_use_mrope_ = (mb >= 0);
        AGSERVE_RETURN_IF_ERROR(w.mrope_base->Upload(&mb, sizeof(int32_t)));
    }

    AGSERVE_RETURN_IF_ERROR(RunMtpLayer(1, 1, lw));

    // Keep the MTP residual for chained draft steps.
    {
        auto hrow = w.h->View(0, static_cast<size_t>(HC) * sizeof(float));
        if (!hrow) return Status::Error(StatusCode::kInternal, "Qwen4 MTP residual view failed");
        AGSERVE_RETURN_IF_ERROR(w.mtp_out->CopyFrom(*hrow, static_cast<size_t>(HC) * sizeof(float)));
    }

    if (!compute_logits) {
        if (logits_out) logits_out->clear();
        return Status::Ok();
    }

    // logits = lm_head(final hyper_connection_mixer(Rm))
    Q4Tensor empty;
    AGSERVE_RETURN_IF_ERROR(RunHcSub(1, model_.mtp_hc_head_norm, model_.mtp_hc_head_down,
                                     empty, model_.mtp_hc_head_up, w.y.get()));
    AGSERVE_RETURN_IF_ERROR(RunGemm(1, cfg.vocab, D, model_.output, *w.y, w.logits.get()));

    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    logits_out->resize(static_cast<size_t>(cfg.vocab));
    return w.logits->Download(logits_out->data(), static_cast<size_t>(cfg.vocab) * sizeof(float));
}

core::Status Qwen4Executor::MtpDraft(int32_t token, int32_t pos, int32_t state_slot,
                                     const std::vector<int32_t>& block_table_host,
                                     int row_in_h, std::vector<float>* logits_out,
                                     bool compute_logits) {
    const int HC = model_.cfg.hc_dim;
    if (row_in_h < 0 || row_in_h >= max_tokens_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP row out of range");
    }
    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    auto row = ws_[0].h->View(static_cast<size_t>(row_in_h) * HC * sizeof(float),
                              static_cast<size_t>(HC) * sizeof(float));
    if (!row) return Status::Error(StatusCode::kInternal, "Qwen4 MTP row view failed");
    // Copy the target residual out before the MTP step overwrites ws_[0].h.
    Status st = ws_[0].mtp_r->CopyFrom(*row, static_cast<size_t>(HC) * sizeof(float));
    if (!st.ok()) return st;
    return RunMtpStep(token, pos, state_slot, block_table_host, ws_[0].mtp_r.get(),
                      compute_logits, logits_out);
}

core::Status Qwen4Executor::MtpDraftChain(int32_t token, int32_t pos, int32_t state_slot,
                                          const std::vector<int32_t>& block_table_host,
                                          std::vector<float>* logits_out,
                                          bool compute_logits) {
    if (!ws_[0].mtp_out) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP not allocated");
    }
    return RunMtpStep(token, pos, state_slot, block_table_host, ws_[0].mtp_out.get(),
                      compute_logits, logits_out);
}

core::Status Qwen4Executor::MtpDraftSlot(int32_t token, int32_t pos, int32_t state_slot,
                                         const std::vector<int32_t>& block_table_host,
                                         bool saved_residual, std::vector<float>* logits_out,
                                         bool compute_logits) {
    if (!model_.has_mtp) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP not loaded");
    }
    if (state_slot < 0 || state_slot >= max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP slot out of range");
    }
    const size_t row_bytes = static_cast<size_t>(model_.cfg.hc_dim) * sizeof(float);
    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    DeviceBuffer* base = saved_residual ? ws_[0].slot_resid_save.get() : ws_[0].slot_resid.get();
    auto row = base->View(static_cast<size_t>(state_slot) * row_bytes, row_bytes);
    if (!row) return Status::Error(StatusCode::kInternal, "Qwen4 MTP slot residual view failed");
    AGSERVE_RETURN_IF_ERROR(ws_[0].mtp_r->CopyFrom(*row, row_bytes));
    return RunMtpStep(token, pos, state_slot, block_table_host, ws_[0].mtp_r.get(),
                      compute_logits, logits_out);
}

core::Status Qwen4Executor::SnapshotSlot(int slot) {
    if (!model_.has_mtp) return Status::Ok();
    if (slot < 0 || slot >= max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 snapshot slot out of range");
    }
    Workspace& w = ws_[0];
    Workspace& pw = ws_[static_cast<size_t>(ple_dev_)];
    if (modules::AsyncLaunchEnabled()) {
        modules::SyncFastStream(Dev(0).handle);
        if (ple_dev_ != 0) modules::SyncFastStream(Dev(ple_dev_).handle);
    }
    std::vector<std::unique_ptr<DeviceBuffer>> keep;
    auto copy_to_bak = [&](DeviceBuffer& src_buf, DeviceBuffer& bak, int64_t stride) -> Status {
        const size_t bytes = static_cast<size_t>(stride) * sizeof(float);
        auto src = src_buf.View(static_cast<size_t>(slot) * bytes, bytes);
        if (!src) return Status::Error(StatusCode::kInternal, "Qwen4 snapshot view failed");
        Status st = bak.CopyFrom(*src, bytes);
        keep.push_back(std::move(src));
        return st;
    };
    for (size_t i = 0; i < w.gdn_state.size(); ++i) {
        AGSERVE_RETURN_IF_ERROR(copy_to_bak(*w.gdn_state[i], *w.bak_gdn_state[i], gdn_state_stride_));
        AGSERVE_RETURN_IF_ERROR(copy_to_bak(*w.gdn_hist[i], *w.bak_gdn_hist[i], gdn_hist_stride_));
    }
    for (size_t i = 0; i < w.idx_state.size(); ++i) {
        AGSERVE_RETURN_IF_ERROR(copy_to_bak(*w.idx_state[i], *w.bak_idx_state[i], idx_state_stride_));
    }
    AGSERVE_RETURN_IF_ERROR(copy_to_bak(*pw.ple_hist, *pw.bak_ple_hist, ple_hist_stride_));
    {
        const size_t row_bytes = static_cast<size_t>(model_.cfg.hc_dim) * sizeof(float);
        auto src = w.slot_resid->View(static_cast<size_t>(slot) * row_bytes, row_bytes);
        auto dst = w.slot_resid_save->View(static_cast<size_t>(slot) * row_bytes, row_bytes);
        if (!src || !dst) {
            return Status::Error(StatusCode::kInternal, "Qwen4 snapshot residual view failed");
        }
        AGSERVE_RETURN_IF_ERROR(dst->CopyFrom(*src, row_bytes));
        keep.push_back(std::move(src));
        keep.push_back(std::move(dst));
    }
    if (modules::AsyncLaunchEnabled()) {
        modules::SyncFastStream(Dev(0).handle);
        if (ple_dev_ != 0) modules::SyncFastStream(Dev(ple_dev_).handle);
    }
    return Status::Ok();
}

core::Status Qwen4Executor::RestoreSlot(int slot) {
    if (!model_.has_mtp) return Status::Ok();
    if (slot < 0 || slot >= max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 restore slot out of range");
    }
    Workspace& w = ws_[0];
    Workspace& pw = ws_[static_cast<size_t>(ple_dev_)];
    if (modules::AsyncLaunchEnabled()) {
        modules::SyncFastStream(Dev(0).handle);
        if (ple_dev_ != 0) modules::SyncFastStream(Dev(ple_dev_).handle);
    }
    std::vector<std::unique_ptr<DeviceBuffer>> keep;
    auto copy_from_bak = [&](DeviceBuffer& dst_buf, DeviceBuffer& bak, int64_t stride) -> Status {
        const size_t bytes = static_cast<size_t>(stride) * sizeof(float);
        auto dst = dst_buf.View(static_cast<size_t>(slot) * bytes, bytes);
        if (!dst) return Status::Error(StatusCode::kInternal, "Qwen4 restore view failed");
        Status st = dst->CopyFrom(bak, bytes);
        keep.push_back(std::move(dst));
        return st;
    };
    for (size_t i = 0; i < w.gdn_state.size(); ++i) {
        AGSERVE_RETURN_IF_ERROR(copy_from_bak(*w.gdn_state[i], *w.bak_gdn_state[i], gdn_state_stride_));
        AGSERVE_RETURN_IF_ERROR(copy_from_bak(*w.gdn_hist[i], *w.bak_gdn_hist[i], gdn_hist_stride_));
    }
    for (size_t i = 0; i < w.idx_state.size(); ++i) {
        AGSERVE_RETURN_IF_ERROR(copy_from_bak(*w.idx_state[i], *w.bak_idx_state[i], idx_state_stride_));
    }
    AGSERVE_RETURN_IF_ERROR(copy_from_bak(*pw.ple_hist, *pw.bak_ple_hist, ple_hist_stride_));
    {
        const size_t row_bytes = static_cast<size_t>(model_.cfg.hc_dim) * sizeof(float);
        auto dst = w.slot_resid->View(static_cast<size_t>(slot) * row_bytes, row_bytes);
        auto src = w.slot_resid_save->View(static_cast<size_t>(slot) * row_bytes, row_bytes);
        if (!dst || !src) {
            return Status::Error(StatusCode::kInternal, "Qwen4 restore residual view failed");
        }
        AGSERVE_RETURN_IF_ERROR(dst->CopyFrom(*src, row_bytes));
        keep.push_back(std::move(dst));
        keep.push_back(std::move(src));
    }
    if (modules::AsyncLaunchEnabled()) {
        modules::SyncFastStream(Dev(0).handle);
        if (ple_dev_ != 0) modules::SyncFastStream(Dev(ple_dev_).handle);
    }
    return Status::Ok();
}

core::Status Qwen4Executor::MtpSaveWaveHidden(int m) {
    if (!model_.has_mtp) return Status::Ok();
    if (m <= 0 || m > max_tokens_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP wave rows out of range");
    }
    const size_t bytes = static_cast<size_t>(m) * model_.cfg.hc_dim * sizeof(float);
    auto src = ws_[0].h->View(0, bytes);
    if (!src) return Status::Error(StatusCode::kInternal, "Qwen4 MTP wave view failed");
    Status st = ws_[0].mtp_hsave->CopyFrom(*src, bytes);
    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    return st;
}

core::Status Qwen4Executor::MtpPrefill(int32_t state_slot, int wave_row_start,
                                       const std::vector<int32_t>& tokens_next,
                                       const std::vector<int32_t>& positions,
                                       const std::vector<int32_t>& block_table_host) {
    const Qwen4Config& cfg = model_.cfg;
    const int m = static_cast<int>(tokens_next.size());
    if (m == 0) return Status::Ok();
    if (!model_.has_mtp || mtp_qsa_ord_ < 0 ||
        model_.layers.size() <= static_cast<size_t>(cfg.n_layers)) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP block not loaded");
    }
    if (static_cast<int>(positions.size()) != m) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP prefill position mismatch");
    }
    if (state_slot < 0 || state_slot >= max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP prefill slot out of range");
    }
    if (m > max_tokens_ || wave_row_start < 0 || wave_row_start + m > max_tokens_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 MTP prefill rows out of range");
    }
    const int D = cfg.hidden;
    const int HC = cfg.hc_dim;
    const int hc = cfg.hc;
    const Q4Layer& lw = model_.layers[static_cast<size_t>(cfg.n_layers)];
    Workspace& w = ws_[0];
    std::vector<std::unique_ptr<DeviceBuffer>> keep;

    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);

    // R rows for this chunk come from the saved wave hidden buffer.
    {
        const size_t row_bytes = static_cast<size_t>(HC) * sizeof(float);
        auto src = w.mtp_hsave->View(static_cast<size_t>(wave_row_start) * row_bytes,
                                     static_cast<size_t>(m) * row_bytes);
        auto dst = w.h->View(0, static_cast<size_t>(m) * row_bytes);
        if (!src || !dst) {
            return Status::Error(StatusCode::kInternal, "Qwen4 MTP prefill residual view failed");
        }
        AGSERVE_RETURN_IF_ERROR(dst->CopyFrom(*src, static_cast<size_t>(m) * row_bytes));
        keep.push_back(std::move(src));
        keep.push_back(std::move(dst));
    }

    // en = RMSNorm(embed[tokens_next]; mtp_enorm)
    AGSERVE_RETURN_IF_ERROR(
        w.tokens->Upload(tokens_next.data(), tokens_next.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(RunEmbed(m, *w.tokens, w.x.get()));
    const DeviceBuffer* en_w = nullptr;
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, model_.mtp_enorm, &en_w));
    core::RMSNormArgs rn;
    rn.x = w.x->handle();
    rn.weight = en_w->handle();
    rn.y = w.mtp_en->handle();
    rn.rows = m;
    rn.dim = D;
    rn.eps = cfg.eps;
    AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kRMSNorm, &rn));

    // hn = RMSNorm over the flat hc_dim residual per row.
    const DeviceBuffer* hn_w = nullptr;
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, model_.mtp_hnorm, &hn_w));
    rn.x = w.h->handle();
    rn.weight = hn_w->handle();
    rn.y = w.mtp_hn->handle();
    rn.rows = m;
    rn.dim = HC;
    AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kRMSNorm, &rn));

    // e2 = fc_embedding @ en  [m, D]
    AGSERVE_RETURN_IF_ERROR(RunGemm(m, D, D, model_.mtp_fc_emb, *w.mtp_en, w.mtp_e2.get()));

    // Gather hn streams into stream-major layout [hc*m, D] so one GEMM applies
    // fc_hidden to every stream row.
    std::vector<int32_t> idx(static_cast<size_t>(hc) * m);
    for (int c = 0; c < hc; ++c) {
        for (int t = 0; t < m; ++t) idx[static_cast<size_t>(c) * m + t] = t * hc + c;
    }
    AGSERVE_RETURN_IF_ERROR(w.mtp_gidx->Upload(idx.data(), idx.size() * sizeof(int32_t)));
    {
        core::GatherRowsArgs ga;
        ga.src = w.mtp_hn->handle();
        ga.idx = w.mtp_gidx->handle();
        ga.dst = w.mtp_gx->handle();
        ga.n_rows = static_cast<int64_t>(hc) * m;
        ga.dim = D;
        AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kGatherRows, &ga));
    }

    // h2 = fc_hidden @ gx  [hc*m, D], then add e2 to each stream.
    AGSERVE_RETURN_IF_ERROR(RunGemm(hc * m, D, D, model_.mtp_fc_hid, *w.mtp_gx, w.mtp_h2.get()));
    for (int c = 0; c < hc; ++c) {
        const size_t off = static_cast<size_t>(c) * m * D * sizeof(float);
        const size_t bytes = static_cast<size_t>(m) * D * sizeof(float);
        auto a = w.mtp_h2->View(off, bytes);
        auto out = w.mtp_h2a->View(off, bytes);
        if (!a || !out) {
            return Status::Error(StatusCode::kInternal, "Qwen4 MTP prefill stream view failed");
        }
        core::AddArgs ad;
        ad.a = a->handle();
        ad.b = w.mtp_e2->handle();
        ad.out = out->handle();
        ad.n = static_cast<int64_t>(m) * D;
        AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kAdd, &ad));
        keep.push_back(std::move(a));
        keep.push_back(std::move(out));
    }

    // Gather back to token-major [m, HC] in w.h.
    for (int c = 0; c < hc; ++c) {
        for (int t = 0; t < m; ++t) idx[static_cast<size_t>(t) * hc + c] = c * m + t;
    }
    AGSERVE_RETURN_IF_ERROR(w.mtp_gidx->Upload(idx.data(), idx.size() * sizeof(int32_t)));
    {
        core::GatherRowsArgs ga;
        ga.src = w.mtp_h2a->handle();
        ga.idx = w.mtp_gidx->handle();
        ga.dst = w.h->handle();
        ga.n_rows = static_cast<int64_t>(m) * hc;
        ga.dim = D;
        AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kGatherRows, &ga));
    }

    // Batch metadata for the MTP QSA layer (one sequence, m tokens in order).
    std::vector<int32_t> seq_ids(static_cast<size_t>(m), 0);
    std::vector<int32_t> token_slots(static_cast<size_t>(m), state_slot);
    std::vector<int32_t> locals(static_cast<size_t>(m));
    std::iota(locals.begin(), locals.end(), 0);
    AGSERVE_RETURN_IF_ERROR(w.positions->Upload(positions.data(), positions.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.seq_ids->Upload(seq_ids.data(), seq_ids.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(
        w.token_state_slot->Upload(token_slots.data(), token_slots.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.token_local->Upload(locals.data(), locals.size() * sizeof(int32_t)));
    int32_t ss = state_slot, zero = 0, count = m;
    AGSERVE_RETURN_IF_ERROR(w.seq_state_slot->Upload(&ss, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.seq_tok_start->Upload(&zero, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.seq_tok_count->Upload(&count, sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(w.block_table->Upload(
        block_table_host.data(), block_table_host.size() * sizeof(int32_t)));
    {
        bool use_mrope = state_slot >= 0 &&
                         state_slot < static_cast<int>(slot_has_mrope_.size()) &&
                         slot_has_mrope_[static_cast<size_t>(state_slot)];
        wave_use_mrope_ = use_mrope;
        std::vector<int32_t> mb(static_cast<size_t>(m),
                                use_mrope ? state_slot * cfg.max_positions : -1);
        AGSERVE_RETURN_IF_ERROR(
            w.mrope_base->Upload(mb.data(), mb.size() * sizeof(int32_t)));
    }

    AGSERVE_RETURN_IF_ERROR(RunMtpLayer(m, 1, lw));
    if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    return Status::Ok();
}

Status Qwen4Executor::RunHcSub(int m, const Q4Tensor& norm, const Q4Tensor& down,
                               const Q4Tensor& inject, const Q4Tensor& up,
                               DeviceBuffer* x_out, bool norm_done) {
    const Qwen4Config& cfg = model_.cfg;
    core::HyperConnectionArgs args;
    args.m = m;
    args.d = cfg.hidden;
    args.hc = cfg.hc;
    args.rank = cfg.hc_rank;
    args.eps = cfg.eps;
    args.a = ws_[0].h->handle();
    const DeviceBuffer* norm_b = nullptr;
    Status nst = WeightBuffer(0, norm, &norm_b);
    if (!nst.ok()) return nst;
    args.b = norm_b->handle();
    args.out = ws_[0].hn->handle();
    Status st = Status::Ok();
    if (!norm_done) {
        args.kind = 1;
        auto ht0 = std::chrono::steady_clock::now();
        st = CallOp(0, OpCode::kHyperConnection, &args);
        if (std::getenv("Q4_HC_TIMING")) {
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ht0).count();
            std::fprintf(stderr, "[hc-m=%d] kind=1 %.3fms\n", m, ms);
        }
        if (!st.ok()) return st;
    }
    // HC down (n=hc_rank) and inject (n=hc) share the same activation hn and
    // K=hc_dim; fuse them into one Q8_0 GEMV launch (saves ~80 launches/step).
    // Under a VRAM budget inject may be host-resident (buf null, host non-null),
    // so gate on host data too; WeightBuffer stages it. The final output HC
    // passes an empty tensor (both null) and correctly skips this.
    bool has_inject = (inject.buf || inject.host);
    bool fuse_pair = has_inject && m == 1 &&
                     down.format == core::QuantFormat::kQ8_0 &&
                     inject.format == core::QuantFormat::kQ8_0;
    if (fuse_pair) {
        const DeviceBuffer* down_b = nullptr;
        Status dst = WeightBuffer(0, down, &down_b);
        if (!dst.ok()) return dst;
        const DeviceBuffer* inject_b = nullptr;
        Status ist = WeightBuffer(0, inject, &inject_b);
        if (!ist.ok()) return ist;
        core::GemmArgs ga;
        Workspace& wsd = ws_[0];
        ga.x = ws_[0].hn->handle();
        ga.weight = down_b->handle();
        ga.weight2 = inject_b->handle();
        ga.bias = wsd.zero_bias->handle();
        ga.y = ws_[0].t->handle();
        ga.y2 = ws_[0].raw->handle();
        ga.scratch = wsd.scratch->handle();
        ga.m = m;
        ga.n = cfg.hc_rank;
        ga.n2 = cfg.hc;
        ga.k = cfg.hc_dim;
        ga.scratch_elems = ws_[0].scratch_floats;
        ga.format = down.format;
        ga.ep_act = 1;
        ga.ep_div = cfg.hc;
        st = CallOp(0, OpCode::kGemm, &ga);
        if (!st.ok()) return st;
    } else {
        st = RunGemm(m, cfg.hc_rank, cfg.hc_dim, down, *ws_[0].hn, ws_[0].t.get());
        if (!st.ok()) return st;
        if (has_inject) {
            st = RunGemm(m, cfg.hc, cfg.hc_dim, inject, *ws_[0].hn, ws_[0].raw.get());
            if (!st.ok()) return st;
        }
    }
    if (!fuse_pair) {
        args.kind = 2;
        args.a = nullptr;
        args.out = ws_[0].t->handle();
        auto ht1 = std::chrono::steady_clock::now();
        st = CallOp(0, OpCode::kHyperConnection, &args);
        if (std::getenv("Q4_HC_TIMING")) {
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ht1).count();
            std::fprintf(stderr, "[hc-m=%d] kind=2 %.3fms\n", m, ms);
        }
        if (!st.ok()) return st;
    }
    bool fuse_up_mix = (m == 1 && up.format == core::QuantFormat::kQ8_0 &&
                        up.device == 0 && cfg.hc <= 4 &&
                        (cfg.hidden % 32) == 0 && cfg.hc_rank > 0 &&
                        cfg.hc_rank <= 1024 && (cfg.hc_rank % 32) == 0 &&
                        std::getenv("Q4_HC_NO_UP_MIX") == nullptr);
    if (fuse_up_mix) {
        const DeviceBuffer* up_b = nullptr;
        Status ubst = WeightBuffer(0, up, &up_b);
        if (!ubst.ok()) return ubst;
        args.kind = 6;
        args.a = ws_[0].t->handle();
        args.c = up_b->handle();
        args.b = ws_[0].hn->handle();
        args.out = x_out->handle();
        args.w_norm = ws_[0].zero_bias->handle();
        return CallOp(0, OpCode::kHyperConnection, &args);
    }
    st = RunGemm(m, cfg.hc_dim, cfg.hc_rank, up, *ws_[0].t, ws_[0].u.get());
    if (!st.ok()) return st;
    args.kind = 3;
    args.a = ws_[0].u->handle();
    args.b = ws_[0].hn->handle();
    args.out = x_out->handle();
    auto ht2 = std::chrono::steady_clock::now();
    st = CallOp(0, OpCode::kHyperConnection, &args);
    if (std::getenv("Q4_HC_TIMING")) {
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ht2).count();
        std::fprintf(stderr, "[hc-m=%d] kind=3 %.3fms\n", m, ms);
    }
    return st;
}

Status Qwen4Executor::RunHcInject(int m, DeviceBuffer* h, const DeviceBuffer& y,
                                  const Q4Tensor* fuse_norm, DeviceBuffer* fuse_hn) {
    core::HyperConnectionArgs args;
    args.m = m;
    args.d = model_.cfg.hidden;
    args.hc = model_.cfg.hc;
    args.eps = model_.cfg.eps;
    args.a = h->handle();
    args.b = y.handle();
    args.c = ws_[0].raw->handle();
    if (fuse_norm != nullptr) {
        const DeviceBuffer* nb = nullptr;
        Status nst = WeightBuffer(0, *fuse_norm, &nb);
        if (!nst.ok()) return nst;
        args.w_norm = nb->handle();
        args.out = fuse_hn->handle();
        args.kind = 5;
    } else {
        args.kind = 4;
    }
    return CallOp(0, OpCode::kHyperConnection, &args);
}

Status Qwen4Executor::RunGdn(int gdn_ord, int m, int n_batch_seqs) {
    const Qwen4Config& cfg = model_.cfg;
    const Q4Layer& lw = model_.layers[static_cast<size_t>(gdn_layers_[static_cast<size_t>(gdn_ord)])];
    int C = cfg.gdn_conv_dim;
    int hv = cfg.gdn_hv;
    int hk = cfg.gdn_hk;
    int S = cfg.gdn_s;
    bool fuse_gdn3 = (m == 1 && lw.attn_qkv.format == core::QuantFormat::kQ8_0 &&
                      lw.attn_gate.format == core::QuantFormat::kQ8_0 &&
                      lw.ssm_beta_alpha.format == core::QuantFormat::kQ8_0 &&
                      lw.attn_qkv.device == 0 && lw.attn_gate.device == 0 &&
                      lw.ssm_beta_alpha.device == 0 && cfg.hidden >= 32 &&
                      cfg.hidden <= 8192 && (cfg.hidden % 32) == 0 &&
                      std::getenv("Q4_Q8_NO_F32M_GEMV") == nullptr);
    Status st = Status::Ok();
    if (fuse_gdn3) {
        const DeviceBuffer* w1 = nullptr;
        const DeviceBuffer* w2 = nullptr;
        const DeviceBuffer* w3 = nullptr;
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.attn_qkv, &w1));
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.attn_gate, &w2));
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.ssm_beta_alpha, &w3));
        core::GemmArgs ga;
        ga.x = ws_[0].y->handle();
        ga.weight = w1->handle();
        ga.weight2 = w2->handle();
        ga.weight3 = w3->handle();
        ga.bias = ws_[0].zero_bias->handle();
        ga.y = ws_[0].qkv->handle();
        ga.y2 = ws_[0].z->handle();
        ga.y3 = ws_[0].ba->handle();
        ga.scratch = ws_[0].scratch->handle();
        ga.m = 1;
        ga.n = C;
        ga.n2 = hv * S;
        ga.n3 = 2 * hv;
        ga.k = cfg.hidden;
        ga.scratch_elems = ws_[0].scratch_floats;
        ga.format = lw.attn_qkv.format;
        st = CallOp(0, OpCode::kGemm, &ga);
        if (!st.ok()) return st;
    } else {
        st = RunGemm(m, C, cfg.hidden, lw.attn_qkv, *ws_[0].y, ws_[0].qkv.get());
        if (!st.ok()) return st;
        st = RunGemm(m, hv * S, cfg.hidden, lw.attn_gate, *ws_[0].y, ws_[0].z.get());
        if (!st.ok()) return st;
        st = RunGemm(m, 2 * hv, cfg.hidden, lw.ssm_beta_alpha, *ws_[0].y, ws_[0].ba.get());
        if (!st.ok()) return st;
    }

    core::GatedDeltaNetArgs args;
    args.m = m;
    args.conv_dim = C;
    args.hv = hv;
    args.hk = hk;
    args.s_dim = S;
    args.tap = cfg.gdn_tap;
    args.hist_stride = gdn_hist_stride_;
    args.state_stride = gdn_state_stride_;
    args.n_batch_seqs = n_batch_seqs;
    args.eps = cfg.eps;
    args.qkv = ws_[0].qkv->handle();
    args.h = ws_[0].gdn_h->handle();
    args.z = ws_[0].z->handle();
    args.oc = ws_[0].oc->handle();
    args.y = ws_[0].y->handle();
    const DeviceBuffer* conv_w = nullptr;
    const DeviceBuffer* dt_bias = nullptr;
    const DeviceBuffer* ssm_a = nullptr;
    const DeviceBuffer* ssm_norm = nullptr;
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.ssm_conv1d, &conv_w));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.ssm_dt_bias, &dt_bias));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.ssm_a, &ssm_a));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.ssm_norm, &ssm_norm));
    args.conv_w = conv_w->handle();
    args.hist = ws_[0].gdn_hist[static_cast<size_t>(gdn_ord)]->handle();
    args.state = ws_[0].gdn_state[static_cast<size_t>(gdn_ord)]->handle();
    args.ba = ws_[0].ba->handle();
    args.dt_bias = dt_bias->handle();
    args.ssm_a = ssm_a->handle();
    args.gate = ws_[0].gate->handle();
    args.beta = ws_[0].beta->handle();
    args.norm = ssm_norm->handle();
    args.token_state_slot = ws_[0].token_state_slot->handle();
    args.token_local = ws_[0].token_local->handle();
    args.seq_state_slot = ws_[0].seq_state_slot->handle();
    args.seq_tok_start = ws_[0].seq_tok_start->handle();
    args.seq_tok_count = ws_[0].seq_tok_count->handle();

    bool fuse_gdn_decode = (m == 1 && n_batch_seqs == 1 && S == 128 && cfg.gdn_tap == 4 &&
                           std::getenv("Q4_GDN_NO_FUSED") == nullptr);
    if (fuse_gdn_decode) {
        args.kind = 6;
        st = CallOp(0, OpCode::kGatedDeltaNet, &args);
        if (!st.ok()) return st;
        args.kind = 5;
        st = CallOp(0, OpCode::kGatedDeltaNet, &args);
        if (!st.ok()) return st;
        args.kind = 2;
        st = CallOp(0, OpCode::kGatedDeltaNet, &args);
        if (!st.ok()) return st;
    } else {
    for (int gk = 0; gk < 6; ++gk) {
        args.kind = gk;
        auto gt0 = std::chrono::steady_clock::now();
        st = CallOp(0, OpCode::kGatedDeltaNet, &args);
        if (std::getenv("Q4_GDN_TIMING")) {
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - gt0).count();
            std::fprintf(stderr, "[gdn-m=%d] kind=%d %.3fms\n", m, gk, ms);
        }
        if (!st.ok()) return st;
    }
    }
    return RunGemm(m, cfg.hidden, hv * S, lw.ssm_out, *ws_[0].y, ws_[0].mixer_out.get());
}

Status Qwen4Executor::RunQsa(int qsa_ord, int m, int n_batch_seqs) {
    const Qwen4Config& cfg = model_.cfg;
    const Q4Layer& lw = model_.layers[static_cast<size_t>(qsa_layers_[static_cast<size_t>(qsa_ord)])];
    int qsa_out_dim = cfg.qsa_heads * cfg.qsa_head_dim;
    int kv_dim = cfg.qsa_kv_heads * cfg.qsa_head_dim;
    Status st = Status::Ok();
    bool fuse_qsa3 = (m == 1 && lw.attn_q.format == core::QuantFormat::kQ8_0 &&
                      lw.attn_k.format == core::QuantFormat::kQ8_0 &&
                      lw.attn_v.format == core::QuantFormat::kQ8_0 &&
                      lw.attn_q.device == 0 && lw.attn_k.device == 0 && lw.attn_v.device == 0 &&
                      cfg.hidden >= 32 && cfg.hidden <= 8192 && (cfg.hidden % 32) == 0 &&
                      std::getenv("Q4_Q8_NO_F32M_GEMV") == nullptr);
    if (fuse_qsa3) {
        const DeviceBuffer* w1 = nullptr;
        const DeviceBuffer* w2 = nullptr;
        const DeviceBuffer* w3 = nullptr;
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.attn_q, &w1));
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.attn_k, &w2));
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.attn_v, &w3));
        core::GemmArgs ga;
        ga.x = ws_[0].y->handle();
        ga.weight = w1->handle();
        ga.weight2 = w2->handle();
        ga.weight3 = w3->handle();
        ga.bias = ws_[0].zero_bias->handle();
        ga.y = ws_[0].q_full->handle();
        ga.y2 = ws_[0].k_raw->handle();
        ga.y3 = ws_[0].v_raw->handle();
        ga.scratch = ws_[0].scratch->handle();
        ga.m = 1;
        ga.n = qsa_out_dim * 2;
        ga.n2 = kv_dim;
        ga.n3 = kv_dim;
        ga.k = cfg.hidden;
        ga.scratch_elems = ws_[0].scratch_floats;
        ga.format = lw.attn_q.format;
        st = CallOp(0, OpCode::kGemm, &ga);
        if (!st.ok()) return st;
    } else {
        st = RunGemm(m, qsa_out_dim * 2, cfg.hidden, lw.attn_q, *ws_[0].y, ws_[0].q_full.get());
        if (!st.ok()) return st;
        st = RunGemm(m, kv_dim, cfg.hidden, lw.attn_k, *ws_[0].y, ws_[0].k_raw.get());
        if (!st.ok()) return st;
        st = RunGemm(m, kv_dim, cfg.hidden, lw.attn_v, *ws_[0].y, ws_[0].v_raw.get());
        if (!st.ok()) return st;
    }
    int idx_qn = cfg.idx_heads * cfg.idx_dim;
    int idx_kn = cfg.idx_dim;
    bool fuse_idx2 = (m == 1 && lw.idx_q_proj.format == core::QuantFormat::kBF16 &&
                      lw.idx_k_proj.format == core::QuantFormat::kBF16 &&
                      lw.idx_q_proj.device == 0 && lw.idx_k_proj.device == 0 &&
                      cfg.hidden >= 32 && (cfg.hidden % 32) == 0 &&
                      std::getenv("Q4_BF16_NO_VEC1") == nullptr);
    if (fuse_idx2) {
        const DeviceBuffer* w1 = nullptr;
        const DeviceBuffer* w2 = nullptr;
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.idx_q_proj, &w1));
        AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.idx_k_proj, &w2));
        core::GemmArgs ga;
        ga.x = ws_[0].y->handle();
        ga.weight = w1->handle();
        ga.weight2 = w2->handle();
        ga.bias = ws_[0].zero_bias->handle();
        ga.y = ws_[0].idx_q_raw->handle();
        ga.y2 = ws_[0].idx_k_raw->handle();
        ga.scratch = ws_[0].scratch->handle();
        ga.m = 1;
        ga.n = idx_qn;
        ga.n2 = idx_kn;
        ga.k = cfg.hidden;
        ga.scratch_elems = ws_[0].scratch_floats;
        ga.format = lw.idx_q_proj.format;
        st = CallOp(0, OpCode::kGemm, &ga);
        if (!st.ok()) return st;
    } else {
        st = RunGemm(m, idx_qn, cfg.hidden, lw.idx_q_proj, *ws_[0].y, ws_[0].idx_q_raw.get());
        if (!st.ok()) return st;
        st = RunGemm(m, idx_kn, cfg.hidden, lw.idx_k_proj, *ws_[0].y, ws_[0].idx_k_raw.get());
        if (!st.ok()) return st;
    }

    core::SparseAttentionArgs a;
    a.m = m;
    a.n_head = cfg.qsa_heads;
    a.kv_heads = cfg.qsa_kv_heads;
    a.head_dim = cfg.qsa_head_dim;
    a.idx_heads = cfg.idx_heads;
    a.idx_dim = cfg.idx_dim;
    a.idx_block = cfg.idx_block;
    a.idx_top_k = cfg.idx_top_k;
    a.n_rot = cfg.n_rot;
    a.block_size = block_size_;
    a.max_blocks = max_blocks_per_seq_;
    a.width_cap = width_cap_;
    a.n_batch_seqs = n_batch_seqs;
    a.state_stride = idx_state_stride_;
    a.tail_offset = tail_offset_;
    a.dead_offset = dead_offset_;
    a.pooled_offset = pooled_offset_;
    a.pooled_stride = pooled_stride_;
    a.eps = cfg.eps;
    a.q_full = ws_[0].q_full->handle();
    a.k_raw = ws_[0].k_raw->handle();
    a.v_raw = ws_[0].v_raw->handle();
    const DeviceBuffer* q_norm = nullptr;
    const DeviceBuffer* k_norm = nullptr;
    const DeviceBuffer* iq_norm = nullptr;
    const DeviceBuffer* ik_norm = nullptr;
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.attn_q_norm, &q_norm));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.attn_k_norm, &k_norm));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.idx_q_norm, &iq_norm));
    AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.idx_k_norm, &ik_norm));
    a.q_norm = q_norm->handle();
    a.k_norm = k_norm->handle();
    a.q = ws_[0].q->handle();
    a.k = ws_[0].k->handle();
    a.idx_q_raw = ws_[0].idx_q_raw->handle();
    a.idx_k_raw = ws_[0].idx_k_raw->handle();
    a.idx_q_norm = iq_norm->handle();
    a.idx_k_norm = ik_norm->handle();
    a.idx_q = ws_[0].idx_q->handle();
    a.cos_table = model_.rope_cos->handle();
    a.sin_table = model_.rope_sin->handle();
    a.mrope_table = ws_[0].mrope_table->handle();
    a.mrope_base = ws_[0].mrope_base->handle();
    a.idx_mean = ws_[0].idx_mean->handle();
    const auto& layers = kv_.Layers();
    a.k_cache = layers[static_cast<size_t>(qsa_ord) * 2]->handle();
    a.v_cache = layers[static_cast<size_t>(qsa_ord) * 2 + 1]->handle();
    a.block_table = ws_[0].block_table->handle();
    a.positions = ws_[0].positions->handle();
    a.seq_ids = ws_[0].seq_ids->handle();
    a.token_state_slot = ws_[0].token_state_slot->handle();
    a.token_local = ws_[0].token_local->handle();
    a.seq_state_slot = ws_[0].seq_state_slot->handle();
    a.seq_tok_start = ws_[0].seq_tok_start->handle();
    a.seq_tok_count = ws_[0].seq_tok_count->handle();
    a.idx_state = ws_[0].idx_state[static_cast<size_t>(qsa_ord)]->handle();
    a.idx_scores = ws_[0].idx_scores->handle();
    a.attn_w = ws_[0].attn_w->handle();
    a.ids = ws_[0].ids->handle();
    a.n_ids = ws_[0].n_ids->handle();
    a.out = ws_[0].qsa_out->handle();

    static const int kOrder[] = {0, 2, 1, 3, 4, 5, 6, 7, 8};
    for (int kind : kOrder) {
        a.kind = kind;
        auto t0 = std::chrono::steady_clock::now();
        st = CallOp(0, OpCode::kSparseAttention, &a);
        if (std::getenv("Q4_QSA_TIMING")) {
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[qsa-m=%d] kind=%d %.3fms\n", m, kind, ms);
        }
        if (!st.ok()) return st;
    }
    return RunGemm(m, cfg.hidden, qsa_out_dim, lw.attn_output, *ws_[0].qsa_out, ws_[0].mixer_out.get());
}

Status Qwen4Executor::RunMoe(int m, const Q4Layer& lw) {
    const Qwen4Config& cfg = model_.cfg;
    // MoE quantizes its own activations into the shared gemm_xq/xs/xsum
    // buffers, so any cached activation quantization is stale afterwards.
    xq_valid_ = false;
    const bool hot_cold = lw.hot_cold;
    const int l = static_cast<int>(&lw - model_.layers.data());
    PhaseTiming& pt = Pt();
    const bool timing = TimingOn();
    {
        PhaseClock c(&pt.moe_router);
        if (m == 1 && std::getenv("Q4_F32_NO_VEC1") == nullptr && lw.router.format == core::QuantFormat::kF32 &&
            lw.shared_logit_vec.format == core::QuantFormat::kF32 &&
            lw.router.device == lw.shared_logit_vec.device) {
            int dev = lw.router.device;
            const DeviceBuffer* rb = nullptr;
            const DeviceBuffer* sb = nullptr;
            Status st = WeightBuffer(dev, lw.router, &rb);
            if (!st.ok()) return st;
            st = WeightBuffer(dev, lw.shared_logit_vec, &sb);
            if (!st.ok()) return st;
            Workspace& wsd = ws_[static_cast<size_t>(dev)];
            core::GemmArgs ga;
            ga.x = ws_[0].y->handle();
            ga.weight = rb->handle();
            ga.weight2 = sb->handle();
            ga.bias = wsd.zero_bias->handle();
            ga.y = ws_[0].router_logits->handle();
            ga.y2 = ws_[0].shared_logits->handle();
            ga.scratch = wsd.scratch->handle();
            ga.xq = wsd.gemm_xq->handle();
            ga.xs = wsd.gemm_xs->handle();
            ga.xsum = wsd.gemm_xsum->handle();
            ga.m = 1;
            ga.n = cfg.n_experts;
            ga.n2 = 1;
            ga.k = cfg.hidden;
            ga.scratch_elems = ws_[0].scratch_floats;
            ga.format = lw.router.format;
            Status gst = CallOp(dev, OpCode::kGemm, &ga);
            if (!gst.ok()) return gst;
        } else {
            Status st = RunGemm(m, cfg.n_experts, cfg.hidden, lw.router, *ws_[0].y, ws_[0].router_logits.get());
            if (!st.ok()) return st;
            st = RunGemm(m, 1, cfg.hidden, lw.shared_logit_vec, *ws_[0].y, ws_[0].shared_logits.get());
            if (!st.ok()) return st;
        }
    }

    // Expert GEMVs run on token chunks of at most kMoeMaxChunkM tokens: a
    // single launch with a full long-prefill batch (e.g. m=8192 -> 33.5M
    // work items for gu) exceeds the ~31M-thread limit where some Vulkan
    // drivers lose the device (VK_ERROR_DEVICE_LOST, VkResult=-4). Chunked
    // dispatches keep every launch small; they also stay under
    // kMoeSplitThreshold so the module's split-K path (whose scratch is only
    // sized for small batches) is never triggered on long prefill.
    //
    // Each chunk is processed through non-owning ace_buffer_offset views of
    // the full-batch / chunk-stride buffers (the module indexes its buffers
    // from 0 for the chunk-local m). The views are rebuilt per chunk and the
    // chunk's devices are synced before they go out of scope, so they stay
    // valid whether launch is synchronous (default) or on a fast stream.
    const int kChunkM = core::kMoeMaxChunkM;
    const size_t y_row_bytes = static_cast<size_t>(cfg.hidden) * sizeof(float);
    const size_t idx_row_bytes = static_cast<size_t>(cfg.top_k) * sizeof(int32_t);
    const size_t gu_row_bytes = static_cast<size_t>(cfg.top_k) * 2 * cfg.inter * sizeof(float);
    const size_t act_row_bytes = static_cast<size_t>(cfg.top_k) * cfg.inter * sizeof(float);
    const size_t ye_row_bytes = static_cast<size_t>(cfg.top_k) * cfg.hidden * sizeof(float);

    // Router runs full-batch once (a tiny m x n_experts GEMM, far below any
    // launch limit): it writes the chunk-stride moe_w/sg that the per-chunk
    // expert dispatches and the full-batch merge both index with the same
    // c*kMoeMaxChunkM layout.
    {
        core::MixtureOfExpertsArgs rargs;
        rargs.x = ws_[0].y->handle();
        rargs.router_logits = ws_[0].router_logits->handle();
        rargs.shared_logits = ws_[0].shared_logits->handle();
        rargs.idx = ws_[0].moe_idx->handle();
        rargs.weights = ws_[0].moe_chunk_buf[0]->handle();
        rargs.sg = ws_[0].moe_chunk_buf[1]->handle();
        rargs.perm = (hot_cold && l < static_cast<int>(model_.expert_perm.size()))
                         ? model_.expert_perm[static_cast<size_t>(l)]->handle()
                         : nullptr;
        rargs.m = m;
        rargs.d = cfg.hidden;
        rargs.inter = cfg.inter;
        rargs.n_experts = cfg.n_experts;
        rargs.top_k = cfg.top_k;
        rargs.kind = 0;
        Status st = CallOp(0, OpCode::kMixtureOfExperts, &rargs);
        if (!st.ok()) return st;
    }

    // Copy the full-batch inputs / peer partial buffers to non-zero devices
    // once (the expert slices read them per chunk). Done before the chunk
    // loop so the per-chunk dispatches only build views.
    for (const Q4ExpertSlice& sl : lw.expert_slices) {
        int dev = sl.device;
        if (dev == 0) continue;
        Workspace& wd = ws_[static_cast<size_t>(dev)];
        PhaseClock c(&pt.moe_copy);
        AGSERVE_RETURN_IF_ERROR(
            wd.y->CopyFrom(*ws_[0].y, static_cast<size_t>(m) * cfg.hidden * sizeof(float)));
        AGSERVE_RETURN_IF_ERROR(wd.moe_idx->CopyFrom(
            *ws_[0].moe_idx, static_cast<size_t>(m) * cfg.top_k * sizeof(int32_t)));
    }

    for (int m0 = 0; m0 < m; m0 += kChunkM) {
        const int rem = m - m0;
        const int mc = rem < kChunkM ? rem : kChunkM;
        const size_t chunk_off = static_cast<size_t>(m0 / kChunkM);
        // Per-chunk views. The gu/act/ye/moe_w/sg views point into the
        // owning device's chunk buffers at row offset chunk_off*kChunkM; the
        // x/idx views point into that device's full-batch copy at row m0.
        core::MixtureOfExpertsArgs args;
        args.router_logits = ws_[0].router_logits->handle();
        args.shared_logits = ws_[0].shared_logits->handle();
        args.shared_y = ws_[0].sh_y->handle();
        args.y = ws_[0].mixer_out->handle();
        args.d = cfg.hidden;
        args.inter = cfg.inter;
        args.n_experts = cfg.n_experts;
        args.top_k = cfg.top_k;
        args.m = mc;

        // Run each expert slice on its owning device; out-of-range slots
        // write zero so the peer results can be summed directly in the
        // merge kernel.
        for (const Q4ExpertSlice& sl : lw.expert_slices) {
            int dev = sl.device;
            Workspace& wd = ws_[static_cast<size_t>(dev)];
            // Single-chunk case (m <= kChunkM, the common decode and normal
            // prefill path): all five buffers start at row 0, so pass the
            // owning buffers directly instead of allocating six temporary
            // view wrappers per layer.
            const bool direct = (m0 == 0 && mc == m);
            std::unique_ptr<DeviceBuffer> x_view, idx_view, gu_view, act_view, ye_view;
            if (direct) {
                args.x = (dev == 0 ? ws_[0].y : wd.y)->handle();
                args.idx = (dev == 0 ? ws_[0].moe_idx : wd.moe_idx)->handle();
                args.gu = wd.moe_chunk_buf[2]->handle();
                args.act = wd.moe_chunk_buf[3]->handle();
                args.ye = wd.moe_chunk_buf[4]->handle();
            } else {
                x_view = dev == 0
                              ? ws_[0].y->View(static_cast<size_t>(m0) * y_row_bytes,
                                               static_cast<size_t>(mc) * y_row_bytes)
                              : wd.y->View(static_cast<size_t>(m0) * y_row_bytes,
                                           static_cast<size_t>(mc) * y_row_bytes);
                idx_view = dev == 0
                                ? ws_[0].moe_idx->View(static_cast<size_t>(m0) * idx_row_bytes,
                                                       static_cast<size_t>(mc) * idx_row_bytes)
                                : wd.moe_idx->View(static_cast<size_t>(m0) * idx_row_bytes,
                                                   static_cast<size_t>(mc) * idx_row_bytes);
                gu_view = wd.moe_chunk_buf[2]->View(
                    chunk_off * static_cast<size_t>(kChunkM) * gu_row_bytes,
                    static_cast<size_t>(mc) * gu_row_bytes);
                act_view = wd.moe_chunk_buf[3]->View(
                    chunk_off * static_cast<size_t>(kChunkM) * act_row_bytes,
                    static_cast<size_t>(mc) * act_row_bytes);
                ye_view = wd.moe_chunk_buf[4]->View(
                    chunk_off * static_cast<size_t>(kChunkM) * ye_row_bytes,
                    static_cast<size_t>(mc) * ye_row_bytes);
                if (!x_view || !idx_view || !gu_view || !act_view || !ye_view) {
                    return Status::Error(StatusCode::kInternal, "RunMoe: chunk view alloc failed");
                }
                args.x = x_view->handle();
                args.idx = idx_view->handle();
                args.gu = gu_view->handle();
                args.act = act_view->handle();
                args.ye = ye_view->handle();
            }
            // Split-K scratch lives on the owning device's workspace. With
            // chunked dispatch the module never sees items >= its threshold
            // on long prefill, so this buffer stays untouched (its capacity
            // is fixed at kMoeScratchFloats and cannot cover split=8 at
            // m=8192); decode keeps the single-pass kernel regardless.
            args.moe_scratch = wd.moe_scratch->handle();
            args.moe_split_threshold = core::kMoeSplitThreshold;
            args.xq = wd.gemm_xq->handle();
            args.xs = wd.gemm_xs->handle();
            args.xsum = wd.gemm_xsum->handle();
            args.expert_begin = sl.expert_begin;
            args.expert_end = sl.expert_end;
            args.expert_shift = sl.expert_shift;
            // Host-resident or partially-resident slices restrict the router
            // output to the expert ids actually available on this device.
            if (!sl.slots.empty()) {
                const DeviceBuffer* slots = nullptr;
                AGSERVE_RETURN_IF_ERROR(StagedInt32(dev, sl.slots, &slots));
                args.expert_slots = slots->handle();
                args.expert_count = static_cast<int32_t>(sl.slots.size());
            } else {
                args.expert_slots = nullptr;
                args.expert_count = 0;
            }
            args.fmt_gu = ToKernelFmt(sl.gate.format);
            const DeviceBuffer* gate_w = nullptr;
            const DeviceBuffer* up_w = nullptr;
            AGSERVE_RETURN_IF_ERROR(WeightBuffer(dev, sl.gate, &gate_w));
            AGSERVE_RETURN_IF_ERROR(WeightBuffer(dev, sl.up, &up_w));
            args.w_gate_exps = gate_w->handle();
            args.w_up_exps = up_w->handle();
            // gu (kinds 1/2) and down (kind 3) are timed separately on GPU
            // slices so the hot slice's gate/up vs down cost split is
            // visible; CPU slices count toward the combined cpu total.
            double* gu_acc = (dev != 0) ? &pt.moe_slice_gpu_gu : &pt.moe_slice_cpu;
            double* down_acc = (dev != 0) ? &pt.moe_slice_gpu_down : &pt.moe_slice_cpu;
            bool fus_iq4s = (args.fmt_gu == 6 && (cfg.hidden % 32) == 0 &&
                             (cfg.inter % 16) == 0 &&
                             std::getenv("Q4_MOE_NO_IQ4S_FUSED") == nullptr);
            bool fus_q4k = (args.fmt_gu == 2 && (cfg.hidden % 256) == 0 &&
                            cfg.hidden <= 2048 && (cfg.inter % 32) == 0 &&
                            std::getenv("Q4_MOE_NO_Q4K_FUSED") == nullptr);
            bool gu_fused = (mc == 1 && (fus_iq4s || fus_q4k));
            args.kind = gu_fused ? 5 : 1;
            {
                PhaseClock c(gu_acc);
                auto mt0 = std::chrono::steady_clock::now();
                Status st = CallOp(dev, OpCode::kMixtureOfExperts, &args);
                if (std::getenv("Q4_MOE_TIMING")) {
                    double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - mt0).count();
                    std::fprintf(stderr, "[moe-m=%d] kind=%d %.3fms\n", m, args.kind, ms);
                }
                if (!st.ok()) return st;
            }
            if (!gu_fused) {
                args.kind = 2;
                PhaseClock c(gu_acc);
                auto mt0 = std::chrono::steady_clock::now();
                Status st = CallOp(dev, OpCode::kMixtureOfExperts, &args);
                if (std::getenv("Q4_MOE_TIMING")) {
                    double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - mt0).count();
                    std::fprintf(stderr, "[moe-m=%d] kind=2 %.3fms\n", m, ms);
                }
                if (!st.ok()) return st;
            }
            args.kind = 3;
            args.fmt_down = ToKernelFmt(sl.down.format);
            const DeviceBuffer* down_w = nullptr;
            AGSERVE_RETURN_IF_ERROR(WeightBuffer(dev, sl.down, &down_w));
            args.w_down_exps = down_w->handle();
            {
                PhaseClock c(down_acc);
                auto mt0 = std::chrono::steady_clock::now();
                Status st = CallOp(dev, OpCode::kMixtureOfExperts, &args);
                if (std::getenv("Q4_MOE_TIMING")) {
                    double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - mt0).count();
                    std::fprintf(stderr, "[moe-m=%d] kind=3 %.3fms\n", m, ms);
                }
                if (!st.ok()) return st;
            }
        }
        // Views go out of scope at the end of this iteration. Only async
        // launch needs a drain here; synchronous launches have already
        // completed, so the per-layer stream sync was pure overhead (~8 ms
        // per decode step across 40 layers).
        if (modules::AsyncLaunchEnabled()) {
            for (const Q4ExpertSlice& sl : lw.expert_slices) {
                modules::SyncFastStream(Dev(sl.device).handle);
            }
            modules::SyncFastStream(Dev(0).handle);
        }
    }

    // hot_cold: gather the peer-device expert partials into the full-batch
    // ye_other layout (token-major, m*top_k*D) that the merge kernel reads.
    // Each non-zero device's chunk buffer holds the same c*kChunkM layout as
    // ye_other, so one full-batch copy per device is enough.
    if (hot_cold) {
        for (const Q4ExpertSlice& sl : lw.expert_slices) {
            int dev = sl.device;
            if (dev == 0) continue;
            PhaseClock c(&pt.moe_copy);
            AGSERVE_RETURN_IF_ERROR(ws_[0].ye_other->CopyFrom(
                *ws_[static_cast<size_t>(dev)].moe_chunk_buf[4],
                static_cast<size_t>(m) * cfg.top_k * cfg.hidden * sizeof(float)));
        }
    }

    {
        PhaseClock c(&pt.moe_merge);
        Status st = Status::Ok();
        bool fuse_sh_swiglu = (m == 1 && lw.ffn_gate_shexp.format == core::QuantFormat::kQ8_0 &&
                               lw.ffn_up_shexp.format == core::QuantFormat::kQ8_0 &&
                               lw.ffn_gate_shexp.device == 0 && lw.ffn_up_shexp.device == 0 &&
                               cfg.hidden >= 32 && cfg.hidden <= 8192 && (cfg.hidden % 32) == 0 &&
                               (cfg.inter % 8) == 0 &&
                               std::getenv("Q4_Q8_NO_SWIGLU_GEMV") == nullptr);
        if (fuse_sh_swiglu) {
            const DeviceBuffer* wg = nullptr;
            const DeviceBuffer* wu = nullptr;
            AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.ffn_gate_shexp, &wg));
            AGSERVE_RETURN_IF_ERROR(WeightBuffer(0, lw.ffn_up_shexp, &wu));
            core::GemmArgs ga;
            ga.x = ws_[0].y->handle();
            ga.weight = wg->handle();
            ga.weight2 = wu->handle();
            ga.bias = ws_[0].zero_bias->handle();
            ga.y = ws_[0].sh_a->handle();
            ga.y2 = ws_[0].sh_u->handle();
            ga.scratch = ws_[0].scratch->handle();
            ga.m = 1;
            ga.n = cfg.inter;
            ga.n2 = cfg.inter;
            ga.k = cfg.hidden;
            ga.scratch_elems = ws_[0].scratch_floats;
            ga.format = lw.ffn_gate_shexp.format;
            ga.ep_act = 2;
            st = CallOp(0, OpCode::kGemm, &ga);
            if (!st.ok()) return st;
        } else {
            st = RunGemm(m, cfg.inter, cfg.hidden, lw.ffn_gate_shexp, *ws_[0].y, ws_[0].sh_g.get());
            if (!st.ok()) return st;
            st = RunGemm(m, cfg.inter, cfg.hidden, lw.ffn_up_shexp, *ws_[0].y, ws_[0].sh_u.get());
            if (!st.ok()) return st;
            core::SwiGLUArgs sw;
            sw.gate = ws_[0].sh_g->handle();
            sw.up = ws_[0].sh_u->handle();
            sw.out = ws_[0].sh_a->handle();
            sw.n = static_cast<int64_t>(m) * cfg.inter;
            st = CallOp(0, OpCode::kSwiGLU, &sw);
            if (!st.ok()) return st;
        }
        st = RunGemm(m, cfg.hidden, cfg.inter, lw.ffn_down_shexp, *ws_[0].sh_a, ws_[0].sh_y.get());
        if (!st.ok()) return st;

        // Merge runs full-batch (m x d, ~17M items at m=8192 — below the
        // device-lost threshold) and reads the chunk-stride expert buffers:
        // chunk c's tokens live at row offset c*kMoeMaxChunkM (fixed stride;
        // the last chunk's tail rows are unwritten but never indexed). The
        // router weights/sg use the same layout (moe_chunk_buf[0]/[1]).
        core::MixtureOfExpertsArgs args;
        args.x = ws_[0].y->handle();
        args.idx = ws_[0].moe_idx->handle();
        args.gu = ws_[0].moe_chunk_buf[2]->handle();
        args.act = ws_[0].moe_chunk_buf[3]->handle();
        args.ye = ws_[0].moe_chunk_buf[4]->handle();
        args.weights = ws_[0].moe_chunk_buf[0]->handle();
        args.sg = ws_[0].moe_chunk_buf[1]->handle();
        args.shared_y = ws_[0].sh_y->handle();
        args.y = ws_[0].mixer_out->handle();
        args.ye_other = hot_cold ? ws_[0].ye_other->handle() : nullptr;
        args.m = m;
        args.d = cfg.hidden;
        args.inter = cfg.inter;
        args.n_experts = cfg.n_experts;
        args.top_k = cfg.top_k;
        args.kind = 4;
        st = CallOp(0, OpCode::kMixtureOfExperts, &args);
        if (!st.ok()) return st;
    }
    (void)timing;
    return Status::Ok();
}

Status Qwen4Executor::RunWave(int m, const std::vector<int32_t>& tokens,
                              const std::vector<int32_t>& positions,
                              const std::vector<int32_t>& seq_ids_wave,
                              const std::vector<int32_t>& token_locals,
                              const std::vector<int32_t>& state_slots,
                              int n_batch_seqs,
                              const std::vector<int32_t>& seq_state_slots,
                              const std::vector<int32_t>& seq_tok_start,
                              const std::vector<int32_t>& seq_tok_count,
                              const std::vector<int32_t>& sample_rows_wave,
                              std::vector<Qwen4SlotState>& slots,
                              const std::vector<int32_t>& embed_rows,
                              const std::vector<float>& embed_override,
                              int embed_row_count) {
    const Qwen4Config& cfg = model_.cfg;
    const bool timing = TimingOn();
    // Accumulate into the shared singleton so RunMoe's sub-phase clocks (which
    // reference Pt() directly) land in the same record printed at wave end.
    PhaseTiming& pt = Pt();
    if (timing) {
        pt = PhaseTiming{};  // reset per-wave accumulators
        for (int i = 0; i < 32; ++i) { g_op_time[i] = 0; g_op_count[i] = 0; }
    }
    PhaseClock total_clock(&pt.total);
    {
        PhaseClock c(&pt.upload);
    AGSERVE_RETURN_IF_ERROR(ws_[0].tokens->Upload(tokens.data(), tokens.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_[0].positions->Upload(positions.data(), positions.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_[0].seq_ids->Upload(seq_ids_wave.data(), seq_ids_wave.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_[0].token_state_slot->Upload(state_slots.data(), state_slots.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_[0].token_local->Upload(token_locals.data(), token_locals.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_[0].seq_state_slot->Upload(seq_state_slots.data(), seq_state_slots.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_[0].seq_tok_start->Upload(seq_tok_start.data(), seq_tok_start.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_[0].seq_tok_count->Upload(seq_tok_count.data(), seq_tok_count.size() * sizeof(int32_t)));
    if (ple_dev_ != 0) {
        // PLE runs on its own device and needs the per-token / per-sequence
        // slot metadata for conv_add and the history update.
        Workspace& pw = ws_[static_cast<size_t>(ple_dev_)];
        AGSERVE_RETURN_IF_ERROR(pw.token_state_slot->Upload(state_slots.data(), state_slots.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(pw.token_local->Upload(token_locals.data(), token_locals.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(pw.seq_state_slot->Upload(seq_state_slots.data(), seq_state_slots.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(pw.seq_tok_start->Upload(seq_tok_start.data(), seq_tok_start.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(pw.seq_tok_count->Upload(seq_tok_count.data(), seq_tok_count.size() * sizeof(int32_t)));
    }
    // Per-token M-RoPE table base: a sequence slot carrying an M-RoPE table
    // selects `slot * max_positions`; plain text sequences keep -1 (1D RoPE).
    {
        std::vector<int32_t> mrope_base(static_cast<size_t>(m), -1);
        bool use_mrope = false;
        if (!slot_has_mrope_.empty()) {
            for (int t = 0; t < m; ++t) {
                int slot = state_slots[static_cast<size_t>(t)];
                if (slot >= 0 && slot < static_cast<int>(slot_has_mrope_.size()) &&
                    slot_has_mrope_[static_cast<size_t>(slot)]) {
                    mrope_base[static_cast<size_t>(t)] = slot * cfg.max_positions;
                    use_mrope = true;
                }
            }
        }
        wave_use_mrope_ = use_mrope;
        AGSERVE_RETURN_IF_ERROR(
            ws_[0].mrope_base->Upload(mrope_base.data(),
                                      mrope_base.size() * sizeof(int32_t)));
    }
    }  // phase: upload

    {
        PhaseClock c(&pt.embed);
    AGSERVE_RETURN_IF_ERROR(PreparePleEmbeddings(tokens, state_slots, slots));
    AGSERVE_RETURN_IF_ERROR(RunEmbed(m, *ws_[0].tokens, ws_[0].x.get()));
    if (embed_row_count > 0) {
        if (static_cast<int>(embed_rows.size()) != m) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "Qwen4 embed row index size mismatch");
        }
        AGSERVE_RETURN_IF_ERROR(
            ws_[0].embed_rows->Upload(embed_rows.data(),
                                      embed_rows.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(
            ws_[0].embed_override->Upload(embed_override.data(),
                                          embed_override.size() * sizeof(float)));
        core::VisionEmbedOverrideArgs oa;
        oa.x = ws_[0].x->handle();
        oa.override_data = ws_[0].embed_override->handle();
        oa.rows_idx = ws_[0].embed_rows->handle();
        oa.m = m;
        oa.dim = cfg.hidden;
        AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kVisionEmbedOverride, &oa));
    }
    }  // phase: embed
    core::HyperConnectionArgs rep;
    rep.m = m;
    rep.d = cfg.hidden;
    rep.hc = cfg.hc;
    rep.a = ws_[0].x->handle();
    rep.out = ws_[0].h->handle();
    rep.kind = 0;
    AGSERVE_RETURN_IF_ERROR(CallOp(0, OpCode::kHyperConnection, &rep));

    Q4Tensor empty;
    const int l_begin = model_.layer_begin;
    const int l_end = model_.layer_end > l_begin ? model_.layer_end : cfg.n_layers;
    bool carry_attn_norm = false;
    bool head_norm_done = false;
    for (int l = l_begin; l < l_end; ++l) {
        const Q4Layer& lw = model_.layers[static_cast<size_t>(l)];
        bool attn_nd = carry_attn_norm;
        carry_attn_norm = false;

        if (l == cfg.ple_layer) {
            PhaseClock c(&pt.ple);
            AGSERVE_RETURN_IF_ERROR(RunPle(m, n_batch_seqs, lw));
        }
        {
            PhaseClock c(&pt.hcsub_attn);
            AGSERVE_RETURN_IF_ERROR(RunHcSub(m, lw.hc_attn_norm, lw.hc_attn_down,
                                             lw.hc_attn_inject, lw.hc_attn_up, ws_[0].y.get(), attn_nd));
        }
        if (!tap_layers_.empty()) {
            const int32_t tslot = layer_tap_slot_[static_cast<size_t>(l)];
            if (tslot >= 0 && ws_[0].taps) {
                const size_t row_bytes = static_cast<size_t>(cfg.hidden) * sizeof(float);
                const size_t plane_bytes = static_cast<size_t>(max_tokens_) * row_bytes;
                const size_t chunk_bytes = static_cast<size_t>(m) * row_bytes;
                auto src = ws_[0].y->View(0, chunk_bytes);
                auto dst = ws_[0].taps->View(static_cast<size_t>(tslot) * plane_bytes,
                                             chunk_bytes);
                if (!src || !dst) {
                    return Status::Error(StatusCode::kInternal,
                                         "Qwen4 tap capture view failed");
                }
                AGSERVE_RETURN_IF_ERROR(dst->CopyFrom(*src, chunk_bytes));
            }
        }
        {
            PhaseClock c(&pt.attn_core);
            if (lw.is_qsa) {
                AGSERVE_RETURN_IF_ERROR(RunQsa(qsa_ord_[static_cast<size_t>(l)], m, n_batch_seqs));
            } else {
                AGSERVE_RETURN_IF_ERROR(RunGdn(gdn_ord_[static_cast<size_t>(l)], m, n_batch_seqs));
            }
        }
        bool hc_fuse_on = (std::getenv("Q4_HC_NO_NORM_FUSE") == nullptr);
        {
            PhaseClock c(&pt.inject);
            AGSERVE_RETURN_IF_ERROR(RunHcInject(m, ws_[0].h.get(), *ws_[0].mixer_out,
                                                hc_fuse_on ? &lw.hc_ffn_norm : nullptr,
                                                ws_[0].hn.get()));
        }

        {
            PhaseClock c(&pt.hcsub_ffn);
            AGSERVE_RETURN_IF_ERROR(RunHcSub(m, lw.hc_ffn_norm, lw.hc_ffn_down,
                                             lw.hc_ffn_inject, lw.hc_ffn_up, ws_[0].y.get(), hc_fuse_on));
        }
        {
            PhaseClock c(&pt.moe);
            AGSERVE_RETURN_IF_ERROR(RunMoe(m, lw));
        }
        {
            PhaseClock c(&pt.inject);
            bool fuse_next_attn = (hc_fuse_on && l + 1 < l_end && (l + 1) != cfg.ple_layer);
            bool fuse_head = (hc_fuse_on && !fuse_next_attn && (l + 1 >= l_end) &&
                              l_begin == 0 && l_end == cfg.n_layers && !sample_rows_wave.empty());
            const Q4Tensor* fnorm = nullptr;
            if (fuse_next_attn) {
                fnorm = &model_.layers[static_cast<size_t>(l + 1)].hc_attn_norm;
            } else if (fuse_head) {
                fnorm = &model_.output_hc_norm;
            }
            if (fuse_next_attn) carry_attn_norm = true;
            if (fuse_head) head_norm_done = true;
            AGSERVE_RETURN_IF_ERROR(RunHcInject(m, ws_[0].h.get(), *ws_[0].mixer_out,
                                                fnorm, ws_[0].hn.get()));
        }
    }

    // A layer-subset run (tight VRAM budget) stops at the loaded range: the
    // output hyper-connection and LM head would consume an incomplete hidden
    // state, so leave the logits buffer zeroed instead.
    if (l_begin != 0 || l_end != cfg.n_layers) {
        return ws_[0].logits->Zero();
    }

    // Final output hyper-connection + LM head only for rows that need logits.
    // A long prefill chunk that does not finish a sequence needs none: this
    // avoids reading the 540 MB LM-head weights for every intermediate chunk.
    if (!sample_rows_wave.empty()) {
        PhaseClock c(&pt.head);
        const int s = static_cast<int>(sample_rows_wave.size());
        if (s > max_logit_rows_) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "Qwen4 wave has too many sampled rows");
        }
        AGSERVE_RETURN_IF_ERROR(RunHcSub(m, model_.output_hc_norm, model_.output_hc_down,
                                         empty, model_.output_hc_up, ws_[0].y.get(), head_norm_done));
        bool contiguous0 = true;
        for (int i = 0; i < s; ++i) {
            if (sample_rows_wave[static_cast<size_t>(i)] != i) {
                contiguous0 = false;
                break;
            }
        }
        if (contiguous0) {
            Status st = RunGemm(s, cfg.vocab, cfg.hidden, model_.output, *ws_[0].y,
                                ws_[0].logits.get());
            if (!st.ok()) return st;
        } else {
            std::vector<std::unique_ptr<DeviceBuffer>> keep_views;
            const size_t row_bytes = static_cast<size_t>(cfg.hidden) * sizeof(float);
            for (int i = 0; i < s; ++i) {
                const int row = sample_rows_wave[static_cast<size_t>(i)];
                if (row < 0 || row >= m) {
                    return Status::Error(StatusCode::kInvalidArgument,
                                         "Qwen4 sampled row out of range");
                }
                auto src = ws_[0].y->View(static_cast<size_t>(row) * row_bytes, row_bytes);
                auto dst = ws_[0].head_in->View(static_cast<size_t>(i) * row_bytes, row_bytes);
                if (!src || !dst) {
                    return Status::Error(StatusCode::kInternal, "Qwen4 head gather view failed");
                }
                AGSERVE_RETURN_IF_ERROR(dst->CopyFrom(*src, row_bytes));
                keep_views.push_back(std::move(src));
                keep_views.push_back(std::move(dst));
            }
            Status st = RunGemm(s, cfg.vocab, cfg.hidden, model_.output, *ws_[0].head_in,
                                ws_[0].logits.get());
            if (!st.ok()) return st;
            // Views are freed when this scope ends; make sure async copies that
            // referenced them have completed first.
            if (modules::AsyncLaunchEnabled()) {
                modules::SyncFastStream(Dev(0).handle);
            }
        }
    }

    if (timing) {
        pt.total = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - total_clock.t0).count();
        const double gpu_slice = pt.moe_slice_gpu_gu + pt.moe_slice_gpu_down;
        std::fprintf(stderr,
            "[q4-timing] wave=%ld m=%d total=%.1fms | upload=%.1f embed=%.1f ple=%.1f "
            "hcsub_attn=%.1f attn=%.1f inject=%.1f hcsub_ffn=%.1f moe=%.1f "
            "(router=%.1f gpu=%.1f[gu=%.1f down=%.1f] cpu=%.1f copy=%.1f merge=%.1f) "
            "head=%.1f\n",
            pt.wave, m, pt.total * 1e3, pt.upload * 1e3, pt.embed * 1e3, pt.ple * 1e3,
            pt.hcsub_attn * 1e3, pt.attn_core * 1e3, pt.inject * 1e3, pt.hcsub_ffn * 1e3,
            pt.moe * 1e3, pt.moe_router * 1e3, gpu_slice * 1e3, pt.moe_slice_gpu_gu * 1e3,
            pt.moe_slice_gpu_down * 1e3, pt.moe_slice_cpu * 1e3,
            pt.moe_copy * 1e3, pt.moe_merge * 1e3, pt.head * 1e3);
        for (int i = 0; i < 32; ++i) {
            if (g_op_count[i] > 0) {
                std::fprintf(stderr, "[q4-op] %s count=%ld total=%.1fms avg=%.3fms\n",
                             core::OpCodeName(static_cast<OpCode>(i)), g_op_count[i],
                             g_op_time[i] * 1e3, g_op_time[i] * 1e3 / g_op_count[i]);
            }
        }
        ++Pt().wave;
    }
    return Status::Ok();
}

Status Qwen4Executor::ForwardBatch(
    const std::vector<int32_t>& tokens,
    const std::vector<int32_t>& positions,
    const std::vector<int32_t>& seq_ids,
    const std::vector<int32_t>& sample_rows,
    const std::vector<int32_t>& state_slots,
    const std::vector<int32_t>& block_table_host,
    int n_batch_seqs,
    std::vector<Qwen4SlotState>& slots,
    std::vector<float>* logits_out,
    const std::vector<int32_t>* embed_rows,
    const std::vector<float>* embed_data) {
    const int m = static_cast<int>(tokens.size());
    if (m == 0 || n_batch_seqs <= 0 || m > max_tokens_ || n_batch_seqs > max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 invalid ForwardBatch size");
    }
    const Qwen4Config& cfg = model_.cfg;
    if (embed_rows != nullptr && embed_data != nullptr) {
        if (embed_rows->size() != tokens.size()) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "Qwen4 embed row index size mismatch");
        }
    } else {
        embed_rows = nullptr;
        embed_data = nullptr;
    }
    // Partition tokens by batch-local sequence, preserving chronological order.
    // A single wave now carries every token of the batch: sequences are packed
    // contiguously (seq_id q owns rows [seq_start[q], seq_start[q]+count[q])),
    // so linear projections batch across all tokens and the few stateful
    // recurrences advance a sequence's tokens in order inside their kernel.
    std::vector<std::vector<int>> seq_tokens(static_cast<size_t>(n_batch_seqs));
    for (int t = 0; t < m; ++t) {
        int s = seq_ids[static_cast<size_t>(t)];
        if (s < 0 || s >= n_batch_seqs) {
            return Status::Error(StatusCode::kInvalidArgument, "Qwen4 invalid seq_id");
        }
        seq_tokens[static_cast<size_t>(s)].push_back(t);
    }
    std::vector<int> active_seq;
    for (int s = 0; s < n_batch_seqs; ++s) {
        if (!seq_tokens[static_cast<size_t>(s)].empty()) active_seq.push_back(s);
    }
    const int nb_active = static_cast<int>(active_seq.size());
    std::vector<int32_t> w_tok, w_pos, w_slot, w_seq_ids, w_local;
    std::vector<int32_t> seq_slots(static_cast<size_t>(nb_active));
    std::vector<int32_t> seq_start(static_cast<size_t>(nb_active));
    std::vector<int32_t> seq_count(static_cast<size_t>(nb_active));
    std::vector<int32_t> w_bt(static_cast<size_t>(nb_active) * max_blocks_per_seq_);
    std::vector<int> tok_to_row(static_cast<size_t>(m), -1);
    std::vector<int32_t> w_embed_rows;
    std::vector<float> w_embed_override;
    int embed_row_count = 0;
    if (embed_rows) {
        w_embed_rows.reserve(static_cast<size_t>(m));
    }
    w_tok.reserve(static_cast<size_t>(m));
    w_pos.reserve(static_cast<size_t>(m));
    w_slot.reserve(static_cast<size_t>(m));
    w_seq_ids.reserve(static_cast<size_t>(m));
    w_local.reserve(static_cast<size_t>(m));
    for (int q = 0; q < nb_active; ++q) {
        int s = active_seq[static_cast<size_t>(q)];
        const auto& v = seq_tokens[static_cast<size_t>(s)];
        seq_slots[static_cast<size_t>(q)] = state_slots[static_cast<size_t>(v.front())];
        seq_start[static_cast<size_t>(q)] = static_cast<int32_t>(w_tok.size());
        seq_count[static_cast<size_t>(q)] = static_cast<int32_t>(v.size());
        for (size_t k = 0; k < v.size(); ++k) {
            int t = v[k];
            int row = static_cast<int>(w_tok.size());
            tok_to_row[static_cast<size_t>(t)] = row;
            w_tok.push_back(tokens[static_cast<size_t>(t)]);
            w_pos.push_back(positions[static_cast<size_t>(t)]);
            w_slot.push_back(state_slots[static_cast<size_t>(t)]);
            w_seq_ids.push_back(static_cast<int32_t>(q));
            w_local.push_back(static_cast<int32_t>(k));
            if (embed_rows) {
                const int32_t src_row = (*embed_rows)[static_cast<size_t>(t)];
                if (src_row >= 0) {
                    const size_t off = static_cast<size_t>(src_row) * cfg.hidden;
                    if (off + static_cast<size_t>(cfg.hidden) > embed_data->size()) {
                        return Status::Error(StatusCode::kInvalidArgument,
                                             "Qwen4 embed override row out of range");
                    }
                    w_embed_rows.push_back(embed_row_count++);
                    w_embed_override.insert(w_embed_override.end(),
                                            embed_data->begin() + off,
                                            embed_data->begin() + off + cfg.hidden);
                } else {
                    w_embed_rows.push_back(-1);
                }
            }
        }
        const int* bt = &block_table_host[static_cast<size_t>(s) * max_blocks_per_seq_];
        std::memcpy(&w_bt[static_cast<size_t>(q) * max_blocks_per_seq_], bt,
                    static_cast<size_t>(max_blocks_per_seq_) * sizeof(int32_t));
    }

    // Map requested sample tokens to their rows in the packed wave.
    int s = static_cast<int>(sample_rows.size());
    logits_out->assign(static_cast<size_t>(s) * cfg.vocab, 0.0f);
    std::vector<int> sample_wave_pos(static_cast<size_t>(s), -1);
    std::vector<int32_t> sample_rows_wave;
    int wave_samples = 0;
    for (int i = 0; i < s; ++i) {
        int t = sample_rows[static_cast<size_t>(i)];
        if (t < 0 || t >= m) continue;
        int row = tok_to_row[static_cast<size_t>(t)];
        if (row < 0) continue;
        sample_wave_pos[static_cast<size_t>(i)] = wave_samples++;
        sample_rows_wave.push_back(row);
    }
    if (wave_samples > max_logit_rows_) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "Qwen4 sample_rows exceeds logits row capacity");
    }

    AGSERVE_RETURN_IF_ERROR(ws_[0].block_table->Upload(
        w_bt.data(), w_bt.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(RunWave(m, w_tok, w_pos, w_seq_ids, w_local, w_slot,
                                    nb_active, seq_slots, seq_start, seq_count,
                                    sample_rows_wave, slots, w_embed_rows,
                                    w_embed_override, embed_row_count));

    // Remember each sequence's last-token target residual for MTP drafting.
    if (model_.has_mtp) {
        if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
        const size_t row_bytes = static_cast<size_t>(cfg.hc_dim) * sizeof(float);
        std::vector<std::unique_ptr<DeviceBuffer>> keep;
        for (int q = 0; q < nb_active; ++q) {
            int slot = seq_slots[static_cast<size_t>(q)];
            if (slot < 0 || slot >= max_seqs_) continue;
            int last_row = seq_start[static_cast<size_t>(q)] + seq_count[static_cast<size_t>(q)] - 1;
            auto src = ws_[0].h->View(static_cast<size_t>(last_row) * row_bytes, row_bytes);
            auto dst = ws_[0].slot_resid->View(static_cast<size_t>(slot) * row_bytes, row_bytes);
            if (!src || !dst) {
                return Status::Error(StatusCode::kInternal, "Qwen4 slot residual view failed");
            }
            AGSERVE_RETURN_IF_ERROR(dst->CopyFrom(*src, row_bytes));
            keep.push_back(std::move(src));
            keep.push_back(std::move(dst));
        }
        if (modules::AsyncLaunchEnabled()) modules::SyncFastStream(Dev(0).handle);
    }

    if (wave_samples > 0) {
        std::vector<float> buf(static_cast<size_t>(wave_samples) * cfg.vocab);
        AGSERVE_RETURN_IF_ERROR(ws_[0].logits->Download(buf.data(), buf.size() * sizeof(float)));
        for (int i = 0; i < s; ++i) {
            int pos = sample_wave_pos[static_cast<size_t>(i)];
            if (pos < 0) continue;
            std::memcpy(&(*logits_out)[static_cast<size_t>(i) * cfg.vocab],
                        &buf[static_cast<size_t>(pos) * cfg.vocab],
                        static_cast<size_t>(cfg.vocab) * sizeof(float));
        }
    }
    return Status::Ok();
}

}  // namespace agserve::runtime
