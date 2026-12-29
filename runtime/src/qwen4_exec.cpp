#include "qwen4.h"

#include <ace.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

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

void DequantIq4NlRow(const uint8_t* src, float* dst, int n_heads, int head_dim) {
    int blocks = head_dim / 32;
    int row_bytes = blocks * 18;
    for (int h = 0; h < n_heads; ++h) {
        const uint8_t* row = src + h * row_bytes;
        float* out = dst + h * head_dim;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 18;
            unsigned short bits = static_cast<unsigned short>(p[0] | (p[1] << 8));
            float d = ace_cpu_f16_to_f32(bits);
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

Status Qwen4Executor::Alloc(size_t bytes, std::unique_ptr<DeviceBuffer>* out) {
    Status st;
    *out = DeviceBuffer::Allocate(dev_, bytes, &st);
    return st;
}

Status Qwen4Executor::CallOp(OpCode op, const void* args) {
    auto* reg = &core::ModuleRegistry::Instance();
    ComputeModule* mod = reg->ModuleForOp(op);
    if (!mod) {
        return Status::Error(StatusCode::kFailedPrecondition,
                             std::string("missing compute module for ") + core::OpCodeName(op));
    }
    OpCall call;
    call.op = op;
    call.device = reinterpret_cast<core::DeviceHandle>(dev_.handle);
    call.args = args;
    return mod->Execute(call);
}

Status Qwen4Executor::RunGemm(int m, int n, int k, const Q4Tensor& w,
                              const DeviceBuffer& x, DeviceBuffer* y) {
    core::GemmArgs args;
    args.x = x.handle();
    args.weight = w.buf->handle();
    args.bias = ws_.zero_bias->handle();
    args.y = y->handle();
    args.scratch = ws_.scratch->handle();
    args.m = m;
    args.n = n;
    args.k = k;
    args.scratch_elems = 16384;
    args.format = w.format;
    return CallOp(OpCode::kGemm, &args);
}

Status Qwen4Executor::RunEmbed(int m, const DeviceBuffer& tokens, DeviceBuffer* out) {
    core::EmbeddingArgs args;
    args.token_ids = tokens.handle();
    args.weight = model_.token_embd.buf->handle();
    args.out = out->handle();
    args.n_tokens = m;
    args.vocab = model_.cfg.vocab;
    args.dim = model_.cfg.hidden;
    args.format = model_.token_embd.format;
    return CallOp(OpCode::kEmbedding, &args);
}

core::Result<std::unique_ptr<Qwen4Executor>> Qwen4Executor::Create(
    const Qwen4Model& model, const AceDeviceRef& dev, int max_tokens,
    int max_seqs, int max_blocks_per_seq, int kv_block_size,
    const Qwen4KvCache& kv) {
    auto exec = std::unique_ptr<Qwen4Executor>(new Qwen4Executor(model, dev, kv));
    exec->max_tokens_ = max_tokens;
    exec->max_seqs_ = max_seqs;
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
    exec->qsa_ord_.assign(static_cast<size_t>(cfg.n_layers), -1);
    exec->gdn_ord_.assign(static_cast<size_t>(cfg.n_layers), -1);
    for (int l = 0; l < cfg.n_layers; ++l) {
        if (model.layers[static_cast<size_t>(l)].is_qsa) {
            exec->qsa_ord_[static_cast<size_t>(l)] = static_cast<int>(exec->qsa_layers_.size());
            exec->qsa_layers_.push_back(l);
        } else {
            exec->gdn_ord_[static_cast<size_t>(l)] = static_cast<int>(exec->gdn_layers_.size());
            exec->gdn_layers_.push_back(l);
        }
    }

    Workspace& w = exec->ws_;
    int M = max_tokens;
    int nb = max_seqs;
    int D = cfg.hidden;
    int HC = cfg.hc_dim;
    int rank = cfg.hc_rank;
    int gdn_val = cfg.gdn_hv * cfg.gdn_s;
    int qsa_out_dim = cfg.qsa_heads * cfg.qsa_head_dim;
    int idx_heads_dim = cfg.idx_heads * cfg.idx_dim;
    auto A = [&](size_t bytes, std::unique_ptr<DeviceBuffer>* dst) -> Status {
        return exec->Alloc(bytes, dst);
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
    if (!(st = F(static_cast<size_t>(M) * cfg.top_k, &w.moe_w)).ok()) return st;
    if (!(st = F(M, &w.sg)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.top_k * 2 * cfg.inter, &w.gu)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.top_k * cfg.inter, &w.act)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.top_k * D, &w.ye)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.inter, &w.sh_g)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.inter, &w.sh_u)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * cfg.inter, &w.sh_a)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * D, &w.sh_y)).ok()) return st;

    if (!(st = F(static_cast<size_t>(M) * cfg.ple_dim, &w.ple_emb)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * HC, &w.ple_key)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * D, &w.ple_val)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * HC, &w.ple_gv)).ok()) return st;
    if (!(st = F(static_cast<size_t>(M) * HC, &w.ple_gvn)).ok()) return st;

    if (!(st = F(16384, &w.scratch)).ok()) return st;
    if (!(st = F(cfg.vocab, &w.zero_bias)).ok()) return st;
    st = w.zero_bias->Zero();
    if (!st.ok()) return st;
    if (!(st = F(static_cast<size_t>(nb) * cfg.vocab, &w.logits)).ok()) return st;

    // Persistent recurrent state: one contiguous buffer per layer, slots
    // indexed by `slot * stride` to match the compute kernels directly.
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
    if (!(st = F(static_cast<size_t>(nb) * exec->ple_hist_stride_, &w.ple_hist)).ok()) return st;
    if (!(st = w.ple_hist->Zero()).ok()) return st;
    return std::unique_ptr<Qwen4Executor>(std::move(exec));
}

void Qwen4Executor::ResetSlot(int slot) {
    if (slot < 0 || slot >= max_seqs_) return;
    auto zero_elems = [](DeviceBuffer& b, int64_t stride, int slot_index) {
        const size_t bytes = static_cast<size_t>(stride) * sizeof(float);
        (void)b.ZeroRange(static_cast<size_t>(slot_index) * bytes, bytes);
    };
    for (auto& b : ws_.gdn_state) if (b) zero_elems(*b, gdn_state_stride_, slot);
    for (auto& b : ws_.gdn_hist) if (b) zero_elems(*b, gdn_hist_stride_, slot);
    for (auto& b : ws_.idx_state) if (b) zero_elems(*b, idx_state_stride_, slot);
    if (ws_.ple_hist) zero_elems(*ws_.ple_hist, ple_hist_stride_, slot);
}

Status Qwen4Executor::PreparePleEmbeddings(const std::vector<int32_t>& tokens,
                                           const std::vector<int32_t>& state_slots,
                                           std::vector<Qwen4SlotState>& slots) {
    int m = static_cast<int>(tokens.size());
    const Qwen4Config& cfg = model_.cfg;
    std::vector<float> emb(static_cast<size_t>(m) * cfg.ple_dim);
    const uint8_t* base = model_.collection->Data(model_.ple_embeddings);
    if (!base) return Status::Error(StatusCode::kInternal, "null PLE embedding table");
    size_t row_bytes = (128 / 32) * 18;  // 72 bytes per 128-element head row
    uint64_t max_row = model_.ple_embeddings.info->n_elements / 128;
    uint32_t rows[16];
    std::vector<int32_t> one(1);
    for (int t = 0; t < m; ++t) {
        int slot = state_slots[static_cast<size_t>(t)];
        if (slot < 0 || slot >= static_cast<int>(slots.size())) {
            return Status::Error(StatusCode::kInternal, "invalid PLE state slot");
        }
        auto& ctx = slots[static_cast<size_t>(slot)].ple_ctx;
        one[0] = tokens[static_cast<size_t>(t)];
        PleHashRows(cfg, one, ctx, rows);
        for (int h = 0; h < 16; ++h) {
            uint64_t row = rows[h];
            if (row >= max_row) {
                return Status::Error(StatusCode::kInternal, "PLE hash row out of range");
            }
            DequantIq4NlRow(base + static_cast<size_t>(row) * row_bytes,
                            &emb[static_cast<size_t>(t) * cfg.ple_dim + h * 128], 1, 128);
        }
        ctx[0] = ctx[1];
        ctx[1] = one[0];
    }
    return ws_.ple_emb->Upload(emb.data(), emb.size() * sizeof(float));
}

Status Qwen4Executor::RunPle(int m, const Q4Layer& lw) {
    const Qwen4Config& cfg = model_.cfg;
    Status st = RunGemm(m, cfg.hc_dim, cfg.ple_dim, lw.ple_key, *ws_.ple_emb, ws_.ple_key.get());
    if (!st.ok()) return st;
    st = RunGemm(m, cfg.hidden, cfg.ple_dim, lw.ple_value, *ws_.ple_emb, ws_.ple_val.get());
    if (!st.ok()) return st;
    core::PerLayerEmbeddingArgs args;
    args.ple_key = ws_.ple_key->handle();
    args.h = ws_.h->handle();
    args.ple_val = ws_.ple_val->handle();
    args.norm_key = lw.ple_norm_key.buf->handle();
    args.norm_query = lw.ple_norm_query.buf->handle();
    args.norm_conv = lw.ple_norm_conv.buf->handle();
    args.gv = ws_.ple_gv->handle();
    args.gvn = ws_.ple_gvn->handle();
    args.conv_w = lw.ple_conv1d.buf->handle();
    args.hist = ws_.ple_hist->handle();
    args.token_state_slot = ws_.token_state_slot->handle();
    args.token_local = ws_.token_local->handle();
    args.seq_state_slot = ws_.seq_state_slot->handle();
    args.seq_tok_start = ws_.seq_tok_start->handle();
    args.seq_tok_count = ws_.seq_tok_count->handle();
    args.m = m;
    args.d = cfg.hidden;
    args.hc = cfg.hc;
    args.hist_stride = ple_hist_stride_;
    args.n_batch_seqs = m;
    args.eps = cfg.eps;
    args.kind = 0;
    st = CallOp(OpCode::kPerLayerEmbedding, &args);
    if (!st.ok()) return st;
    args.kind = 1;
    st = CallOp(OpCode::kPerLayerEmbedding, &args);
    if (!st.ok()) return st;
    args.kind = 2;
    return CallOp(OpCode::kPerLayerEmbedding, &args);
}

Status Qwen4Executor::RunHcSub(int m, const Q4Tensor& norm, const Q4Tensor& down,
                               const Q4Tensor& inject, const Q4Tensor& up,
                               DeviceBuffer* x_out) {
    const Qwen4Config& cfg = model_.cfg;
    core::HyperConnectionArgs args;
    args.m = m;
    args.d = cfg.hidden;
    args.hc = cfg.hc;
    args.rank = cfg.hc_rank;
    args.eps = cfg.eps;
    args.a = ws_.h->handle();
    args.b = norm.buf->handle();
    args.out = ws_.hn->handle();
    args.kind = 1;
    Status st = CallOp(OpCode::kHyperConnection, &args);
    if (!st.ok()) return st;
    st = RunGemm(m, cfg.hc_rank, cfg.hc_dim, down, *ws_.hn, ws_.t.get());
    if (!st.ok()) return st;
    if (inject.buf) {
        st = RunGemm(m, cfg.hc, cfg.hc_dim, inject, *ws_.hn, ws_.raw.get());
        if (!st.ok()) return st;
    }
    args.kind = 2;
    args.a = nullptr;
    args.out = ws_.t->handle();
    st = CallOp(OpCode::kHyperConnection, &args);
    if (!st.ok()) return st;
    st = RunGemm(m, cfg.hc_dim, cfg.hc_rank, up, *ws_.t, ws_.u.get());
    if (!st.ok()) return st;
    args.kind = 3;
    args.a = ws_.u->handle();
    args.b = ws_.hn->handle();
    args.out = x_out->handle();
    st = CallOp(OpCode::kHyperConnection, &args);
    return st;
}

Status Qwen4Executor::RunHcInject(int m, DeviceBuffer* h, const DeviceBuffer& y) {
    core::HyperConnectionArgs args;
    args.m = m;
    args.d = model_.cfg.hidden;
    args.hc = model_.cfg.hc;
    args.eps = model_.cfg.eps;
    args.a = h->handle();
    args.b = y.handle();
    args.c = ws_.raw->handle();
    args.kind = 4;
    return CallOp(OpCode::kHyperConnection, &args);
}

Status Qwen4Executor::RunGdn(int gdn_ord, int m) {
    const Qwen4Config& cfg = model_.cfg;
    const Q4Layer& lw = model_.layers[static_cast<size_t>(gdn_layers_[static_cast<size_t>(gdn_ord)])];
    int C = cfg.gdn_conv_dim;
    int hv = cfg.gdn_hv;
    int hk = cfg.gdn_hk;
    int S = cfg.gdn_s;
    Status st = RunGemm(m, C, cfg.hidden, lw.attn_qkv, *ws_.y, ws_.qkv.get());
    if (!st.ok()) return st;
    st = RunGemm(m, hv * S, cfg.hidden, lw.attn_gate, *ws_.y, ws_.z.get());
    if (!st.ok()) return st;
    st = RunGemm(m, 2 * hv, cfg.hidden, lw.ssm_beta_alpha, *ws_.y, ws_.ba.get());
    if (!st.ok()) return st;

    core::GatedDeltaNetArgs args;
    args.m = m;
    args.conv_dim = C;
    args.hv = hv;
    args.hk = hk;
    args.s_dim = S;
    args.tap = cfg.gdn_tap;
    args.hist_stride = gdn_hist_stride_;
    args.state_stride = gdn_state_stride_;
    args.n_batch_seqs = m;
    args.eps = cfg.eps;
    args.qkv = ws_.qkv->handle();
    args.h = ws_.gdn_h->handle();
    args.z = ws_.z->handle();
    args.oc = ws_.oc->handle();
    args.y = ws_.y->handle();
    args.conv_w = lw.ssm_conv1d.buf->handle();
    args.hist = ws_.gdn_hist[static_cast<size_t>(gdn_ord)]->handle();
    args.state = ws_.gdn_state[static_cast<size_t>(gdn_ord)]->handle();
    args.ba = ws_.ba->handle();
    args.dt_bias = lw.ssm_dt_bias.buf->handle();
    args.ssm_a = lw.ssm_a.buf->handle();
    args.gate = ws_.gate->handle();
    args.beta = ws_.beta->handle();
    args.norm = lw.ssm_norm.buf->handle();
    args.token_state_slot = ws_.token_state_slot->handle();
    args.token_local = ws_.token_local->handle();
    args.seq_state_slot = ws_.seq_state_slot->handle();
    args.seq_tok_start = ws_.seq_tok_start->handle();
    args.seq_tok_count = ws_.seq_tok_count->handle();

    args.kind = 0;  // conv + silu
    st = CallOp(OpCode::kGatedDeltaNet, &args);
    if (!st.ok()) return st;
    args.kind = 1;  // l2 over q/k heads
    st = CallOp(OpCode::kGatedDeltaNet, &args);
    if (!st.ok()) return st;
    args.kind = 2;  // hist_upd
    st = CallOp(OpCode::kGatedDeltaNet, &args);
    if (!st.ok()) return st;
    args.kind = 3;  // gates
    st = CallOp(OpCode::kGatedDeltaNet, &args);
    if (!st.ok()) return st;
    args.kind = 4;  // state_step
    st = CallOp(OpCode::kGatedDeltaNet, &args);
    if (!st.ok()) return st;
    args.kind = 5;  // out_norm -> ws_.y
    st = CallOp(OpCode::kGatedDeltaNet, &args);
    if (!st.ok()) return st;
    return RunGemm(m, cfg.hidden, hv * S, lw.ssm_out, *ws_.y, ws_.mixer_out.get());
}

Status Qwen4Executor::RunQsa(int qsa_ord, int m) {
    const Qwen4Config& cfg = model_.cfg;
    const Q4Layer& lw = model_.layers[static_cast<size_t>(qsa_layers_[static_cast<size_t>(qsa_ord)])];
    int qsa_out_dim = cfg.qsa_heads * cfg.qsa_head_dim;
    int kv_dim = cfg.qsa_kv_heads * cfg.qsa_head_dim;
    Status st = RunGemm(m, qsa_out_dim * 2, cfg.hidden, lw.attn_q, *ws_.y, ws_.q_full.get());
    if (!st.ok()) return st;
    st = RunGemm(m, kv_dim, cfg.hidden, lw.attn_k, *ws_.y, ws_.k_raw.get());
    if (!st.ok()) return st;
    st = RunGemm(m, kv_dim, cfg.hidden, lw.attn_v, *ws_.y, ws_.v_raw.get());
    if (!st.ok()) return st;
    st = RunGemm(m, cfg.idx_heads * cfg.idx_dim, cfg.hidden, lw.idx_q_proj, *ws_.y, ws_.idx_q_raw.get());
    if (!st.ok()) return st;
    st = RunGemm(m, cfg.idx_dim, cfg.hidden, lw.idx_k_proj, *ws_.y, ws_.idx_k_raw.get());
    if (!st.ok()) return st;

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
    a.n_batch_seqs = m;
    a.state_stride = idx_state_stride_;
    a.tail_offset = tail_offset_;
    a.dead_offset = dead_offset_;
    a.pooled_offset = pooled_offset_;
    a.pooled_stride = pooled_stride_;
    a.eps = cfg.eps;
    a.q_full = ws_.q_full->handle();
    a.k_raw = ws_.k_raw->handle();
    a.v_raw = ws_.v_raw->handle();
    a.q_norm = lw.attn_q_norm.buf->handle();
    a.k_norm = lw.attn_k_norm.buf->handle();
    a.q = ws_.q->handle();
    a.k = ws_.k->handle();
    a.idx_q_raw = ws_.idx_q_raw->handle();
    a.idx_k_raw = ws_.idx_k_raw->handle();
    a.idx_q_norm = lw.idx_q_norm.buf->handle();
    a.idx_k_norm = lw.idx_k_norm.buf->handle();
    a.idx_q = ws_.idx_q->handle();
    a.cos_table = model_.rope_cos->handle();
    a.sin_table = model_.rope_sin->handle();
    a.idx_mean = ws_.idx_mean->handle();
    const auto& layers = kv_.Layers();
    a.k_cache = layers[static_cast<size_t>(qsa_ord) * 2]->handle();
    a.v_cache = layers[static_cast<size_t>(qsa_ord) * 2 + 1]->handle();
    a.block_table = ws_.block_table->handle();
    a.positions = ws_.positions->handle();
    a.seq_ids = ws_.seq_ids->handle();
    a.token_state_slot = ws_.token_state_slot->handle();
    a.token_local = ws_.token_local->handle();
    a.seq_state_slot = ws_.seq_state_slot->handle();
    a.seq_tok_start = ws_.seq_tok_start->handle();
    a.seq_tok_count = ws_.seq_tok_count->handle();
    a.idx_state = ws_.idx_state[static_cast<size_t>(qsa_ord)]->handle();
    a.idx_scores = ws_.idx_scores->handle();
    a.attn_w = ws_.attn_w->handle();
    a.ids = ws_.ids->handle();
    a.n_ids = ws_.n_ids->handle();
    a.out = ws_.qsa_out->handle();

    static const int kOrder[] = {0, 2, 1, 3, 4, 5, 6, 7, 8};
    for (int kind : kOrder) {
        a.kind = kind;
        st = CallOp(OpCode::kSparseAttention, &a);
        if (!st.ok()) return st;
    }
    return RunGemm(m, cfg.hidden, qsa_out_dim, lw.attn_output, *ws_.qsa_out, ws_.mixer_out.get());
}

Status Qwen4Executor::RunMoe(int m, const Q4Layer& lw) {
    const Qwen4Config& cfg = model_.cfg;
    Status st = RunGemm(m, cfg.n_experts, cfg.hidden, lw.router, *ws_.y, ws_.router_logits.get());
    if (!st.ok()) return st;
    st = RunGemm(m, 1, cfg.hidden, lw.shared_logit_vec, *ws_.y, ws_.shared_logits.get());
    if (!st.ok()) return st;
    core::MixtureOfExpertsArgs args;
    args.x = ws_.y->handle();
    args.router_logits = ws_.router_logits->handle();
    args.shared_logits = ws_.shared_logits->handle();
    args.idx = ws_.moe_idx->handle();
    args.weights = ws_.moe_w->handle();
    args.sg = ws_.sg->handle();
    args.gu = ws_.gu->handle();
    args.act = ws_.act->handle();
    args.ye = ws_.ye->handle();
    args.shared_y = ws_.sh_y->handle();
    args.y = ws_.mixer_out->handle();
    args.m = m;
    args.d = cfg.hidden;
    args.inter = cfg.inter;
    args.n_experts = cfg.n_experts;
    args.top_k = cfg.top_k;
    args.kind = 0;
    st = CallOp(OpCode::kMixtureOfExperts, &args);
    if (!st.ok()) return st;

    args.kind = 1;
    args.fmt_gu = ToKernelFmt(lw.ffn_gate_exps.format);
    args.w_gate_exps = lw.ffn_gate_exps.buf->handle();
    args.w_up_exps = lw.ffn_up_exps.buf->handle();
    st = CallOp(OpCode::kMixtureOfExperts, &args);
    if (!st.ok()) return st;

    args.kind = 2;
    st = CallOp(OpCode::kMixtureOfExperts, &args);
    if (!st.ok()) return st;

    st = RunGemm(m, cfg.inter, cfg.hidden, lw.ffn_gate_shexp, *ws_.y, ws_.sh_g.get());
    if (!st.ok()) return st;
    st = RunGemm(m, cfg.inter, cfg.hidden, lw.ffn_up_shexp, *ws_.y, ws_.sh_u.get());
    if (!st.ok()) return st;
    {
        core::SwiGLUArgs sw;
        sw.gate = ws_.sh_g->handle();
        sw.up = ws_.sh_u->handle();
        sw.out = ws_.sh_a->handle();
        sw.n = static_cast<int64_t>(m) * cfg.inter;
        st = CallOp(OpCode::kSwiGLU, &sw);
        if (!st.ok()) return st;
    }
    st = RunGemm(m, cfg.hidden, cfg.inter, lw.ffn_down_shexp, *ws_.sh_a, ws_.sh_y.get());
    if (!st.ok()) return st;

    args.kind = 3;
    args.fmt_down = ToKernelFmt(lw.ffn_down_exps.format);
    args.w_down_exps = lw.ffn_down_exps.buf->handle();
    st = CallOp(OpCode::kMixtureOfExperts, &args);
    if (!st.ok()) return st;

    args.kind = 4;
    return CallOp(OpCode::kMixtureOfExperts, &args);
}

Status Qwen4Executor::RunWave(int m, const std::vector<int32_t>& tokens,
                              const std::vector<int32_t>& positions,
                              const std::vector<int32_t>& state_slots,
                              std::vector<Qwen4SlotState>& slots) {
    const Qwen4Config& cfg = model_.cfg;
    AGSERVE_RETURN_IF_ERROR(ws_.tokens->Upload(tokens.data(), tokens.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_.positions->Upload(positions.data(), positions.size() * sizeof(int32_t)));
    std::vector<int32_t> seq_local(static_cast<size_t>(m));
    std::vector<int32_t> tok_local(static_cast<size_t>(m), 0);
    std::vector<int32_t> ones(static_cast<size_t>(m), 1);
    for (int i = 0; i < m; ++i) seq_local[static_cast<size_t>(i)] = i;
    AGSERVE_RETURN_IF_ERROR(ws_.seq_ids->Upload(seq_local.data(), seq_local.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_.token_state_slot->Upload(state_slots.data(), state_slots.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_.token_local->Upload(tok_local.data(), tok_local.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_.seq_state_slot->Upload(state_slots.data(), state_slots.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_.seq_tok_start->Upload(seq_local.data(), seq_local.size() * sizeof(int32_t)));
    AGSERVE_RETURN_IF_ERROR(ws_.seq_tok_count->Upload(ones.data(), ones.size() * sizeof(int32_t)));

    AGSERVE_RETURN_IF_ERROR(PreparePleEmbeddings(tokens, state_slots, slots));
    AGSERVE_RETURN_IF_ERROR(RunEmbed(m, *ws_.tokens, ws_.x.get()));
    core::HyperConnectionArgs rep;
    rep.m = m;
    rep.d = cfg.hidden;
    rep.hc = cfg.hc;
    rep.a = ws_.x->handle();
    rep.out = ws_.h->handle();
    rep.kind = 0;
    AGSERVE_RETURN_IF_ERROR(CallOp(OpCode::kHyperConnection, &rep));

    Q4Tensor empty;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const Q4Layer& lw = model_.layers[static_cast<size_t>(l)];
        if (l == cfg.ple_layer) {
            AGSERVE_RETURN_IF_ERROR(RunPle(m, lw));
        }
        AGSERVE_RETURN_IF_ERROR(RunHcSub(m, lw.hc_attn_norm, lw.hc_attn_down,
                                         lw.hc_attn_inject, lw.hc_attn_up, ws_.y.get()));
        if (lw.is_qsa) {
            AGSERVE_RETURN_IF_ERROR(RunQsa(qsa_ord_[static_cast<size_t>(l)], m));
        } else {
            AGSERVE_RETURN_IF_ERROR(RunGdn(gdn_ord_[static_cast<size_t>(l)], m));
        }
        AGSERVE_RETURN_IF_ERROR(RunHcInject(m, ws_.h.get(), *ws_.mixer_out));

        AGSERVE_RETURN_IF_ERROR(RunHcSub(m, lw.hc_ffn_norm, lw.hc_ffn_down,
                                         lw.hc_ffn_inject, lw.hc_ffn_up, ws_.y.get()));
        AGSERVE_RETURN_IF_ERROR(RunMoe(m, lw));
        AGSERVE_RETURN_IF_ERROR(RunHcInject(m, ws_.h.get(), *ws_.mixer_out));
    }

    // Final output hyper-connection: norm + down + up + mix (no inject).
    AGSERVE_RETURN_IF_ERROR(RunHcSub(m, model_.output_hc_norm, model_.output_hc_down,
                                     empty, model_.output_hc_up, ws_.y.get()));
    return RunGemm(m, cfg.vocab, cfg.hidden, model_.output, *ws_.y, ws_.logits.get());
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
    std::vector<float>* logits_out) {
    const int m = static_cast<int>(tokens.size());
    if (m == 0 || n_batch_seqs <= 0 || m > max_tokens_ || n_batch_seqs > max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 invalid ForwardBatch size");
    }
    const Qwen4Config& cfg = model_.cfg;
    // Partition tokens by batch-local sequence, preserving chronological order.
    std::vector<std::vector<int>> seq_tokens(static_cast<size_t>(n_batch_seqs));
    std::vector<int> seq_slot(static_cast<size_t>(n_batch_seqs), -1);
    for (int t = 0; t < m; ++t) {
        int s = seq_ids[static_cast<size_t>(t)];
        if (s < 0 || s >= n_batch_seqs) {
            return Status::Error(StatusCode::kInvalidArgument, "Qwen4 invalid seq_id");
        }
        seq_tokens[static_cast<size_t>(s)].push_back(t);
        if (seq_slot[static_cast<size_t>(s)] < 0) {
            seq_slot[static_cast<size_t>(s)] = state_slots[static_cast<size_t>(t)];
        }
    }
    int max_len = 0;
    for (const auto& v : seq_tokens) max_len = std::max(max_len, static_cast<int>(v.size()));

    // Map each sample row to (wave step, wave-local row).
    int s = static_cast<int>(sample_rows.size());
    std::vector<std::pair<int, int>> sample_at(static_cast<size_t>(s), {-1, -1});
    for (int i = 0; i < s; ++i) {
        int t = sample_rows[static_cast<size_t>(i)];
        int seq = seq_ids[static_cast<size_t>(t)];
        if (seq < 0 || seq >= n_batch_seqs) continue;
        const auto& v = seq_tokens[static_cast<size_t>(seq)];
        for (int k = 0; k < static_cast<int>(v.size()); ++k) {
            if (v[static_cast<size_t>(k)] == t) {
                sample_at[static_cast<size_t>(i)] = {k, seq};
                break;
            }
        }
    }
    logits_out->assign(static_cast<size_t>(s) * cfg.vocab, 0.0f);

    // A "wave" holds at most one token per sequence so that sequential stateful
    // recurrences (GDN state, PLE conv history, QSA indexer tail/pooled) are
    // exact while linear projections still batch across all sequences.
    for (int step = 0; step < max_len; ++step) {
        std::vector<int32_t> w_tok, w_pos, w_slot, w_bt;
        std::vector<int> w_seq;
        for (int seq = 0; seq < n_batch_seqs; ++seq) {
            if (step >= static_cast<int>(seq_tokens[static_cast<size_t>(seq)].size())) continue;
            int t = seq_tokens[static_cast<size_t>(seq)][static_cast<size_t>(step)];
            w_tok.push_back(tokens[static_cast<size_t>(t)]);
            w_pos.push_back(positions[static_cast<size_t>(t)]);
            w_slot.push_back(state_slots[static_cast<size_t>(t)]);
            w_seq.push_back(seq);
            const int* bt = &block_table_host[static_cast<size_t>(seq) * max_blocks_per_seq_];
            w_bt.insert(w_bt.end(), bt, bt + max_blocks_per_seq_);
        }
        int wm = static_cast<int>(w_tok.size());
        AGSERVE_RETURN_IF_ERROR(ws_.block_table->Upload(
            w_bt.data(), w_bt.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(RunWave(wm, w_tok, w_pos, w_slot, slots));

        // Collect sampled logits produced by this wave (usually only the last).
        std::vector<int> picks;
        for (int i = 0; i < s; ++i) {
            if (sample_at[static_cast<size_t>(i)].first == step) picks.push_back(i);
        }
        if (!picks.empty()) {
            std::vector<float> buf(static_cast<size_t>(wm) * cfg.vocab);
            AGSERVE_RETURN_IF_ERROR(ws_.logits->Download(buf.data(), buf.size() * sizeof(float)));
            for (int i : picks) {
                int target_seq = sample_at[static_cast<size_t>(i)].second;
                int local = 0;
                for (int sq : w_seq) {
                    if (sq == target_seq) break;
                    ++local;
                }
                std::memcpy(&(*logits_out)[static_cast<size_t>(i) * cfg.vocab],
                            &buf[static_cast<size_t>(local) * cfg.vocab],
                            static_cast<size_t>(cfg.vocab) * sizeof(float));
            }
        }
    }
    return Status::Ok();
}

}  // namespace agserve::runtime
