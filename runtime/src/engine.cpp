#include "agserve/runtime/engine.h"

#include <ace.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ace_context.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"
#include "dflash2.h"
#include "kv_cache.h"
#include "model.h"
#include "qwen4.h"
#include "sampler.h"
#include "tokenizer.h"
#include "vision.h"

namespace agserve::runtime {

using core::ComputeModule;
using core::OpCall;
using core::OpCode;
using core::Status;
using core::StatusCode;

namespace {

std::string PopValidUtf8(std::string* pending, bool flush) {
    std::string out;
    size_t i = 0;
    while (i < pending->size()) {
        unsigned char c = static_cast<unsigned char>((*pending)[i]);
        size_t need = 1;
        if (c < 0x80) {
            need = 1;
        } else if ((c >> 5) == 0x6) {
            need = 2;
        } else if ((c >> 4) == 0xE) {
            need = 3;
        } else if ((c >> 3) == 0x1E) {
            need = 4;
        } else {
            need = 1;
        }
        if (i + need > pending->size()) {
            if (!flush) break;
            need = 1;
        }
        out.append(pending->substr(i, need));
        i += need;
    }
    pending->erase(0, i);
    return out;
}

int32_t ArgmaxRow(const float* row, int vocab) {
    int32_t best = 0;
    float bv = row[0];
    for (int i = 1; i < vocab; ++i) {
        if (row[i] > bv) {
            bv = row[i];
            best = i;
        }
    }
    return best;
}

bool ParseDeviceToken(const std::string& token, core::DeviceKind* kind, int* index) {
    std::string s = token;
    // Trim whitespace.
    size_t b = s.find_first_not_of(" \t");
    size_t e = s.find_last_not_of(" \t");
    if (b == std::string::npos) return false;
    s = s.substr(b, e - b + 1);
    *index = -1;
    std::string name = s;
    size_t colon = s.find(':');
    if (colon != std::string::npos) {
        name = s.substr(0, colon);
        try {
            *index = std::stoi(s.substr(colon + 1));
        } catch (...) {
            return false;
        }
    }
    if (*index < 0) *index = 0;
    for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (name == "cpu") *kind = core::DeviceKind::kCpu;
    else if (name == "cuda" || name == "gpu") *kind = core::DeviceKind::kCuda;
    else if (name == "opencl") *kind = core::DeviceKind::kOpenCL;
    else if (name == "vulkan") *kind = core::DeviceKind::kVulkan;
    else if (name == "hip" || name == "rocm") *kind = core::DeviceKind::kHip;
    else return false;
    return true;
}


}  // namespace

struct Engine::Impl {
    struct Workspace {
        int device_index = 0;
        const AceDeviceRef* dev = nullptr;
        std::unique_ptr<DeviceBuffer> tokens;
        std::unique_ptr<DeviceBuffer> positions;
        std::unique_ptr<DeviceBuffer> seq_ids;
        std::unique_ptr<DeviceBuffer> block_table;
        std::unique_ptr<DeviceBuffer> x;
        std::unique_ptr<DeviceBuffer> normed;
        std::unique_ptr<DeviceBuffer> q;
        std::unique_ptr<DeviceBuffer> k;
        std::unique_ptr<DeviceBuffer> v;
        std::unique_ptr<DeviceBuffer> attn;
        std::unique_ptr<DeviceBuffer> proj;
        std::unique_ptr<DeviceBuffer> gate;
        std::unique_ptr<DeviceBuffer> up;
        std::unique_ptr<DeviceBuffer> ffn;
        std::unique_ptr<DeviceBuffer> shard;
        std::unique_ptr<DeviceBuffer> logits;
        std::unique_ptr<DeviceBuffer> scratch;
    };

    struct SequenceState {
        uint64_t id = 0;
        std::vector<int32_t> prompt;
        std::vector<int32_t> generated;
        int32_t prompt_filled = 0;
        int32_t kv_len = 0;
        bool prompt_done = false;
        bool has_pending_token = false;
        int32_t pending_token = -1;
        bool finished = false;
        std::atomic<bool> cancel_requested{false};
        int32_t finish_reason = 0;
        int32_t max_new_tokens = 0;
        GenerationConfig cfg;
        TokenCallback callback;
        std::vector<int> blocks;
        std::unique_ptr<Sampler> sampler;
        std::string pending_bytes;
        std::string output_text;
        int32_t prefill_tokens = 0;
        int32_t q4_slot = -1;
        double enqueue_time = 0.0;
        double first_token_time = 0.0;
        double end_time = 0.0;
        // Multimodal prompt state: concatenated picture rows [total image
        // tokens, hidden], per prompt token row index (-1 for text) and the
        // per-slot M-RoPE table [max_positions][3] (empty for text prompts).
        std::vector<float> image_emb;
        std::vector<int32_t> embed_rows;
        std::vector<int32_t> mrope_table;
    };

    EngineOptions opts;
    std::vector<const AceDeviceRef*> devices;
    PlacementMode placement = PlacementMode::kSingle;
    std::unique_ptr<Model> model;
    std::unique_ptr<PagedKVCache> kv_cache;
    // Qwen4 (qwen4exp) dedicated runtime path.
    std::unique_ptr<Qwen4Model> q4_model;
    std::unique_ptr<Qwen4KvCache> q4_kv;
    std::unique_ptr<Qwen4Executor> q4_exec;
    std::unique_ptr<Dflash2Drafter> dflash;
    std::unique_ptr<VisionEncoder> vision;
    std::vector<Qwen4SlotState> q4_slots;
    std::vector<int> q4_free_slots;
    std::vector<Workspace> ws;

    ComputeModule* gemm_mod = nullptr;
    ComputeModule* embedding_mod = nullptr;
    ComputeModule* rmsnorm_mod = nullptr;
    ComputeModule* rope_mod = nullptr;
    ComputeModule* attention_mod = nullptr;
    ComputeModule* kv_append_mod = nullptr;
    ComputeModule* ffn_mod = nullptr;
    ComputeModule* elementwise_mod = nullptr;

    int32_t max_tokens = 0;
    int32_t max_seqs = 0;
    int32_t max_blocks_per_seq = 0;
    int32_t max_positions = 0;
    int32_t vocab = 0;
    int32_t hidden = 0;
    int32_t inter = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t n_layers = 0;
    uint64_t next_request_id = 1;
    std::vector<std::unique_ptr<SequenceState>> active;
    std::unordered_map<uint64_t, std::string> completed_text;
    std::unordered_map<uint64_t, GenerationStats> completed_stats;
    // Thread-safe cancellation inbox drained at the start of each Step().
    std::mutex cancel_mu;
    std::vector<uint64_t> pending_cancels;
    std::atomic<int32_t> kv_blocks_used{0};

    Status Alloc(const AceDeviceRef* dev, size_t bytes, std::unique_ptr<DeviceBuffer>* out) {
        Status st;
        *out = DeviceBuffer::Allocate(*dev, bytes, &st);
        if (!*out) return st;
        return Status::Ok();
    }

    Status CallModule(ComputeModule* mod, OpCode op, int dev_idx, const void* args) {
        if (!mod) {
            return Status::Error(StatusCode::kFailedPrecondition,
                                 std::string("module not available for op ") + core::OpCodeName(op));
        }
        OpCall call;
        call.op = op;
        call.device = reinterpret_cast<core::DeviceHandle>(devices[static_cast<size_t>(dev_idx)]->handle);
        call.args = args;
        return mod->Execute(call);
    }

    Status Init(const EngineOptions& options);
    Status BuildWorkspaces();
    Status RunGemm(int dev, const DeviceBuffer& x, const TensorWeight& w, const BiasWeight* bias,
                   int m, int k, DeviceBuffer* y);
    Status ExecuteLayerOnDevice(int layer_idx, int dev_idx, int m);
    Status ExecuteTensorLayer(int layer_idx, int m);
    Status GatherLocalShards(const TensorWeight& weight, int m, int full_cols,
                             int target_kind);  // 0=attn, 1=proj, 2=ffn
    Status ForwardBatch(const std::vector<int32_t>& tokens,
                        const std::vector<int32_t>& positions,
                        const std::vector<int32_t>& seq_ids_host,
                        const std::vector<int32_t>& sample_rows,
                        const std::vector<int32_t>& state_slots,
                        const std::vector<int32_t>& block_table_host, int n_batch_seqs,
                        std::vector<float>* logits_out,
                        const std::vector<int32_t>* embed_rows = nullptr,
                        const std::vector<float>* embed_data = nullptr);

    uint64_t Submit(const GenerateRequest& req, const GenerationConfig& cfg, TokenCallback cb);
    Status Step();
    Status StepSpeculative(SequenceState& seq, int max_drafts);
    Status StepSpeculativeDflash(SequenceState& seq, int max_drafts);
    bool AppendGeneratedToken(SequenceState& seq, int32_t tok);
    Status RunUntilIdle();
    bool EnsureBlocks(SequenceState& seq, int end_pos);
    void FinishSequence(SequenceState& seq);
};

Status Engine::Impl::Init(const EngineOptions& options) {
    opts = options;
    if (const char* spec_env = std::getenv("AGSERVE_SPEC")) {
        opts.spec_tokens = std::atoi(spec_env);
    }
    if (opts.spec_tokens < 0) opts.spec_tokens = 0;
    if (opts.spec_tokens > 31) opts.spec_tokens = 31;
    if (const char* draft_env = std::getenv("AGSERVE_DRAFT")) opts.draft = draft_env;
    if (const char* pack_env = std::getenv("AGSERVE_DFLASH2_PACK")) opts.dflash2_pack = pack_env;
    if (const char* vision_env = std::getenv("AGSERVE_VISION_MMPROJ")) {
        if (opts.vision_mmproj.empty()) opts.vision_mmproj = vision_env;
    }
    if (const char* conf_env = std::getenv("AGSERVE_DRAFT_CONF")) {
        opts.dflash_conf = static_cast<float>(std::atof(conf_env));
    }
    if (opts.draft.empty()) opts.draft = "mtp";
    if (opts.draft != "mtp" && opts.draft != "dflash2") {
        return Status::Error(StatusCode::kInvalidArgument,
                             "invalid draft mode: " + opts.draft + " (expected mtp or dflash2)");
    }
    if (opts.draft == "dflash2" && opts.spec_tokens <= 0) opts.spec_tokens = 6;
    AceRuntime& rt = AceRuntime::Instance();
    if (rt.devices().empty()) {
        return Status::Error(StatusCode::kBackendError, "AgCompute reported no devices");
    }
    std::string spec = opts.devices.empty() ? "auto" : opts.devices;
    if (spec == "auto") {
        const AceDeviceRef* chosen = nullptr;
        for (const auto& d : rt.devices()) {
            if (d.kind != core::DeviceKind::kCpu) {
                chosen = &d;
                break;
            }
        }
        if (!chosen) chosen = &rt.devices().front();
        devices.push_back(chosen);
    } else {
        size_t start = 0;
        while (start <= spec.size()) {
            size_t comma = spec.find(',', start);
            std::string tok = spec.substr(start, comma == std::string::npos ? std::string::npos
                                                                           : comma - start);
            if (!tok.empty()) {
                core::DeviceKind kind;
                int index = 0;
                if (!ParseDeviceToken(tok, &kind, &index)) {
                    return Status::Error(StatusCode::kInvalidArgument,
                                         "invalid device spec token: " + tok);
                }
                const AceDeviceRef* ref = rt.Find(kind, index);
                if (!ref) {
                    return Status::Error(StatusCode::kNotFound,
                                         "requested device not found: " + tok);
                }
                devices.push_back(ref);
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    if (devices.empty()) {
        return Status::Error(StatusCode::kInvalidArgument, "no devices selected");
    }

    bool place_ok = true;
    placement = ParsePlacementMode(opts.placement, &place_ok);
    if (!place_ok) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "invalid placement mode: " + opts.placement);
    }
    if (placement == PlacementMode::kSingle && devices.size() > 1) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "single placement requires exactly one device");
    }
    if (placement == PlacementMode::kLayerPipeline && devices.size() > 1 &&
        static_cast<int>(devices.size()) > 0) {
        // Validated against layer count after model load.
    }

    // Qwen4 (qwen4exp) uses its own native GGUF weights, paged KV cache and
    // stateful recurrent kernels through the same self-registered modules.
    bool is_qwen4 = false;
    {
        auto coll = GgufCollection::Open(opts.model_path);
        if (coll.ok()) {
            const GgufFile* f = coll.value()->primary();
            const GgufValue* arch = f ? f->Get("general.architecture") : nullptr;
            is_qwen4 = arch && arch->AsStr() == "qwen4exp";
        }
    }
    if (is_qwen4) {
        auto meta = LoadQwen4Meta(opts.model_path, devices, opts.context_length, opts.verbose);
        if (!meta.ok()) return meta.status();
        model = std::move(meta.value());
        const ModelConfig& cfg = model->config;
        hidden = cfg.hidden_size;
        n_heads = cfg.n_heads;
        n_kv_heads = cfg.n_kv_heads;
        head_dim = cfg.head_dim;
        n_layers = cfg.n_layers;
        vocab = cfg.vocab_size;
        max_positions = model->max_positions;
        max_tokens = std::max<int32_t>(1, opts.max_batch_tokens);
        max_seqs = std::max<int32_t>(1, opts.max_sequences);
        int kv_block_size = opts.kv_block_size > 0 ? opts.kv_block_size : 16;
        int kv_blocks = opts.kv_blocks > 0 ? opts.kv_blocks : 256;
        // Qwen4 placement: "layer" with two devices means hot/cold experts
        // (main device holds dense weights + hot experts, second holds cold
        // ones); anything else is single-device. Per-device VRAM budgets keep
        // oversized weight sets host-resident inside a tight budget.
        Qwen4Placement place;
        place.mode = (placement == PlacementMode::kLayerPipeline && devices.size() > 1)
                         ? Qwen4Placement::Mode::kHotCold
                         : Qwen4Placement::Mode::kSingle;
        place.devices = devices;
        place.hot_experts = opts.hot_experts;
        place.expert_profile = opts.expert_profile;
        place.vram_budget_mib = opts.vram_budget_mib;
        place.layer_begin = opts.layer_begin;
        place.layer_count = opts.layer_count;
        if (place.mode == Qwen4Placement::Mode::kHotCold && place.devices.size() < 2) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "Qwen4 hot/cold placement requires two devices");
        }
        // Multi-device roles: PLE and cold-expert devices are selected by token
        // (e.g. "cpu", "hip:0") from the configured device list; empty = auto
        // (cold = devices[1], PLE = last device).
        auto find_role_index = [&](const std::string& tok, const char* role) -> int {
            if (tok.empty()) return -1;
            core::DeviceKind kind;
            int index = 0;
            if (!ParseDeviceToken(tok, &kind, &index)) {
                return -2;
            }
            for (size_t i = 0; i < devices.size(); ++i) {
                if (devices[i]->kind == kind && devices[i]->index == index) {
                    return static_cast<int>(i);
                }
            }
            (void)role;
            return -3;
        };
        std::string ple_tok = opts.ple_device;
        if (ple_tok.empty()) {
            if (const char* e = std::getenv("AGSERVE_PLE_DEVICE")) ple_tok = e;
        }
        std::string cold_tok = opts.cold_device;
        if (cold_tok.empty()) {
            if (const char* e = std::getenv("AGSERVE_COLD_DEVICE")) cold_tok = e;
        }
        int ple_idx = find_role_index(ple_tok, "ple");
        if (ple_idx == -2) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "invalid ple_device token: " + ple_tok);
        }
        if (ple_idx == -3) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "ple_device is not in the selected devices: " + ple_tok);
        }
        int cold_idx = find_role_index(cold_tok, "cold");
        if (cold_idx == -2) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "invalid cold_device token: " + cold_tok);
        }
        if (cold_idx == -3) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "cold_device is not in the selected devices: " + cold_tok);
        }
        place.ple_device = ple_idx;
        place.cold_device = cold_idx;
        Status st = LoadQwen4Runtime(opts.model_path, place, &q4_model, opts.verbose);
        if (!st.ok()) return st;
        int n_qsa = 0;
        for (const auto& lw : q4_model->layers) if (lw.is_qsa) ++n_qsa;
        q4_kv = std::make_unique<Qwen4KvCache>();
        st = q4_kv->Init(*devices[0], n_qsa, q4_model->cfg.qsa_kv_heads,
                         q4_model->cfg.qsa_head_dim, kv_block_size, kv_blocks);
        if (!st.ok()) return st;
        max_blocks_per_seq = q4_kv->max_blocks_per_seq(max_positions);
        if (max_blocks_per_seq <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "invalid Qwen4 KV geometry");
        }
        auto exec_res = Qwen4Executor::Create(*q4_model, place, max_tokens, max_seqs,
                                              max_blocks_per_seq, kv_block_size, *q4_kv);
        if (!exec_res.ok()) return exec_res.status();
        q4_exec = std::move(exec_res.value());
        if (!opts.vision_mmproj.empty()) {
            auto vr = VisionEncoder::Create(opts.vision_mmproj, *devices[0]);
            if (!vr.ok()) return vr.status();
            vision = std::move(vr.value());
            if (vision->config().out_dim != q4_model->cfg.hidden) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "vision projector output width does not match model hidden");
            }
            if (opts.verbose) {
                std::fprintf(stderr,
                             "[vision] loaded mmproj %s (depth=%d hidden=%d out=%d)\n",
                             opts.vision_mmproj.c_str(), vision->config().depth,
                             vision->config().hidden, vision->config().out_dim);
            }
        }
        if (opts.draft == "dflash2") {
            if (opts.dflash2_pack.empty()) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "dflash2 drafting requires --dflash2-pack PATH");
            }
            auto dr = Dflash2Drafter::Create(opts.dflash2_pack, *devices[0], *q4_exec,
                                             max_seqs, opts.dflash_conf);
            if (!dr.ok()) return dr.status();
            dflash = std::move(dr.value());
            Status tst = q4_exec->EnableTapCapture(dflash->tap_layers());
            if (!tst.ok()) return tst;
        }
        q4_slots.resize(static_cast<size_t>(max_seqs));
        q4_free_slots.resize(static_cast<size_t>(max_seqs));
        for (int i = 0; i < max_seqs; ++i) q4_free_slots[static_cast<size_t>(i)] = i;
        return Status::Ok();
    }

    if (opts.draft == "dflash2") {
        return Status::Error(StatusCode::kUnsupported,
                             "dflash2 drafting requires a Qwen4 model");
    }
    auto model_result = Model::Load(opts.model_path, devices, placement, opts.context_length,
                                    opts.verbose);
    if (!model_result.ok()) return model_result.status();
    model = std::move(model_result.value());
    if (opts.rope_mode >= 0) model->config.rope_mode = opts.rope_mode;
    if (placement == PlacementMode::kLayerPipeline &&
        static_cast<int>(devices.size()) > model->config.n_layers) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "layer pipeline needs at least one layer per device");
    }
    if (placement == PlacementMode::kTensorShard &&
        (model->config.n_heads % static_cast<int>(devices.size()) != 0 ||
         model->config.n_kv_heads % static_cast<int>(devices.size()) != 0)) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "tensor placement requires devices to divide heads and kv heads");
    }

    const ModelConfig& cfg = model->config;
    hidden = cfg.hidden_size;
    inter = cfg.intermediate_size;
    n_heads = cfg.n_heads;
    n_kv_heads = cfg.n_kv_heads;
    head_dim = cfg.head_dim;
    n_layers = cfg.n_layers;
    vocab = cfg.vocab_size;
    max_positions = model->max_positions;
    max_tokens = std::max<int32_t>(1, opts.max_batch_tokens);
    max_seqs = std::max<int32_t>(1, opts.max_sequences);

    int kv_blocks = opts.kv_blocks > 0 ? opts.kv_blocks : 256;
    kv_cache = std::make_unique<PagedKVCache>();
    Status st = kv_cache->Init(*model, placement, devices, opts.kv_block_size, kv_blocks);
    if (!st.ok()) return st;
    max_blocks_per_seq = kv_cache->max_blocks_per_seq(max_positions);
    if (max_blocks_per_seq <= 0) {
        return Status::Error(StatusCode::kInvalidArgument, "invalid KV cache block geometry");
    }

    auto* reg = &core::ModuleRegistry::Instance();
    gemm_mod = reg->ModuleForOp(OpCode::kGemm);
    embedding_mod = reg->ModuleForOp(OpCode::kEmbedding);
    rmsnorm_mod = reg->ModuleForOp(OpCode::kRMSNorm);
    rope_mod = reg->ModuleForOp(OpCode::kRoPE);
    attention_mod = reg->ModuleForOp(OpCode::kPagedAttention);
    kv_append_mod = reg->ModuleForOp(OpCode::kPagedKVAppend);
    ffn_mod = reg->ModuleForOp(OpCode::kSwiGLU);
    elementwise_mod = reg->ModuleForOp(OpCode::kAdd);
    const std::pair<const char*, ComputeModule*> required[] = {
        {"gemm", gemm_mod}, {"embedding", embedding_mod}, {"rmsnorm", rmsnorm_mod},
        {"rope", rope_mod}, {"attention", attention_mod}, {"kv_append", kv_append_mod},
        {"feed_forward", ffn_mod}, {"elementwise", elementwise_mod},
    };
    for (const auto& [name, mod] : required) {
        if (!mod) {
            return Status::Error(StatusCode::kFailedPrecondition,
                                 std::string("required compute module missing: ") + name);
        }
    }
    return BuildWorkspaces();
}

Status Engine::Impl::BuildWorkspaces() {
    ws.resize(devices.size());
    for (size_t d = 0; d < devices.size(); ++d) {
        Workspace& w = ws[d];
        w.device_index = static_cast<int>(d);
        w.dev = devices[d];
        size_t tokens_bytes = static_cast<size_t>(max_tokens) * sizeof(int32_t);
        size_t table_bytes = static_cast<size_t>(max_seqs) * max_blocks_per_seq * sizeof(int32_t);
        size_t hidden_bytes = static_cast<size_t>(max_tokens) * hidden * sizeof(float);
        size_t q_bytes = static_cast<size_t>(max_tokens) * n_heads * head_dim * sizeof(float);
        size_t kv_bytes = static_cast<size_t>(max_tokens) * n_kv_heads * head_dim * sizeof(float);
        size_t inter_bytes = static_cast<size_t>(max_tokens) * inter * sizeof(float);
        int64_t max_rows = std::max<int64_t>({hidden, inter, static_cast<int64_t>(n_heads) * head_dim,
                                              static_cast<int64_t>(n_kv_heads) * head_dim});
        size_t shard_bytes = static_cast<size_t>(max_tokens) * max_rows * sizeof(float);
        size_t logits_bytes = static_cast<size_t>(max_seqs) * vocab * sizeof(float);
        size_t scratch_bytes = 16384u * sizeof(float);
        Status st;
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, tokens_bytes, &w.tokens));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, tokens_bytes, &w.positions));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, tokens_bytes, &w.seq_ids));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, table_bytes, &w.block_table));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, hidden_bytes, &w.x));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, hidden_bytes, &w.normed));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, q_bytes, &w.q));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, kv_bytes, &w.k));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, kv_bytes, &w.v));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, q_bytes, &w.attn));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, hidden_bytes, &w.proj));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, inter_bytes, &w.gate));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, inter_bytes, &w.up));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, inter_bytes, &w.ffn));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, shard_bytes, &w.shard));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, logits_bytes, &w.logits));
        AGSERVE_RETURN_IF_ERROR(Alloc(w.dev, scratch_bytes, &w.scratch));
        (void)st;
    }
    return Status::Ok();
}

Status Engine::Impl::RunGemm(int dev, const DeviceBuffer& x, const TensorWeight& w,
                             const BiasWeight* bias, int m, int k, DeviceBuffer* y) {
    const ShardBuffer* wsh = model->ShardOn(w, dev);
    if (!wsh) {
        return Status::Error(StatusCode::kInternal,
                             "missing weight shard for " + w.name + " on device " +
                                 std::to_string(dev));
    }
    core::BufferHandle bias_handle = nullptr;
    if (bias && bias->present) {
        const ShardBuffer* bsh = model->BiasOn(*bias, dev);
        if (!bsh) {
            return Status::Error(StatusCode::kInternal, "missing bias shard on device");
        }
        bias_handle = bsh->data->handle();
    } else {
        bias_handle = model->zero_bias[static_cast<size_t>(dev)]->handle();
    }
    core::GemmArgs args;
    args.x = x.handle();
    args.weight = wsh->data->handle();
    args.bias = bias_handle;
    args.y = y->handle();
    args.scratch = ws[static_cast<size_t>(dev)].scratch->handle();
    args.m = m;
    args.n = wsh->rows;
    args.k = k;
    args.scratch_elems = 16384;
    args.format = w.format;
    return CallModule(gemm_mod, OpCode::kGemm, dev, &args);
}

Status Engine::Impl::GatherLocalShards(const TensorWeight& weight, int m, int full_cols,
                                       int target_kind) {
    int ndev = static_cast<int>(devices.size());
    std::vector<float> full(static_cast<size_t>(m) * full_cols, 0.0f);
    for (int d = 0; d < ndev; ++d) {
        const ShardBuffer* sb = model->ShardOn(weight, d);
        if (!sb) {
            return Status::Error(StatusCode::kInternal, "missing shard during gather");
        }
        std::vector<float> local(static_cast<size_t>(m) * sb->rows);
        AGSERVE_RETURN_IF_ERROR(
            ws[static_cast<size_t>(d)].shard->Download(local.data(), local.size() * sizeof(float)));
        for (int row = 0; row < m; ++row) {
            std::memcpy(&full[static_cast<size_t>(row) * full_cols + sb->row_begin],
                        &local[static_cast<size_t>(row) * sb->rows],
                        static_cast<size_t>(sb->rows) * sizeof(float));
        }
    }
    for (int d = 0; d < ndev; ++d) {
        DeviceBuffer* target = nullptr;
        if (target_kind == 0) target = ws[static_cast<size_t>(d)].attn.get();
        else if (target_kind == 1) target = ws[static_cast<size_t>(d)].proj.get();
        else target = ws[static_cast<size_t>(d)].ffn.get();
        AGSERVE_RETURN_IF_ERROR(
            target->Upload(full.data(), full.size() * sizeof(float)));
    }
    return Status::Ok();
}

Status Engine::Impl::ExecuteLayerOnDevice(int layer_idx, int dev_idx, int m) {
    const LayerWeights& lw = model->layers[static_cast<size_t>(layer_idx)];
    Workspace& w = ws[static_cast<size_t>(dev_idx)];
    const bool tensor = placement == PlacementMode::kTensorShard;
    const bool has_local = tensor || true;

    // 1. Attention norm.
    {
        const ShardBuffer* nw = model->ShardOn(lw.attn_norm, dev_idx);
        if (!nw) return Status::Error(StatusCode::kInternal, "missing attn_norm shard");
        core::RMSNormArgs args;
        args.x = w.x->handle();
        args.weight = nw->data->handle();
        args.y = w.normed->handle();
        args.rows = m;
        args.dim = hidden;
        args.eps = model->config.rms_eps;
        AGSERVE_RETURN_IF_ERROR(CallModule(rmsnorm_mod, OpCode::kRMSNorm, dev_idx, &args));
    }

    // 2. Q/K/V projections.
    AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.normed, lw.wq, &lw.bq, m, hidden, w.q.get()));
    AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.normed, lw.wk, &lw.bk, m, hidden, w.k.get()));
    AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.normed, lw.wv, &lw.bv, m, hidden, w.v.get()));

    const ShardBuffer* qsh = model->ShardOn(lw.wq, dev_idx);
    const ShardBuffer* ksh = model->ShardOn(lw.wk, dev_idx);
    if (!qsh || !ksh) return Status::Error(StatusCode::kInternal, "missing q/k shard");
    const int local_q_heads = static_cast<int>(qsh->rows / head_dim);
    const int local_kv_heads = static_cast<int>(ksh->rows / head_dim);

    // 3. RoPE on Q and K.
    {
        core::RoPEArgs args;
        args.q = w.q->handle();
        args.k = w.k->handle();
        args.cos_table = model->rope_cos[static_cast<size_t>(dev_idx)]->handle();
        args.sin_table = model->rope_sin[static_cast<size_t>(dev_idx)]->handle();
        args.positions = w.positions->handle();
        args.n_tokens = m;
        args.n_heads = local_q_heads;
        args.n_kv_heads = local_kv_heads;
        args.head_dim = head_dim;
        args.mode = model->config.rope_mode;
        AGSERVE_RETURN_IF_ERROR(CallModule(rope_mod, OpCode::kRoPE, dev_idx, &args));
    }

    // 4. KV cache append.
    const KVShard* kv = kv_cache->ShardFor(layer_idx, dev_idx);
    if (!kv) return Status::Error(StatusCode::kInternal, "missing KV cache shard");
    {
        core::PagedKVAppendArgs args;
        args.k_new = w.k->handle();
        args.v_new = w.v->handle();
        args.k_cache = kv->k->handle();
        args.v_cache = kv->v->handle();
        args.seq_ids = w.seq_ids->handle();
        args.positions = w.positions->handle();
        args.block_table = w.block_table->handle();
        args.n_tokens = m;
        args.n_kv_heads = local_kv_heads;
        args.head_dim = head_dim;
        args.block_size = kv_cache->block_size();
        args.max_blocks = max_blocks_per_seq;
        AGSERVE_RETURN_IF_ERROR(CallModule(kv_append_mod, OpCode::kPagedKVAppend, dev_idx, &args));
    }

    // 5. Paged attention.
    {
        core::PagedAttentionArgs args;
        args.q = w.q->handle();
        args.k_cache = kv->k->handle();
        args.v_cache = kv->v->handle();
        args.out = tensor ? w.shard->handle() : w.attn->handle();
        args.seq_ids = w.seq_ids->handle();
        args.positions = w.positions->handle();
        args.block_table = w.block_table->handle();
        args.n_tokens = m;
        args.n_heads = local_q_heads;
        args.n_kv_heads = local_kv_heads;
        args.head_dim = head_dim;
        args.block_size = kv_cache->block_size();
        args.max_blocks = max_blocks_per_seq;
        args.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        AGSERVE_RETURN_IF_ERROR(CallModule(attention_mod, OpCode::kPagedAttention, dev_idx, &args));
    }
    if (tensor) {
        AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.wq, m,
                                                  n_heads * head_dim, 0));
    }

    // 6. Output projection + residual.
    if (tensor) {
        AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.attn, lw.wo, &lw.bo, m,
                                        n_heads * head_dim, w.shard.get()));
    } else {
        AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.attn, lw.wo, &lw.bo, m,
                                        n_heads * head_dim, w.proj.get()));
    }
    if (tensor) {
        AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.wo, m, hidden, 1));
    }
    {
        core::AddArgs args;
        args.a = w.x->handle();
        args.b = w.proj->handle();
        args.out = w.x->handle();
        args.n = static_cast<int64_t>(m) * hidden;
        AGSERVE_RETURN_IF_ERROR(CallModule(elementwise_mod, OpCode::kAdd, dev_idx, &args));
    }

    // 7. FFN norm + SwiGLU FFN.
    {
        const ShardBuffer* nw = model->ShardOn(lw.ffn_norm, dev_idx);
        if (!nw) return Status::Error(StatusCode::kInternal, "missing ffn_norm shard");
        core::RMSNormArgs args;
        args.x = w.x->handle();
        args.weight = nw->data->handle();
        args.y = w.normed->handle();
        args.rows = m;
        args.dim = hidden;
        args.eps = model->config.rms_eps;
        AGSERVE_RETURN_IF_ERROR(CallModule(rmsnorm_mod, OpCode::kRMSNorm, dev_idx, &args));
    }
    AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.normed, lw.gate, &lw.b_gate, m, hidden, w.gate.get()));
    AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.normed, lw.up, &lw.b_up, m, hidden, w.up.get()));
    const ShardBuffer* gsh = model->ShardOn(lw.gate, dev_idx);
    if (!gsh) return Status::Error(StatusCode::kInternal, "missing gate shard");
    const int64_t local_inter = gsh->rows;
    if (tensor) {
        core::SwiGLUArgs args;
        args.gate = w.gate->handle();
        args.up = w.up->handle();
        args.out = w.shard->handle();
        args.n = static_cast<int64_t>(m) * local_inter;
        AGSERVE_RETURN_IF_ERROR(CallModule(ffn_mod, OpCode::kSwiGLU, dev_idx, &args));
        AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.gate, m, inter, 2));
    } else {
        core::SwiGLUArgs args;
        args.gate = w.gate->handle();
        args.up = w.up->handle();
        args.out = w.ffn->handle();
        args.n = static_cast<int64_t>(m) * inter;
        AGSERVE_RETURN_IF_ERROR(CallModule(ffn_mod, OpCode::kSwiGLU, dev_idx, &args));
    }
    (void)has_local;
    if (tensor) {
        AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.ffn, lw.down, &lw.b_down, m, inter,
                                        w.shard.get()));
        AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.down, m, hidden, 1));
    } else {
        AGSERVE_RETURN_IF_ERROR(RunGemm(dev_idx, *w.ffn, lw.down, &lw.b_down, m, inter,
                                        w.proj.get()));
    }
    {
        core::AddArgs args;
        args.a = w.x->handle();
        args.b = w.proj->handle();
        args.out = w.x->handle();
        args.n = static_cast<int64_t>(m) * hidden;
        AGSERVE_RETURN_IF_ERROR(CallModule(elementwise_mod, OpCode::kAdd, dev_idx, &args));
    }
    return Status::Ok();
}

Status Engine::Impl::ExecuteTensorLayer(int layer_idx, int m) {
    const LayerWeights& lw = model->layers[static_cast<size_t>(layer_idx)];
    const int ndev = static_cast<int>(devices.size());

    // Phase 1: attention-side work on each device shard.
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        const ShardBuffer* nw = model->ShardOn(lw.attn_norm, d);
        if (!nw) return Status::Error(StatusCode::kInternal, "missing attn_norm shard");
        {
            core::RMSNormArgs args;
            args.x = w.x->handle();
            args.weight = nw->data->handle();
            args.y = w.normed->handle();
            args.rows = m;
            args.dim = hidden;
            args.eps = model->config.rms_eps;
            AGSERVE_RETURN_IF_ERROR(CallModule(rmsnorm_mod, OpCode::kRMSNorm, d, &args));
        }
        AGSERVE_RETURN_IF_ERROR(RunGemm(d, *w.normed, lw.wq, &lw.bq, m, hidden, w.q.get()));
        AGSERVE_RETURN_IF_ERROR(RunGemm(d, *w.normed, lw.wk, &lw.bk, m, hidden, w.k.get()));
        AGSERVE_RETURN_IF_ERROR(RunGemm(d, *w.normed, lw.wv, &lw.bv, m, hidden, w.v.get()));
        const ShardBuffer* qsh = model->ShardOn(lw.wq, d);
        const ShardBuffer* ksh = model->ShardOn(lw.wk, d);
        if (!qsh || !ksh) return Status::Error(StatusCode::kInternal, "missing q/k shard");
        const int local_q_heads = static_cast<int>(qsh->rows / head_dim);
        const int local_kv_heads = static_cast<int>(ksh->rows / head_dim);
        {
            core::RoPEArgs args;
            args.q = w.q->handle();
            args.k = w.k->handle();
            args.cos_table = model->rope_cos[static_cast<size_t>(d)]->handle();
            args.sin_table = model->rope_sin[static_cast<size_t>(d)]->handle();
            args.positions = w.positions->handle();
            args.n_tokens = m;
            args.n_heads = local_q_heads;
            args.n_kv_heads = local_kv_heads;
            args.head_dim = head_dim;
            args.mode = model->config.rope_mode;
            AGSERVE_RETURN_IF_ERROR(CallModule(rope_mod, OpCode::kRoPE, d, &args));
        }
        const KVShard* kv = kv_cache->ShardFor(layer_idx, d);
        if (!kv) return Status::Error(StatusCode::kInternal, "missing KV cache shard");
        {
            core::PagedKVAppendArgs args;
            args.k_new = w.k->handle();
            args.v_new = w.v->handle();
            args.k_cache = kv->k->handle();
            args.v_cache = kv->v->handle();
            args.seq_ids = w.seq_ids->handle();
            args.positions = w.positions->handle();
            args.block_table = w.block_table->handle();
            args.n_tokens = m;
            args.n_kv_heads = local_kv_heads;
            args.head_dim = head_dim;
            args.block_size = kv_cache->block_size();
            args.max_blocks = max_blocks_per_seq;
            AGSERVE_RETURN_IF_ERROR(CallModule(kv_append_mod, OpCode::kPagedKVAppend, d, &args));
        }
        {
            core::PagedAttentionArgs args;
            args.q = w.q->handle();
            args.k_cache = kv->k->handle();
            args.v_cache = kv->v->handle();
            args.out = w.shard->handle();
            args.seq_ids = w.seq_ids->handle();
            args.positions = w.positions->handle();
            args.block_table = w.block_table->handle();
            args.n_tokens = m;
            args.n_heads = local_q_heads;
            args.n_kv_heads = local_kv_heads;
            args.head_dim = head_dim;
            args.block_size = kv_cache->block_size();
            args.max_blocks = max_blocks_per_seq;
            args.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            AGSERVE_RETURN_IF_ERROR(CallModule(attention_mod, OpCode::kPagedAttention, d, &args));
        }
    }
    AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.wq, m, n_heads * head_dim, 0));

    // Phase 2: output projection on each device shard, then gather.
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        AGSERVE_RETURN_IF_ERROR(RunGemm(d, *w.attn, lw.wo, &lw.bo, m,
                                        n_heads * head_dim, w.shard.get()));
    }
    AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.wo, m, hidden, 1));

    // Phase 3: residual + FFN norm + gate/up + SwiGLU on each device shard.
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        {
            core::AddArgs args;
            args.a = w.x->handle();
            args.b = w.proj->handle();
            args.out = w.x->handle();
            args.n = static_cast<int64_t>(m) * hidden;
            AGSERVE_RETURN_IF_ERROR(CallModule(elementwise_mod, OpCode::kAdd, d, &args));
        }
        const ShardBuffer* nw = model->ShardOn(lw.ffn_norm, d);
        if (!nw) return Status::Error(StatusCode::kInternal, "missing ffn_norm shard");
        {
            core::RMSNormArgs args;
            args.x = w.x->handle();
            args.weight = nw->data->handle();
            args.y = w.normed->handle();
            args.rows = m;
            args.dim = hidden;
            args.eps = model->config.rms_eps;
            AGSERVE_RETURN_IF_ERROR(CallModule(rmsnorm_mod, OpCode::kRMSNorm, d, &args));
        }
        AGSERVE_RETURN_IF_ERROR(RunGemm(d, *w.normed, lw.gate, &lw.b_gate, m, hidden, w.gate.get()));
        AGSERVE_RETURN_IF_ERROR(RunGemm(d, *w.normed, lw.up, &lw.b_up, m, hidden, w.up.get()));
        const ShardBuffer* gsh = model->ShardOn(lw.gate, d);
        if (!gsh) return Status::Error(StatusCode::kInternal, "missing gate shard");
        const int64_t local_inter = gsh->rows;
        core::SwiGLUArgs args;
        args.gate = w.gate->handle();
        args.up = w.up->handle();
        args.out = w.shard->handle();
        args.n = static_cast<int64_t>(m) * local_inter;
        AGSERVE_RETURN_IF_ERROR(CallModule(ffn_mod, OpCode::kSwiGLU, d, &args));
    }
    AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.gate, m, inter, 2));

    // Phase 4: down projection on each device shard, then gather.
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        AGSERVE_RETURN_IF_ERROR(RunGemm(d, *w.ffn, lw.down, &lw.b_down, m, inter,
                                        w.shard.get()));
    }
    AGSERVE_RETURN_IF_ERROR(GatherLocalShards(lw.down, m, hidden, 1));

    // Phase 5: residual add.
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        core::AddArgs args;
        args.a = w.x->handle();
        args.b = w.proj->handle();
        args.out = w.x->handle();
        args.n = static_cast<int64_t>(m) * hidden;
        AGSERVE_RETURN_IF_ERROR(CallModule(elementwise_mod, OpCode::kAdd, d, &args));
    }
    return Status::Ok();
}

Status Engine::Impl::ForwardBatch(const std::vector<int32_t>& tokens,
                                  const std::vector<int32_t>& positions,
                                  const std::vector<int32_t>& seq_ids_host,
                                  const std::vector<int32_t>& sample_rows,
                                  const std::vector<int32_t>& state_slots,
                                  const std::vector<int32_t>& block_table_host, int n_batch_seqs,
                                  std::vector<float>* logits_out,
                                  const std::vector<int32_t>* embed_rows,
                                  const std::vector<float>* embed_data) {
    if (q4_exec) {
        return q4_exec->ForwardBatch(tokens, positions, seq_ids_host, sample_rows,
                                     state_slots, block_table_host, n_batch_seqs,
                                     q4_slots, logits_out, embed_rows, embed_data);
    }
    (void)embed_rows;
    (void)embed_data;
    (void)state_slots;
    (void)n_batch_seqs;
    const int m = static_cast<int>(tokens.size());
    const int ndev = static_cast<int>(devices.size());
    const bool tensor = placement == PlacementMode::kTensorShard;

    // Upload token metadata to every device workspace.
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        AGSERVE_RETURN_IF_ERROR(w.tokens->Upload(tokens.data(), tokens.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(
            w.positions->Upload(positions.data(), positions.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(
            w.seq_ids->Upload(seq_ids_host.data(), seq_ids_host.size() * sizeof(int32_t)));
        AGSERVE_RETURN_IF_ERROR(
            w.block_table->Upload(block_table_host.data(), block_table_host.size() * sizeof(int32_t)));
    }

    // 1. Embedding.
    if (tensor) {
        for (int d = 0; d < ndev; ++d) {
            const ShardBuffer* emb = model->ShardOn(model->token_embd, d);
            if (!emb) return Status::Error(StatusCode::kInternal, "missing embedding shard");
            core::EmbeddingArgs args;
            args.token_ids = ws[static_cast<size_t>(d)].tokens->handle();
            args.weight = emb->data->handle();
            args.out = ws[static_cast<size_t>(d)].x->handle();
            args.n_tokens = m;
            args.vocab = vocab;
            args.dim = hidden;
            args.format = model->token_embd.format;
            AGSERVE_RETURN_IF_ERROR(
                CallModule(embedding_mod, OpCode::kEmbedding, d, &args));
        }
    } else {
        const ShardBuffer* emb = model->ShardOn(model->token_embd, 0);
        if (!emb) return Status::Error(StatusCode::kInternal, "missing embedding shard");
        core::EmbeddingArgs args;
        args.token_ids = ws[0].tokens->handle();
        args.weight = emb->data->handle();
        args.out = ws[0].x->handle();
        args.n_tokens = m;
        args.vocab = vocab;
        args.dim = hidden;
        args.format = model->token_embd.format;
        AGSERVE_RETURN_IF_ERROR(CallModule(embedding_mod, OpCode::kEmbedding, 0, &args));
    }

    // 2. Layers.
    int cur_dev = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (tensor) {
            AGSERVE_RETURN_IF_ERROR(ExecuteTensorLayer(l, m));
        } else {
            int d = placement == PlacementMode::kLayerPipeline ? model->layers[static_cast<size_t>(l)].device
                                                               : 0;
            if (d != cur_dev) {
                AGSERVE_RETURN_IF_ERROR(
                    ws[static_cast<size_t>(d)].x->CopyFrom(*ws[static_cast<size_t>(cur_dev)].x,
                                                           static_cast<size_t>(m) * hidden * sizeof(float)));
                cur_dev = d;
            }
            AGSERVE_RETURN_IF_ERROR(ExecuteLayerOnDevice(l, d, m));
        }
    }

    // 3. Final norm + LM head for selected sample rows.
    if (sample_rows.empty()) {
        logits_out->clear();
        return Status::Ok();
    }
    const int s = static_cast<int>(sample_rows.size());
    if (!tensor) {
        int d = cur_dev;
        Workspace& w = ws[static_cast<size_t>(d)];
        const ShardBuffer* nw = model->ShardOn(model->output_norm, d);
        if (!nw) return Status::Error(StatusCode::kInternal, "missing output_norm shard");
        core::RMSNormArgs norm_args;
        norm_args.x = w.x->handle();
        norm_args.weight = nw->data->handle();
        norm_args.y = w.normed->handle();
        norm_args.rows = m;
        norm_args.dim = hidden;
        norm_args.eps = model->config.rms_eps;
        AGSERVE_RETURN_IF_ERROR(CallModule(rmsnorm_mod, OpCode::kRMSNorm, d, &norm_args));

        std::vector<float> all_normed(static_cast<size_t>(m) * hidden);
        AGSERVE_RETURN_IF_ERROR(
            w.normed->Download(all_normed.data(), all_normed.size() * sizeof(float)));
        std::vector<float> last_hidden(static_cast<size_t>(s) * hidden);
        for (int i = 0; i < s; ++i) {
            int r = sample_rows[static_cast<size_t>(i)];
            if (r < 0 || r >= m) {
                return Status::Error(StatusCode::kInternal, "sample row out of range");
            }
            std::memcpy(&last_hidden[static_cast<size_t>(i) * hidden],
                        &all_normed[static_cast<size_t>(r) * hidden],
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        AGSERVE_RETURN_IF_ERROR(w.x->Upload(last_hidden.data(), last_hidden.size() * sizeof(float)));
        const ShardBuffer* outw = model->ShardOn(model->output, d);
        if (!outw) return Status::Error(StatusCode::kInternal, "missing output shard");
        AGSERVE_RETURN_IF_ERROR(
            RunGemm(d, *w.x, model->output, nullptr, s, hidden, w.logits.get()));
        logits_out->resize(static_cast<size_t>(s) * vocab);
        AGSERVE_RETURN_IF_ERROR(
            w.logits->Download(logits_out->data(), logits_out->size() * sizeof(float)));
        return Status::Ok();
    }

    // Tensor-sharded output path: norm replicated, lm_head sharded by vocab rows.
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        const ShardBuffer* nw = model->ShardOn(model->output_norm, d);
        if (!nw) return Status::Error(StatusCode::kInternal, "missing output_norm shard");
        core::RMSNormArgs norm_args;
        norm_args.x = w.x->handle();
        norm_args.weight = nw->data->handle();
        norm_args.y = w.normed->handle();
        norm_args.rows = m;
        norm_args.dim = hidden;
        norm_args.eps = model->config.rms_eps;
        AGSERVE_RETURN_IF_ERROR(CallModule(rmsnorm_mod, OpCode::kRMSNorm, d, &norm_args));
    }
    std::vector<float> all_normed(static_cast<size_t>(m) * hidden);
    AGSERVE_RETURN_IF_ERROR(
        ws[0].normed->Download(all_normed.data(), all_normed.size() * sizeof(float)));
    std::vector<float> last_hidden(static_cast<size_t>(s) * hidden);
    for (int i = 0; i < s; ++i) {
        int r = sample_rows[static_cast<size_t>(i)];
        if (r < 0 || r >= m) {
            return Status::Error(StatusCode::kInternal, "sample row out of range");
        }
        std::memcpy(&last_hidden[static_cast<size_t>(i) * hidden],
                    &all_normed[static_cast<size_t>(r) * hidden],
                    static_cast<size_t>(hidden) * sizeof(float));
    }
    for (int d = 0; d < ndev; ++d) {
        Workspace& w = ws[static_cast<size_t>(d)];
        AGSERVE_RETURN_IF_ERROR(
            w.x->Upload(last_hidden.data(), last_hidden.size() * sizeof(float)));
        AGSERVE_RETURN_IF_ERROR(
            RunGemm(d, *w.x, model->output, nullptr, s, hidden, w.logits.get()));
    }
    logits_out->assign(static_cast<size_t>(s) * vocab, 0.0f);
    for (int d = 0; d < ndev; ++d) {
        const ShardBuffer* outw = model->ShardOn(model->output, d);
        if (!outw) return Status::Error(StatusCode::kInternal, "missing output shard");
        std::vector<float> local(static_cast<size_t>(s) * outw->rows);
        AGSERVE_RETURN_IF_ERROR(
            ws[static_cast<size_t>(d)].logits->Download(local.data(), local.size() * sizeof(float)));
        for (int i = 0; i < s; ++i) {
            std::memcpy(&(*logits_out)[static_cast<size_t>(i) * vocab + outw->row_begin],
                        &local[static_cast<size_t>(i) * outw->rows],
                        static_cast<size_t>(outw->rows) * sizeof(float));
        }
    }
    return Status::Ok();
}

bool Engine::Impl::EnsureBlocks(SequenceState& seq, int end_pos) {
    int block_size = q4_kv ? q4_kv->block_size() : kv_cache->block_size();
    int needed = (end_pos + block_size - 1) / block_size;
    while (static_cast<int>(seq.blocks.size()) < needed) {
        int id = q4_kv ? q4_kv->AllocBlock() : kv_cache->AllocBlock();
        if (id < 0) return false;
        seq.blocks.push_back(id);
        kv_blocks_used.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

uint64_t Engine::Impl::Submit(const GenerateRequest& req, const GenerationConfig& cfg,
                              TokenCallback cb) {
    auto state = std::make_unique<SequenceState>();
    state->id = next_request_id++;
    state->cfg = cfg;
    state->callback = std::move(cb);
    state->max_new_tokens = std::max<int32_t>(1, cfg.max_new_tokens);
    state->sampler = std::make_unique<Sampler>(static_cast<uint64_t>(cfg.seed) ^ (state->id * 0x9E3779B97F4A7C15ull));
    std::vector<int32_t> prompt_ids;
    if (!req.prompt_tokens.empty()) {
        // Pre-tokenized prompt supplied by the caller (bench / protocol level).
        prompt_ids = req.prompt_tokens;
    } else {
        auto ids_result = model->tokenizer.Encode(req.prompt);
        if (!ids_result.ok()) {
            // Keep the request in the active list so the next Step() emits the
            // terminal callback (with error finish_reason) instead of dropping it.
            state->finish_reason = -1;
            state->finished = true;
            state->enqueue_time =
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            active.push_back(std::move(state));
            return active.back()->id;
        }
        prompt_ids = std::move(ids_result.value());
    }
    if (!req.images.empty()) {
        auto reject = [&](const std::string& why) -> uint64_t {
            std::fprintf(stderr, "[vision] request rejected: %s\n", why.c_str());
            state->finish_reason = -1;
            state->finished = true;
            state->enqueue_time = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count();
            active.push_back(std::move(state));
            return active.back()->id;
        };
        if (!vision) {
            return reject("model was loaded without --vision-mmproj");
        }
        if (req.images.size() > 32) return reject("too many pictures in one request");
        const int D = hidden;
        std::vector<int32_t> img_tokens;
        std::vector<std::pair<int32_t, int32_t>> grids;
        std::vector<float> emb;
        for (const auto& bytes : req.images) {
            VisionImage vi;
            Status est = vision->EncodeImage(bytes.data(), bytes.size(), &vi);
            if (!est.ok()) return reject(std::string("picture encode failed: ") + est.message());
            if (static_cast<int64_t>(vi.rows.size()) !=
                static_cast<int64_t>(vi.tokens()) * D) {
                return reject("vision encoder returned an unexpected row count");
            }
            img_tokens.push_back(vi.tokens());
            grids.emplace_back(vi.gh, vi.gw);
            emb.insert(emb.end(), vi.rows.begin(), vi.rows.end());
        }
        const int32_t img_id = vision->config().image_token_id;
        size_t pads = 0, runs = 0;
        bool all_single = true;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == img_id) {
                ++pads;
                if (i == 0 || prompt_ids[i - 1] != img_id) {
                    ++runs;
                } else {
                    all_single = false;
                }
            }
        }
        if (runs != req.images.size()) {
            return reject("prompt has " + std::to_string(runs) + " image placeholders for " +
                          std::to_string(req.images.size()) + " pictures");
        }
        bool need_expand = false;
        for (int t : img_tokens) {
            if (t != 1) need_expand = true;
        }
        std::vector<int32_t> expanded;
        if (pads == runs && all_single && need_expand) {
            size_t k = 0;
            for (int32_t id : prompt_ids) {
                if (id == img_id) {
                    for (int j = 0; j < img_tokens[k]; ++j) expanded.push_back(img_id);
                    ++k;
                } else {
                    expanded.push_back(id);
                }
            }
        } else {
            expanded = prompt_ids;
        }
        if (static_cast<int>(expanded.size()) >= max_positions) {
            return reject("multimodal prompt exceeds the context length");
        }
        std::vector<int32_t> table;
        Status mst = BuildQwenMropeTable(expanded, grids, img_id, max_positions, &table);
        if (!mst.ok()) return reject(mst.message());
        state->embed_rows.assign(expanded.size(), -1);
        int row_base = 0;
        size_t k = 0;
        for (size_t i = 0; i < expanded.size();) {
            if (expanded[i] != img_id) {
                ++i;
                continue;
            }
            const int t = img_tokens[k];
            for (int j = 0; j < t; ++j) {
                state->embed_rows[i + static_cast<size_t>(j)] = row_base + j;
            }
            row_base += t;
            i += static_cast<size_t>(t);
            ++k;
        }
        state->image_emb = std::move(emb);
        state->mrope_table = std::move(table);
        prompt_ids = std::move(expanded);
    }
    state->prompt = std::move(prompt_ids);
    if (state->prompt.empty() && model->tokenizer.bos_id() >= 0) {
        state->prompt.push_back(model->tokenizer.bos_id());
    }
    if (state->prompt.empty()) {
        state->prompt.push_back(0);
    }
    if (static_cast<int>(state->prompt.size()) >= max_positions) {
        state->prompt.resize(static_cast<size_t>(max_positions - 1));
    }
    state->prefill_tokens = static_cast<int>(state->prompt.size());
    state->enqueue_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    active.push_back(std::move(state));
    return active.back()->id;
}

void Engine::Impl::FinishSequence(SequenceState& seq) {
    seq.finished = true;
    seq.end_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    GenerationStats stats;
    stats.prompt_tokens = seq.prefill_tokens;
    stats.generated_tokens = static_cast<int32_t>(seq.generated.size());
    if (seq.first_token_time > 0.0) {
        stats.prefill_seconds = std::max(0.0, seq.first_token_time - seq.enqueue_time);
        stats.decode_seconds = std::max(0.0, seq.end_time - seq.first_token_time);
    } else {
        stats.prefill_seconds = std::max(0.0, seq.end_time - seq.enqueue_time);
        stats.decode_seconds = 0.0;
    }
    stats.finish_reason = seq.finish_reason;

    std::string tail = PopValidUtf8(&seq.pending_bytes, true);
    if (!tail.empty()) {
        seq.output_text += tail;
        if (seq.callback) {
            TokenEvent ev;
            ev.request_id = seq.id;
            ev.token_id = -1;
            ev.text = tail;
            ev.finished = true;
            ev.stats = stats;
            seq.callback(ev);
        }
    }
    if (seq.callback && tail.empty()) {
        TokenEvent ev;
        ev.request_id = seq.id;
        ev.token_id = -1;
        ev.text = "";
        ev.finished = true;
        ev.stats = stats;
        seq.callback(ev);
    }
    for (int b : seq.blocks) {
        if (q4_kv) q4_kv->FreeBlock(b);
        else kv_cache->FreeBlock(b);
        kv_blocks_used.fetch_sub(1, std::memory_order_relaxed);
    }
    seq.blocks.clear();
    if (q4_exec && seq.q4_slot >= 0) {
        q4_exec->ResetSlot(seq.q4_slot);
        q4_exec->ClearMropeSlot(seq.q4_slot);
        if (dflash) dflash->ResetSlot(seq.q4_slot);
        q4_slots[static_cast<size_t>(seq.q4_slot)] = Qwen4SlotState{};
        q4_slots[static_cast<size_t>(seq.q4_slot)].in_use = false;
        q4_free_slots.push_back(seq.q4_slot);
        seq.q4_slot = -1;
    }
    completed_text[seq.id] = seq.output_text;
    completed_stats[seq.id] = stats;
}

bool Engine::Impl::AppendGeneratedToken(SequenceState& seq, int32_t tok) {
    if (seq.first_token_time == 0.0) {
        seq.first_token_time =
            std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
    }
    seq.generated.push_back(tok);
    std::string bytes = model->tokenizer.DecodeToken(tok, true);
    if (!bytes.empty()) {
        seq.pending_bytes += bytes;
        std::string emit = PopValidUtf8(&seq.pending_bytes, false);
        if (!emit.empty()) {
            seq.output_text += emit;
            if (seq.callback) {
                TokenEvent ev;
                ev.request_id = seq.id;
                ev.token_id = tok;
                ev.text = emit;
                ev.finished = false;
                seq.callback(ev);
            }
        }
    }
    if (model->tokenizer.eos_id() >= 0 && tok == model->tokenizer.eos_id()) {
        seq.finish_reason = 1;
        return true;
    }
    if (static_cast<int32_t>(seq.generated.size()) >= seq.max_new_tokens) {
        seq.finish_reason = 0;
        return true;
    }
    if (seq.kv_len >= max_positions) {
        seq.finish_reason = 0;
        return true;
    }
    return false;
}

Status Engine::Impl::StepSpeculative(SequenceState& seq, int max_drafts) {
    if (!q4_exec || !q4_exec->has_mtp()) return Status::Ok();
    const int slot = seq.q4_slot;
    if (slot < 0) return Status::Ok();
    const int pos = seq.kv_len;
    if (pos >= max_positions) {
        seq.finished = true;
        seq.finish_reason = 0;
        FinishSequence(seq);
        return Status::Ok();
    }
    int W = max_drafts;
    if (W > 31) W = 31;
    if (W > max_tokens - 1) W = max_tokens - 1;
    if (W < 0) W = 0;
    if (pos + 1 + W > max_positions) W = max_positions - pos - 1;
    if (W < 0) W = 0;
    // Ensure KV blocks cover the whole verify window; shrink the window if the
    // cache is nearly full.
    while (W > 0 && !EnsureBlocks(seq, pos + 1 + W)) --W;
    if (!EnsureBlocks(seq, pos + 1)) {
        seq.finished = true;
        seq.finish_reason = 0;
        FinishSequence(seq);
        return Status::Ok();
    }
    std::vector<int32_t> bt(static_cast<size_t>(max_blocks_per_seq), 0);
    for (size_t b = 0; b < seq.blocks.size() && b < static_cast<size_t>(max_blocks_per_seq); ++b) {
        bt[b] = seq.blocks[b];
    }
    const int32_t t0 = seq.pending_token;
    const std::array<int32_t, 2> saved_ple = q4_slots[static_cast<size_t>(slot)].ple_ctx;
    AGSERVE_RETURN_IF_ERROR(q4_exec->SnapshotSlot(slot));

    // Draft W tokens with the MTP block.
    std::vector<int32_t> drafts;
    drafts.reserve(static_cast<size_t>(W));
    std::vector<float> lg;
    for (int i = 0; i < W; ++i) {
        const int32_t tok = (i == 0) ? t0 : drafts[static_cast<size_t>(i - 1)];
        const int32_t p = pos - 1 + i;
        if (i == 0) {
            AGSERVE_RETURN_IF_ERROR(q4_exec->MtpDraftSlot(tok, p, slot, bt, false, &lg));
        } else {
            AGSERVE_RETURN_IF_ERROR(q4_exec->MtpDraftChain(tok, p, slot, bt, &lg));
        }
        drafts.push_back(ArgmaxRow(lg.data(), vocab));
    }

    // Verify the whole window in one target forward pass.
    std::vector<int32_t> vtoks;
    vtoks.reserve(static_cast<size_t>(W + 1));
    vtoks.push_back(t0);
    for (int32_t d : drafts) vtoks.push_back(d);
    std::vector<int32_t> vpos(static_cast<size_t>(W + 1));
    std::vector<int32_t> vseq(static_cast<size_t>(W + 1), 0);
    std::vector<int32_t> vslots(static_cast<size_t>(W + 1), slot);
    std::vector<int32_t> vsample(static_cast<size_t>(W + 1));
    for (int j = 0; j <= W; ++j) {
        vpos[static_cast<size_t>(j)] = pos + j;
        vsample[static_cast<size_t>(j)] = j;
    }
    std::vector<float> vlogits;
    AGSERVE_RETURN_IF_ERROR(q4_exec->ForwardBatch(vtoks, vpos, vseq, vsample, vslots, bt, 1,
                                                  q4_slots, &vlogits));

    int a = 0;
    int32_t new_tok = -1;
    for (int i = 0; i < W; ++i) {
        const int32_t tgt =
            ArgmaxRow(&vlogits[static_cast<size_t>(i) * static_cast<size_t>(vocab)], vocab);
        if (tgt == drafts[static_cast<size_t>(i)]) {
            ++a;
        } else {
            new_tok = tgt;
            break;
        }
    }
    if (new_tok < 0) {
        new_tok = ArgmaxRow(&vlogits[static_cast<size_t>(W) * static_cast<size_t>(vocab)], vocab);
    }

    if (std::getenv("AGSERVE_SPEC_STATS")) {
        std::fprintf(stderr, "[spec] pos=%d W=%d accepted=%d new=%d\n", pos, W, a, new_tok);
    }

    if (a < W) {
        // Rejected suffix: roll the recurrent state back and replay only the
        // accepted prefix so target + MTP states match the accepted tokens.
        AGSERVE_RETURN_IF_ERROR(q4_exec->RestoreSlot(slot));
        q4_slots[static_cast<size_t>(slot)].ple_ctx = saved_ple;
        std::vector<int32_t> rtoks;
        rtoks.reserve(static_cast<size_t>(a + 1));
        rtoks.push_back(t0);
        for (int i = 0; i < a; ++i) rtoks.push_back(drafts[static_cast<size_t>(i)]);
        std::vector<int32_t> rpos(static_cast<size_t>(a + 1));
        std::vector<int32_t> rseq(static_cast<size_t>(a + 1), 0);
        std::vector<int32_t> rslots(static_cast<size_t>(a + 1), slot);
        for (int j = 0; j <= a; ++j) rpos[static_cast<size_t>(j)] = pos + j;
        std::vector<float> dummy;
        std::vector<int32_t> no_sample;
        AGSERVE_RETURN_IF_ERROR(q4_exec->ForwardBatch(rtoks, rpos, rseq, no_sample, rslots, bt,
                                                      1, q4_slots, &dummy));
        AGSERVE_RETURN_IF_ERROR(
            q4_exec->MtpDraftSlot(t0, pos - 1, slot, bt, true, &lg, false));
        for (int j = 0; j < a; ++j) {
            AGSERVE_RETURN_IF_ERROR(q4_exec->MtpDraftChain(
                drafts[static_cast<size_t>(j)], pos + j, slot, bt, &lg, false));
        }
    } else if (W >= 1) {
        // Full acceptance: one extra MTP step covers position pos + W - 1.
        AGSERVE_RETURN_IF_ERROR(q4_exec->MtpDraft(
            drafts[static_cast<size_t>(W - 1)], pos + W - 1, slot, bt, W - 1, &lg, false));
    } else {
        // W == 0: only the pending token was verified.
        AGSERVE_RETURN_IF_ERROR(
            q4_exec->MtpDraftSlot(t0, pos - 1, slot, bt, true, &lg, false));
    }

    seq.kv_len = pos + a + 1;
    seq.has_pending_token = false;
    seq.pending_token = -1;
    bool done = false;
    for (int i = 0; i < a && !done; ++i) {
        const int32_t tok = drafts[static_cast<size_t>(i)];
        if (AppendGeneratedToken(seq, tok)) {
            done = true;
        } else {
            seq.pending_token = tok;
            seq.has_pending_token = true;
        }
    }
    if (!done) {
        if (AppendGeneratedToken(seq, new_tok)) {
            done = true;
        } else {
            seq.pending_token = new_tok;
            seq.has_pending_token = true;
        }
    }
    if (done) {
        seq.finished = true;
        FinishSequence(seq);
    }
    return Status::Ok();
}

Status Engine::Impl::StepSpeculativeDflash(SequenceState& seq, int max_drafts) {
    if (!q4_exec || !dflash) return Status::Ok();
    const int slot = seq.q4_slot;
    if (slot < 0) return Status::Ok();
    const int pos = seq.kv_len;
    if (pos >= max_positions) {
        seq.finished = true;
        seq.finish_reason = 0;
        FinishSequence(seq);
        return Status::Ok();
    }
    int W = max_drafts;
    if (W > dflash->max_drafts()) W = dflash->max_drafts();
    if (W > max_tokens - 1) W = max_tokens - 1;
    if (W < 0) W = 0;
    if (pos + 1 + W > max_positions) W = max_positions - pos - 1;
    if (W < 0) W = 0;
    while (W > 0 && !EnsureBlocks(seq, pos + 1 + W)) --W;
    if (!EnsureBlocks(seq, pos + 1)) {
        seq.finished = true;
        seq.finish_reason = 0;
        FinishSequence(seq);
        return Status::Ok();
    }
    std::vector<int32_t> bt(static_cast<size_t>(max_blocks_per_seq), 0);
    for (size_t b = 0; b < seq.blocks.size() && b < static_cast<size_t>(max_blocks_per_seq); ++b) {
        bt[b] = seq.blocks[b];
    }
    const int32_t t0 = seq.pending_token;
    const std::array<int32_t, 2> saved_ple = q4_slots[static_cast<size_t>(slot)].ple_ctx;
    AGSERVE_RETURN_IF_ERROR(q4_exec->SnapshotSlot(slot));

    // Draft W tokens with the DFlash2 block drafter. `D` is the number of
    // tokens actually drafted (may be shorter when the selector confidence
    // falls below the threshold).
    std::vector<int32_t> drafts;
    std::vector<float> probs;
    AGSERVE_RETURN_IF_ERROR(dflash->Draft(slot, t0, pos, W, &drafts, &probs));
    const int D = static_cast<int>(drafts.size());

    std::vector<int32_t> vtoks;
    vtoks.reserve(static_cast<size_t>(D + 1));
    vtoks.push_back(t0);
    for (int32_t d : drafts) vtoks.push_back(d);
    std::vector<int32_t> vpos(static_cast<size_t>(D + 1));
    std::vector<int32_t> vseq(static_cast<size_t>(D + 1), 0);
    std::vector<int32_t> vslots(static_cast<size_t>(D + 1), slot);
    std::vector<int32_t> vsample(static_cast<size_t>(D + 1));
    for (int j = 0; j <= D; ++j) {
        vpos[static_cast<size_t>(j)] = pos + j;
        vsample[static_cast<size_t>(j)] = j;
    }
    std::vector<float> vlogits;
    AGSERVE_RETURN_IF_ERROR(q4_exec->ForwardBatch(vtoks, vpos, vseq, vsample, vslots, bt, 1,
                                                  q4_slots, &vlogits));

    int a = 0;
    int32_t new_tok = -1;
    for (int i = 0; i < D; ++i) {
        const int32_t tgt =
            ArgmaxRow(&vlogits[static_cast<size_t>(i) * static_cast<size_t>(vocab)], vocab);
        if (tgt == drafts[static_cast<size_t>(i)]) {
            ++a;
        } else {
            new_tok = tgt;
            break;
        }
    }
    if (new_tok < 0) {
        new_tok = ArgmaxRow(&vlogits[static_cast<size_t>(D) * static_cast<size_t>(vocab)], vocab);
    }

    // Commit the accepted target taps (positions pos..pos+a) to the drafter's
    // context ring before any replay overwrites the wave tap buffer.
    if (q4_exec->tap_buffer()) {
        AGSERVE_RETURN_IF_ERROR(
            dflash->RecordContext(slot, *q4_exec->tap_buffer(), 0, a + 1, pos));
    }

    if (std::getenv("AGSERVE_SPEC_STATS")) {
        std::fprintf(stderr, "[dflash] pos=%d W=%d D=%d accepted=%d new=%d\n", pos, W, D, a,
                     new_tok);
    }

    if (a < D) {
        // Rejected suffix: roll the recurrent state back and replay only the
        // accepted prefix.
        AGSERVE_RETURN_IF_ERROR(q4_exec->RestoreSlot(slot));
        q4_slots[static_cast<size_t>(slot)].ple_ctx = saved_ple;
        std::vector<int32_t> rtoks;
        rtoks.reserve(static_cast<size_t>(a + 1));
        rtoks.push_back(t0);
        for (int i = 0; i < a; ++i) rtoks.push_back(drafts[static_cast<size_t>(i)]);
        std::vector<int32_t> rpos(static_cast<size_t>(a + 1));
        std::vector<int32_t> rseq(static_cast<size_t>(a + 1), 0);
        std::vector<int32_t> rslots(static_cast<size_t>(a + 1), slot);
        for (int j = 0; j <= a; ++j) rpos[static_cast<size_t>(j)] = pos + j;
        std::vector<float> dummy;
        std::vector<int32_t> no_sample;
        AGSERVE_RETURN_IF_ERROR(q4_exec->ForwardBatch(rtoks, rpos, rseq, no_sample, rslots, bt,
                                                      1, q4_slots, &dummy));
    }

    seq.kv_len = pos + a + 1;
    seq.has_pending_token = false;
    seq.pending_token = -1;
    bool done = false;
    for (int i = 0; i < a && !done; ++i) {
        const int32_t tok = drafts[static_cast<size_t>(i)];
        if (AppendGeneratedToken(seq, tok)) {
            done = true;
        } else {
            seq.pending_token = tok;
            seq.has_pending_token = true;
        }
    }
    if (!done) {
        if (AppendGeneratedToken(seq, new_tok)) {
            done = true;
        } else {
            seq.pending_token = new_tok;
            seq.has_pending_token = true;
        }
    }
    if (done) {
        seq.finished = true;
        FinishSequence(seq);
    }
    return Status::Ok();
}

Status Engine::Impl::Step() {
    {
        std::lock_guard<std::mutex> lock(cancel_mu);
        if (!pending_cancels.empty()) {
            for (uint64_t id : pending_cancels) {
                for (auto& up : active) {
                    if (up->id == id) up->cancel_requested.store(true, std::memory_order_relaxed);
                }
            }
            pending_cancels.clear();
        }
    }
    if (active.empty()) return Status::Ok();
    struct Chosen {
        SequenceState* seq = nullptr;
        bool sample = false;
        int sample_row = -1;
        bool is_prefill = false;
        int tok_start = -1;
        int tok_count = 0;
        int prefill_pos0 = 0;
    };
    int budget = max_tokens;
    std::vector<int32_t> tokens;
    std::vector<int32_t> positions;
    std::vector<int32_t> seq_ids;
    std::vector<int32_t> state_slots;
    std::vector<int32_t> sample_rows;
    std::vector<int32_t> wave_embed_rows;
    std::vector<float> wave_embed_data;
    bool wave_has_embed = false;
    std::vector<Chosen> chosen;
    std::vector<SequenceState*> spec_cands;
    int n_batch_seqs = 0;
    Status slot_err = Status::Ok();
    auto acquire_q4_slot = [&](SequenceState& seq) -> bool {
        if (!q4_exec) return true;
        if (seq.q4_slot >= 0) return true;
        if (q4_free_slots.empty()) return false;
        seq.q4_slot = q4_free_slots.back();
        q4_free_slots.pop_back();
        q4_exec->ResetSlot(seq.q4_slot);
        q4_exec->ClearMropeSlot(seq.q4_slot);
        if (dflash) dflash->ResetSlot(seq.q4_slot);
        q4_slots[static_cast<size_t>(seq.q4_slot)] = Qwen4SlotState{};
        q4_slots[static_cast<size_t>(seq.q4_slot)].in_use = true;
        if (!seq.mrope_table.empty()) {
            slot_err = q4_exec->SetMropeTable(seq.q4_slot, seq.mrope_table);
            if (!slot_err.ok()) return false;
        }
        return true;
    };

    // Fair chunked prefill: split the step's token budget across all sequences
    // still prefilling so concurrent prompts advance together (even TTFTs)
    // instead of one prompt monopolising the budget until done.
    int pref_waiting = 0;
    for (const auto& up : active) {
        if (!up->finished && !up->prompt_done) ++pref_waiting;
    }

    for (auto& up : active) {
        SequenceState& seq = *up;
        if (seq.finished) continue;
        if (seq.cancel_requested.load(std::memory_order_relaxed)) {
            seq.finished = true;
            seq.finish_reason = 2;
            continue;
        }
        if (n_batch_seqs >= max_seqs) break;
        if (!seq.prompt_done) {
            int remaining = static_cast<int>(seq.prompt.size()) - seq.prompt_filled;
            if (remaining <= 0) {
                seq.prompt_done = true;
                continue;
            }
            int share = pref_waiting > 1 ? std::max(1, budget / pref_waiting) : budget;
            int take = std::min(remaining, std::min(budget, share));
            if (take <= 0) continue;
            int end_pos = seq.kv_len + take;
            if (end_pos > max_positions) take = max_positions - seq.kv_len;
            if (take <= 0) {
                seq.finished = true;
                seq.finish_reason = 0;
                continue;
            }
            if (!EnsureBlocks(seq, end_pos)) {
                if (chosen.empty()) continue;
                break;
            }
            if (!acquire_q4_slot(seq)) {
                if (!slot_err.ok()) return slot_err;
                if (chosen.empty()) continue;
                break;
            }
            int slot = n_batch_seqs++;
            bool sample = (seq.prompt_filled + take == static_cast<int>(seq.prompt.size()));
            const int tok_start = static_cast<int>(tokens.size());
            for (int i = 0; i < take; ++i) {
                const int p = seq.prompt_filled + i;
                tokens.push_back(seq.prompt[static_cast<size_t>(p)]);
                positions.push_back(seq.kv_len + i);
                seq_ids.push_back(slot);
                state_slots.push_back(seq.q4_slot);
                int32_t erow = -1;
                if (static_cast<size_t>(p) < seq.embed_rows.size()) {
                    erow = seq.embed_rows[static_cast<size_t>(p)];
                }
                if (erow >= 0) {
                    const size_t off = static_cast<size_t>(erow) * static_cast<size_t>(hidden);
                    if (off + static_cast<size_t>(hidden) <= seq.image_emb.size()) {
                        const int32_t compact = static_cast<int32_t>(wave_embed_data.size() / hidden);
                        wave_embed_data.insert(wave_embed_data.end(),
                                               seq.image_emb.begin() + off,
                                               seq.image_emb.begin() + off + hidden);
                        wave_embed_rows.push_back(compact);
                        wave_has_embed = true;
                    } else {
                        wave_embed_rows.push_back(-1);
                    }
                } else {
                    wave_embed_rows.push_back(-1);
                }
            }
            Chosen c;
            c.seq = &seq;
            c.sample = sample;
            c.is_prefill = true;
            c.tok_start = tok_start;
            c.tok_count = take;
            c.prefill_pos0 = seq.kv_len;
            if (sample) {
                c.sample_row = static_cast<int>(tokens.size()) - 1;
                sample_rows.push_back(c.sample_row);
            }
            chosen.push_back(c);
            budget -= take;
            seq.prompt_filled += take;
            seq.kv_len += take;
            if (seq.prompt_filled == static_cast<int>(seq.prompt.size())) {
                seq.prompt_done = true;
                if (pref_waiting > 0) --pref_waiting;
            }
        } else {
            if (budget <= 0) break;
            if (!seq.has_pending_token) continue;
            int pos = seq.kv_len;
            if (pos >= max_positions) {
                seq.finished = true;
                seq.finish_reason = 0;
                continue;
            }
            bool greedy = (seq.cfg.temperature <= 0.0f || seq.cfg.top_k == 1);
            if (opts.spec_tokens > 0 && q4_exec && greedy &&
                (dflash || q4_exec->has_mtp())) {
                if (!acquire_q4_slot(seq)) {
                    if (!slot_err.ok()) return slot_err;
                    continue;
                }
                spec_cands.push_back(&seq);
                budget -= 1;
                continue;
            }
            if (!EnsureBlocks(seq, pos + 1)) continue;
            if (!acquire_q4_slot(seq)) {
                if (!slot_err.ok()) return slot_err;
                continue;
            }
            int slot = n_batch_seqs++;
            tokens.push_back(seq.pending_token);
            positions.push_back(pos);
            seq_ids.push_back(slot);
            state_slots.push_back(seq.q4_slot);
            wave_embed_rows.push_back(-1);
            Chosen c;
            c.seq = &seq;
            c.sample = true;
            c.is_prefill = false;
            c.sample_row = static_cast<int>(tokens.size()) - 1;
            sample_rows.push_back(c.sample_row);
            chosen.push_back(c);
            budget -= 1;
            seq.kv_len = pos + 1;
            seq.has_pending_token = false;
        }
    }

    for (auto& up : active) {
        if (up->finished) continue;
        // A sequence that could not be scheduled this step keeps its state.
    }
    // Check finished-only sequences (e.g., context limit) before returning.
    for (auto& up : active) {
        if (up->finished) FinishSequence(*up);
    }
    active.erase(std::remove_if(active.begin(), active.end(),
                                [](const std::unique_ptr<SequenceState>& p) {
                                    return p->finished;
                                }),
                 active.end());

    if (chosen.empty() && spec_cands.empty()) {
        if (active.empty()) return Status::Ok();
        return Status::Error(StatusCode::kOutOfMemory,
                             "scheduler could not schedule any request (KV cache full)");
    }

    if (!chosen.empty()) {
        std::vector<int32_t> block_table_host(static_cast<size_t>(n_batch_seqs) * max_blocks_per_seq, 0);
        // chosen order matches batch-local slot assignment.
        std::vector<SequenceState*> slot_seqs(static_cast<size_t>(n_batch_seqs), nullptr);
        {
            // Reconstruct slot association in the same order as assignment: chosen
            // entries were pushed in slot order.
            int slot = 0;
            for (const auto& c : chosen) slot_seqs[static_cast<size_t>(slot++)] = c.seq;
            for (int s = 0; s < n_batch_seqs; ++s) {
                const auto& blocks = slot_seqs[static_cast<size_t>(s)]->blocks;
                for (size_t b = 0; b < blocks.size() && static_cast<int>(b) < max_blocks_per_seq; ++b) {
                    block_table_host[static_cast<size_t>(s) * max_blocks_per_seq + b] = blocks[b];
                }
            }
        }

        std::vector<float> logits;
        Status st = ForwardBatch(tokens, positions, seq_ids, sample_rows, state_slots,
                                 block_table_host, n_batch_seqs, &logits,
                                 wave_has_embed ? &wave_embed_rows : nullptr,
                                 wave_has_embed ? &wave_embed_data : nullptr);
        if (!st.ok()) return st;

        // DFlash2 context: record target block-input taps for every processed
        // token of each sequence (prefill chunks and plain decode rows).
        if (dflash) {
            const DeviceBuffer* taps = q4_exec->tap_buffer();
            if (taps) {
                for (const auto& c : chosen) {
                    if (c.is_prefill) {
                        st = dflash->RecordContext(c.seq->q4_slot, *taps, c.tok_start,
                                                   c.tok_count, c.prefill_pos0);
                        if (!st.ok()) return st;
                    } else if (c.sample_row >= 0) {
                        st = dflash->RecordContext(
                            c.seq->q4_slot, *taps, c.sample_row, 1,
                            positions[static_cast<size_t>(c.sample_row)]);
                        if (!st.ok()) return st;
                    }
                }
            }
        }

        // MTP prompt prefill: advance the MTP layer KV/indexer state over the
        // prefill chunk using the target residuals captured in the wave. The
        // last prompt token's MTP position is written on the first decode step
        // once the sampled token is known.
        if (q4_exec && q4_exec->has_mtp() && !dflash && opts.spec_tokens > 0) {
            bool any_mtp = false;
            for (const auto& c : chosen) {
                if (!c.is_prefill) continue;
                const int L = static_cast<int>(c.seq->prompt.size());
                for (int i = 0; i < c.tok_count; ++i) {
                    if (c.prefill_pos0 + i + 1 < L) {
                        any_mtp = true;
                        break;
                    }
                }
                if (any_mtp) break;
            }
            if (any_mtp) {
                st = q4_exec->MtpSaveWaveHidden(static_cast<int>(tokens.size()));
                if (!st.ok()) return st;
                for (const auto& c : chosen) {
                    if (!c.is_prefill) continue;
                    const int L = static_cast<int>(c.seq->prompt.size());
                    std::vector<int32_t> tnext;
                    std::vector<int32_t> posv;
                    for (int i = 0; i < c.tok_count; ++i) {
                        const int p = c.prefill_pos0 + i;
                        if (p + 1 < L) {
                            tnext.push_back(c.seq->prompt[static_cast<size_t>(p + 1)]);
                            posv.push_back(p);
                        }
                    }
                    if (tnext.empty()) continue;
                    std::vector<int32_t> bt(static_cast<size_t>(max_blocks_per_seq), 0);
                    for (size_t b = 0;
                         b < c.seq->blocks.size() && b < static_cast<size_t>(max_blocks_per_seq); ++b) {
                        bt[b] = c.seq->blocks[b];
                    }
                    st = q4_exec->MtpPrefill(c.seq->q4_slot, c.tok_start, tnext, posv, bt);
                    if (!st.ok()) return st;
                }
            }
        }

        int sample_idx = 0;
        for (auto& c : chosen) {
            if (!c.sample) continue;
            SequenceState& seq = *c.seq;
            const float* row = &logits[static_cast<size_t>(sample_idx) * vocab];
            sample_idx++;
            SamplerConfig sc;
            sc.temperature = seq.cfg.temperature;
            sc.top_p = seq.cfg.top_p;
            sc.top_k = seq.cfg.top_k;
            sc.seed = seq.cfg.seed;
            int32_t tok = seq.sampler->Sample(row, vocab, sc);
            if (AppendGeneratedToken(seq, tok)) {
                seq.finished = true;
                FinishSequence(seq);
            } else {
                seq.pending_token = tok;
                seq.has_pending_token = true;
            }
        }
    }

    // Speculative decode for greedy Qwen4 sequences with an MTP block.
    for (SequenceState* sp : spec_cands) {
        SequenceState& seq = *sp;
        if (seq.finished) continue;
        Status sst = dflash ? StepSpeculativeDflash(seq, opts.spec_tokens)
                            : StepSpeculative(seq, opts.spec_tokens);
        if (!sst.ok()) return sst;
    }

    active.erase(std::remove_if(active.begin(), active.end(),
                                [](const std::unique_ptr<SequenceState>& p) {
                                    return p->finished;
                                }),
                 active.end());
    return Status::Ok();
}

Status Engine::Impl::RunUntilIdle() {
    while (!active.empty()) {
        Status st = Step();
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

core::Result<std::unique_ptr<Engine>> Engine::Create(const EngineOptions& options) {
    auto impl = std::make_unique<Impl>();
    Status st = impl->Init(options);
    if (!st.ok()) return st;
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

uint64_t Engine::Submit(const GenerateRequest& request, const GenerationConfig& config,
                        TokenCallback callback) {
    return impl_->Submit(request, config, std::move(callback));
}

core::Status Engine::Step() { return impl_->Step(); }
core::Status Engine::RunUntilIdle() { return impl_->RunUntilIdle(); }
bool Engine::HasPending() const { return !impl_->active.empty(); }

void Engine::Cancel(uint64_t request_id) {
    std::lock_guard<std::mutex> lock(impl_->cancel_mu);
    impl_->pending_cancels.push_back(request_id);
}

bool Engine::CollectResult(uint64_t request_id, std::string* text, GenerationStats* stats) {
    auto tit = impl_->completed_text.find(request_id);
    auto sit = impl_->completed_stats.find(request_id);
    if (tit == impl_->completed_text.end() && sit == impl_->completed_stats.end()) return false;
    if (text && tit != impl_->completed_text.end()) *text = std::move(tit->second);
    if (stats && sit != impl_->completed_stats.end()) *stats = sit->second;
    if (tit != impl_->completed_text.end()) impl_->completed_text.erase(tit);
    if (sit != impl_->completed_stats.end()) impl_->completed_stats.erase(sit);
    return true;
}

core::Result<std::string> Engine::Generate(const std::string& prompt, const GenerationConfig& config,
                                           GenerationStats* stats) {
    std::string output;
    uint64_t id = Submit(GenerateRequest{prompt, {}, {}}, config, [&](const TokenEvent& ev) {
        output += ev.text;
    });
    Status st = RunUntilIdle();
    if (!st.ok()) return st;
    GenerationStats collected;
    std::string stored;
    if (CollectResult(id, &stored, &collected)) {
        if (stats) *stats = collected;
        if (output.empty()) output = stored;
        if (collected.finish_reason == -1) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "request preprocessing failed");
        }
    } else if (stats) {
        *stats = GenerationStats{};
    }
    return output;
}

int32_t Engine::CountTokens(const std::string& text) const {
    auto ids = impl_->model->tokenizer.Encode(text);
    if (!ids.ok()) return -1;
    return static_cast<int32_t>(ids.value().size());
}

int32_t Engine::ContextLength() const { return impl_->max_positions; }
int32_t Engine::VocabSize() const { return impl_->vocab; }

EngineModelInfo Engine::Info() const {
    EngineModelInfo info;
    const ModelConfig& cfg = impl_->model->config;
    info.arch = cfg.arch;
    info.n_layers = cfg.n_layers;
    info.hidden_size = cfg.hidden_size;
    info.intermediate_size = cfg.intermediate_size;
    info.n_heads = cfg.n_heads;
    info.n_kv_heads = cfg.n_kv_heads;
    info.head_dim = cfg.head_dim;
    info.vocab_size = cfg.vocab_size;
    info.context_length = impl_->max_positions;
    if (impl_->placement == PlacementMode::kSingle) info.placement = "single";
    else if (impl_->placement == PlacementMode::kLayerPipeline) info.placement = "layer_pipeline";
    else info.placement = "tensor_shard";
    for (const AceDeviceRef* d : impl_->devices) {
        EngineDeviceInfo dev;
        dev.kind = core::DeviceKindName(d->kind);
        dev.index = d->index;
        dev.name = d->name;
        dev.total_memory = static_cast<uint64_t>(d->props.total_memory);
        info.devices.push_back(std::move(dev));
    }
    // Qwen4 owns its KV cache (impl_->kv_cache stays null on that path).
    if (impl_->q4_kv) {
        info.kv_blocks = impl_->q4_kv->num_blocks();
        info.kv_block_size = impl_->q4_kv->block_size();
    } else if (impl_->kv_cache) {
        info.kv_blocks = impl_->kv_cache->num_blocks();
        info.kv_block_size = impl_->kv_cache->block_size();
    }
    info.kv_blocks_used = impl_->kv_blocks_used.load(std::memory_order_relaxed);
    info.max_batch_tokens = impl_->max_tokens;
    info.max_sequences = impl_->max_seqs;
    info.rope_mode = cfg.rope_mode;
    info.spec_tokens = impl_->opts.spec_tokens;
    info.draft = impl_->opts.draft;
    info.dflash2_pack = impl_->opts.dflash2_pack;
    info.draft_conf = impl_->opts.dflash_conf;
    info.vision_mmproj = impl_->opts.vision_mmproj;
    if (impl_->q4_model) {
        const Qwen4Model& q4m = *impl_->q4_model;
        if (q4m.ple_device >= 0 &&
            static_cast<size_t>(q4m.ple_device) < impl_->devices.size()) {
            info.ple_device = impl_->devices[static_cast<size_t>(q4m.ple_device)]->name;
        }
        if (q4m.cold_device >= 0 &&
            static_cast<size_t>(q4m.cold_device) < impl_->devices.size()) {
            info.cold_device = impl_->devices[static_cast<size_t>(q4m.cold_device)]->name;
        }
        info.hot_cold_experts = q4m.hot_cold_experts;
    }
    for (const auto& mod : core::ModuleRegistry::Instance().DescribeAll()) {
        info.modules.push_back(mod.name);
    }
    return info;
}

std::string Engine::Describe() const {
    const EngineModelInfo info = Info();
    std::string out;
    out += "model=" + info.arch + " layers=" + std::to_string(info.n_layers) +
           " hidden=" + std::to_string(info.hidden_size) +
           " ffn=" + std::to_string(info.intermediate_size) +
           " heads=" + std::to_string(info.n_heads) + "/" + std::to_string(info.n_kv_heads) +
           " head_dim=" + std::to_string(info.head_dim) +
           " vocab=" + std::to_string(info.vocab_size) +
           " ctx=" + std::to_string(info.context_length) + "\n";
    out += "placement=" + info.placement + " devices=";
    for (size_t i = 0; i < info.devices.size(); ++i) {
        if (i) out += ",";
        out += info.devices[i].kind + ":" + std::to_string(info.devices[i].index) + "(" +
               info.devices[i].name + ")";
    }
    out += "\n";
    out += "kv_cache: blocks=" + std::to_string(info.kv_blocks) +
           " used=" + std::to_string(info.kv_blocks_used) +
           " block_size=" + std::to_string(info.kv_block_size) +
           " max_batch_tokens=" + std::to_string(info.max_batch_tokens) +
           " max_sequences=" + std::to_string(info.max_sequences) + "\n";
    out += "modules:";
    for (const auto& name : info.modules) out += " " + name;
    out += "\n";
    return out;
}

}  // namespace agserve::runtime
