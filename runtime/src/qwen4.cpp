#include "qwen4.h"

#include <ace.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <set>
#include <unordered_map>

#include "agserve/core/module.h"
#include "agserve/core/registry.h"

namespace agserve::runtime {

namespace {

using core::Status;
using core::StatusCode;

int64_t MetaI64(const GgufFile& f, const std::string& key, int64_t fallback = 0) {
    const GgufValue* v = f.Get(key);
    return v ? v->AsI64() : fallback;
}

float MetaF32(const GgufFile& f, const std::string& key, float fallback = 0.0f) {
    const GgufValue* v = f.Get(key);
    return v ? v->AsF32() : fallback;
}

std::vector<uint64_t> MetaU64Array(const GgufFile& f, const std::string& key) {
    std::vector<uint64_t> out;
    const GgufValue* v = f.Get(key);
    if (v && v->IsArray()) {
        for (const auto& e : v->arr) out.push_back(e.AsU64());
    }
    return out;
}

std::vector<bool> MetaBoolArray(const GgufFile& f, const std::string& key) {
    std::vector<bool> out;
    const GgufValue* v = f.Get(key);
    if (v && v->IsArray()) {
        for (const auto& e : v->arr) out.push_back(e.AsBool());
    }
    return out;
}

// Load a raw GGUF tensor into a device buffer without changing its quantization.
Status UploadTensor(const GgufCollection& coll, const std::string& name,
                    const AceDeviceRef& dev, Q4Tensor* out) {
    const GgufTensorRef* ref = coll.Tensor(name);
    if (!ref || !ref->info) {
        return Status::Error(StatusCode::kNotFound, "Qwen4 missing tensor: " + name);
    }
    core::QuantFormat fmt;
    if (!GgmlTypeToQuant(ref->info->type, &fmt)) {
        return Status::Error(StatusCode::kUnsupported,
                             "Qwen4 unsupported tensor type for " + name);
    }
    size_t bytes = coll.Bytes(*ref);
    Status st;
    out->buf = DeviceBuffer::Allocate(dev, bytes, &st);
    if (!out->buf) return st;
    st = out->buf->Upload(coll.Data(*ref), bytes);
    if (!st.ok()) return st;
    out->format = fmt;
    out->ggml_type = ref->info->type;
    out->rows = ref->info->dims.size() >= 2 ? static_cast<int64_t>(ref->info->dims[1]) : 1;
    out->cols = static_cast<int64_t>(ref->info->dims[0]);
    return Status::Ok();
}

// Upload a contiguous row range [row_begin, row_begin+row_count) of a 2D tensor.
Status UploadTensorRows(const GgufCollection& coll, const std::string& name,
                        int64_t row_begin, int64_t row_count,
                        const AceDeviceRef& dev, Q4Tensor* out) {
    const GgufTensorRef* ref = coll.Tensor(name);
    if (!ref || !ref->info || ref->info->dims.size() < 2) {
        return Status::Error(StatusCode::kNotFound, "Qwen4 missing tensor: " + name);
    }
    core::QuantFormat fmt;
    if (!GgmlTypeToQuant(ref->info->type, &fmt)) {
        return Status::Error(StatusCode::kUnsupported,
                             "Qwen4 unsupported tensor type for " + name);
    }
    size_t row_bytes = 0;
    if (!GgmlTypeRowBytes(ref->info->type, ref->info->dims[0], &row_bytes)) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 invalid row bytes: " + name);
    }
    int64_t total_rows = static_cast<int64_t>(ref->info->dims[1]);
    if (row_begin < 0 || row_count <= 0 || row_begin + row_count > total_rows) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 row range: " + name);
    }
    size_t bytes = static_cast<size_t>(row_count) * row_bytes;
    Status st;
    out->buf = DeviceBuffer::Allocate(dev, bytes, &st);
    if (!out->buf) return st;
    const uint8_t* src = coll.Data(*ref) + static_cast<size_t>(row_begin) * row_bytes;
    st = out->buf->Upload(src, bytes);
    if (!st.ok()) return st;
    out->format = fmt;
    out->ggml_type = ref->info->type;
    out->rows = row_count;
    out->cols = static_cast<int64_t>(ref->info->dims[0]);
    return Status::Ok();
}

Status UploadF32Vector(const GgufCollection& coll, const std::string& name,
                       const AceDeviceRef& dev, Q4Tensor* out) {
    const GgufTensorRef* ref = coll.Tensor(name);
    if (!ref || !ref->info) {
        return Status::Error(StatusCode::kNotFound, "Qwen4 missing tensor: " + name);
    }
    if (ref->info->type != 0) {
        return Status::Error(StatusCode::kUnsupported, "Qwen4 expected F32: " + name);
    }
    size_t bytes = coll.Bytes(*ref);
    Status st;
    out->buf = DeviceBuffer::Allocate(dev, bytes, &st);
    if (!out->buf) return st;
    st = out->buf->Upload(coll.Data(*ref), bytes);
    if (!st.ok()) return st;
    out->format = core::QuantFormat::kF32;
    out->ggml_type = 0;
    out->rows = static_cast<int64_t>(ref->info->n_elements);
    out->cols = 1;
    return Status::Ok();
}

}  // namespace

// ---------------------------------------------------------------------------
// Metadata-only load for Qwen4 (the full weights are loaded by Qwen4Model).
// ---------------------------------------------------------------------------
core::Result<std::unique_ptr<Model>> LoadQwen4Meta(
    const std::string& path, const std::vector<const AceDeviceRef*>& devices,
    int32_t requested_context, bool verbose) {
    auto coll_result = GgufCollection::Open(path);
    if (!coll_result.ok()) return coll_result.status();
    const GgufFile* f = coll_result.value()->primary();
    if (!f) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 empty collection");
    }
    auto model = std::unique_ptr<Model>(new Model());
    ModelConfig& cfg = model->config;
    cfg.arch = "qwen4exp";
    cfg.n_layers = static_cast<int32_t>(MetaI64(*f, "qwen4exp.block_count", 41)) - 1;
    cfg.hidden_size = static_cast<int32_t>(MetaI64(*f, "qwen4exp.embedding_length", 2048));
    cfg.n_heads = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.head_count", 16));
    cfg.n_kv_heads = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.head_count_kv", 2));
    cfg.head_dim = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.key_length", 256));
    cfg.intermediate_size = static_cast<int32_t>(MetaI64(*f, "qwen4exp.expert_feed_forward_length", 512));
    cfg.rms_eps = MetaF32(*f, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_freq_base = MetaF32(*f, "qwen4exp.rope.freq_base", 1e7f);
    cfg.rope_mode = 1;
    int64_t ctx = MetaI64(*f, "qwen4exp.context_length", 1048576);
    cfg.context_length = static_cast<int32_t>(ctx);
    const GgufTensorRef* emb = coll_result.value()->Tensor("token_embd.weight");
    if (!emb || !emb->info || emb->info->dims.size() < 2) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 missing token_embd.weight");
    }
    cfg.vocab_size = static_cast<int32_t>(emb->info->dims[1]);
    Status st = Tokenizer::FromGguf(*f, &model->tokenizer);
    if (!st.ok()) return st;

    // A 1M context cannot be backed by dense per-sequence state/KV; cap the
    // serving context to a practical window unless explicitly requested.
    int32_t max_pos = 32768;
    if (requested_context > 0) max_pos = std::min(max_pos, requested_context);
    model->max_positions = max_pos;
    model->rope_half_dim = 32;
    (void)devices;
    (void)verbose;
    return std::unique_ptr<Model>(std::move(model));
}

// ---------------------------------------------------------------------------
// Qwen4KvCache
// ---------------------------------------------------------------------------
Status Qwen4KvCache::Init(const AceDeviceRef& dev, int n_qsa_layers, int kv_heads,
                          int head_dim, int block_size, int num_blocks) {
    if (block_size <= 0 || (block_size % 4) != 0 || num_blocks <= 0) {
        return Status::Error(StatusCode::kInvalidArgument, "invalid Qwen4 KV geometry");
    }
    block_size_ = block_size;
    num_blocks_ = num_blocks;
    layers_.clear();
    free_blocks_.clear();
    size_t bytes = static_cast<size_t>(num_blocks) * kv_heads * block_size * head_dim *
                   sizeof(uint16_t);
    for (int l = 0; l < n_qsa_layers; ++l) {
        Status st;
        auto k = DeviceBuffer::Allocate(dev, bytes, &st);
        if (!k) return st;
        st = k->Zero();
        if (!st.ok()) return st;
        auto v = DeviceBuffer::Allocate(dev, bytes, &st);
        if (!v) return st;
        st = v->Zero();
        if (!st.ok()) return st;
        layers_.push_back(std::move(k));
        layers_.push_back(std::move(v));
    }
    Reset();
    return Status::Ok();
}

int Qwen4KvCache::max_blocks_per_seq(int max_positions) const {
    if (block_size_ <= 0) return 0;
    return std::min((max_positions + block_size_ - 1) / block_size_, num_blocks_);
}

void Qwen4KvCache::Reset() {
    free_blocks_.clear();
    free_blocks_.reserve(static_cast<size_t>(num_blocks_));
    for (int i = num_blocks_ - 1; i >= 0; --i) free_blocks_.push_back(i);
}

int Qwen4KvCache::AllocBlock() {
    if (free_blocks_.empty()) return -1;
    int id = free_blocks_.back();
    free_blocks_.pop_back();
    return id;
}

void Qwen4KvCache::FreeBlock(int id) {
    if (id >= 0 && id < num_blocks_) free_blocks_.push_back(id);
}

// ---------------------------------------------------------------------------
// Qwen4Model: load original quantized weights from the split GGUF shards.
// ---------------------------------------------------------------------------
namespace {

Status LoadQwen4Weights(const std::string& path, const AceDeviceRef& dev,
                        std::unique_ptr<Qwen4Model>* out, bool verbose) {
    auto coll_result = GgufCollection::Open(path);
    if (!coll_result.ok()) return coll_result.status();
    auto model = std::unique_ptr<Qwen4Model>(new Qwen4Model());
    model->collection = std::move(coll_result.value());
    const GgufCollection& coll = *model->collection;
    const GgufFile* f = coll.primary();
    if (!f) return Status::Error(StatusCode::kInvalidArgument, "Qwen4 empty collection");
    Qwen4Config& cfg = model->cfg;

    cfg.hidden = static_cast<int32_t>(MetaI64(*f, "qwen4exp.embedding_length", 2048));
    cfg.hc = static_cast<int32_t>(MetaI64(*f, "qwen4exp.hyper_connection.count", 4));
    cfg.hc_dim = cfg.hidden * cfg.hc;
    cfg.hc_rank = static_cast<int32_t>(MetaI64(*f, "qwen4exp.hyper_connection.low_rank", 256));
    cfg.vocab = static_cast<int32_t>(MetaI64(*f, "tokenizer.ggml.tokens", 248320));
    const GgufTensorRef* emb = coll.Tensor("token_embd.weight");
    if (emb && emb->info && emb->info->dims.size() >= 2) {
        cfg.vocab = static_cast<int32_t>(emb->info->dims[1]);
    }
    cfg.n_layers = static_cast<int32_t>(MetaI64(*f, "qwen4exp.block_count", 41)) - 1;
    cfg.eps = MetaF32(*f, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.gdn_hv = static_cast<int32_t>(MetaI64(*f, "qwen4exp.ssm.time_step_rank", 32));
    cfg.gdn_hk = static_cast<int32_t>(MetaI64(*f, "qwen4exp.ssm.group_count", 16));
    cfg.gdn_s = static_cast<int32_t>(MetaI64(*f, "qwen4exp.ssm.state_size", 128));
    cfg.gdn_tap = static_cast<int32_t>(MetaI64(*f, "qwen4exp.ssm.conv_kernel", 4));
    cfg.gdn_conv_dim = 2 * cfg.gdn_hk * cfg.gdn_s + cfg.gdn_hv * cfg.gdn_s;
    cfg.qsa_heads = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.head_count", 16));
    cfg.qsa_kv_heads = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.head_count_kv", 2));
    cfg.qsa_head_dim = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.key_length", 256));
    cfg.idx_heads = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.indexer.head_count", 4));
    cfg.idx_dim = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.indexer.key_length", 128));
    cfg.idx_block = 4;
    cfg.idx_top_k = static_cast<int32_t>(MetaI64(*f, "qwen4exp.attention.indexer.top_k", 2048));
    cfg.n_rot = 64;
    cfg.n_experts = static_cast<int32_t>(MetaI64(*f, "qwen4exp.expert_count", 256));
    cfg.top_k = static_cast<int32_t>(MetaI64(*f, "qwen4exp.expert_used_count", 8));
    cfg.inter = static_cast<int32_t>(MetaI64(*f, "qwen4exp.expert_feed_forward_length", 512));
    {
        const GgufValue* pv = f->Get("qwen4exp.ple.layers");
        cfg.ple_layer = (pv && pv->IsArray() && !pv->arr.empty())
                            ? static_cast<int32_t>(pv->arr[0].AsI64())
                            : static_cast<int32_t>(MetaI64(*f, "qwen4exp.ple.layers", 1));
    }
    // 16 gathered rows (2 n-gram lengths x 8 heads) of 128 elements each.
    cfg.ple_dim = cfg.hidden;
    cfg.ple_eos = static_cast<int32_t>(MetaI64(*f, "qwen4exp.ple.eos_token_id", 248044));
    cfg.ple_multipliers = MetaU64Array(*f, "qwen4exp.ple.layer_multipliers");
    cfg.ple_offsets = MetaU64Array(*f, "qwen4exp.ple.head_offsets");
    cfg.ple_vocab_sizes = MetaU64Array(*f, "qwen4exp.ple.head_vocab_sizes");
    if (cfg.ple_multipliers.size() < 3 || cfg.ple_offsets.size() < 16 ||
        cfg.ple_vocab_sizes.size() < 16) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 incomplete PLE metadata");
    }

    std::vector<bool> recurrent = MetaBoolArray(*f, "qwen4exp.attention.recurrent_layers");
    if (static_cast<int>(recurrent.size()) <= cfg.n_layers) recurrent.clear();

    Status st;
    st = UploadTensor(coll, "token_embd.weight", dev, &model->token_embd);
    if (!st.ok()) return st;
    st = UploadTensor(coll, "output.weight", dev, &model->output);
    if (!st.ok()) return st;
    st = UploadF32Vector(coll, "output_hc_norm.weight", dev, &model->output_hc_norm);
    if (!st.ok()) return st;
    st = UploadTensor(coll, "output_hc_down.weight", dev, &model->output_hc_down);
    if (!st.ok()) return st;
    st = UploadTensor(coll, "output_hc_up.weight", dev, &model->output_hc_up);
    if (!st.ok()) return st;

    const GgufTensorRef* ple_ref = coll.Tensor("per_layer_token_embd.weight");
    if (!ple_ref || !ple_ref->info) {
        return Status::Error(StatusCode::kNotFound, "Qwen4 missing shard2 PLE embedding tensor");
    }
    model->ple_embeddings = *ple_ref;

    // Host RoPE cos/sin table: angle = pos * theta^(-2*i/n_rot), i = 0..31.
    int max_pos = model->cfg.max_positions;
    int half_rot = cfg.n_rot / 2;
    std::vector<float> cos_tab(static_cast<size_t>(max_pos) * half_rot);
    std::vector<float> sin_tab(static_cast<size_t>(max_pos) * half_rot);
    double theta = 10000000.0;
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half_rot; ++i) {
            double angle = static_cast<double>(p) * std::pow(theta, -2.0 * i / cfg.n_rot);
            cos_tab[static_cast<size_t>(p) * half_rot + i] = static_cast<float>(std::cos(angle));
            sin_tab[static_cast<size_t>(p) * half_rot + i] = static_cast<float>(std::sin(angle));
        }
    }
    auto upload_tab = [&](std::vector<float>& tab,
                          std::unique_ptr<DeviceBuffer>* dst) -> Status {
        Status s;
        *dst = DeviceBuffer::Allocate(dev, tab.size() * sizeof(float), &s);
        if (!*dst) return s;
        return (*dst)->Upload(tab.data(), tab.size() * sizeof(float));
    };
    st = upload_tab(cos_tab, &model->rope_cos);
    if (!st.ok()) return st;
    st = upload_tab(sin_tab, &model->rope_sin);
    if (!st.ok()) return st;

    model->layers.resize(static_cast<size_t>(cfg.n_layers));
    size_t loaded_bytes = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        Q4Layer& lw = model->layers[static_cast<size_t>(l)];
        std::string p = "blk." + std::to_string(l) + ".";
        lw.is_qsa = recurrent.empty() ? ((l % 4) == 3) : !recurrent[static_cast<size_t>(l)];
        auto L = [&](const std::string& suffix, Q4Tensor* t) -> Status {
            Status s = UploadTensor(coll, p + suffix, dev, t);
            if (s.ok() && t->buf) loaded_bytes += t->buf->bytes();
            return s;
        };
        auto V = [&](const std::string& suffix, Q4Tensor* t) -> Status {
            Status s = UploadF32Vector(coll, p + suffix, dev, t);
            if (s.ok() && t->buf) loaded_bytes += t->buf->bytes();
            return s;
        };
        auto R = [&](const std::string& suffix, int64_t begin, int64_t count,
                     Q4Tensor* t) -> Status {
            Status s = UploadTensorRows(coll, p + suffix, begin, count, dev, t);
            if (s.ok() && t->buf) loaded_bytes += t->buf->bytes();
            return s;
        };

        // HC weights (two sub-streams share identical tensor shapes).
        if (!(st = V("hc_attn_norm.weight", &lw.hc_attn_norm)).ok()) return st;
        if (!(st = R("hc_attn_down_inject.weight", 0, cfg.hc_rank, &lw.hc_attn_down)).ok()) return st;
        if (!(st = R("hc_attn_down_inject.weight", cfg.hc_rank, cfg.hc, &lw.hc_attn_inject)).ok()) return st;
        if (!(st = L("hc_attn_up.weight", &lw.hc_attn_up)).ok()) return st;

        if (!(st = V("hc_ffn_norm.weight", &lw.hc_ffn_norm)).ok()) return st;
        if (!(st = R("hc_ffn_down_inject.weight", 0, cfg.hc_rank, &lw.hc_ffn_down)).ok()) return st;
        if (!(st = R("hc_ffn_down_inject.weight", cfg.hc_rank, cfg.hc, &lw.hc_ffn_inject)).ok()) return st;
        if (!(st = L("hc_ffn_up.weight", &lw.hc_ffn_up)).ok()) return st;

        // MoE weights.
        if (!(st = L("ffn_gate_inp.weight", &lw.router)).ok()) return st;
        if (!(st = V("ffn_gate_inp_shexp.weight", &lw.shared_logit_vec)).ok()) return st;
        if (!(st = L("ffn_gate_exps.weight", &lw.ffn_gate_exps)).ok()) return st;
        if (!(st = L("ffn_up_exps.weight", &lw.ffn_up_exps)).ok()) return st;
        if (!(st = L("ffn_down_exps.weight", &lw.ffn_down_exps)).ok()) return st;
        if (!(st = L("ffn_gate_shexp.weight", &lw.ffn_gate_shexp)).ok()) return st;
        if (!(st = L("ffn_up_shexp.weight", &lw.ffn_up_shexp)).ok()) return st;
        if (!(st = L("ffn_down_shexp.weight", &lw.ffn_down_shexp)).ok()) return st;

        if (lw.is_qsa) {
            if (!(st = L("attn_q.weight", &lw.attn_q)).ok()) return st;
            if (!(st = L("attn_k.weight", &lw.attn_k)).ok()) return st;
            if (!(st = L("attn_v.weight", &lw.attn_v)).ok()) return st;
            if (!(st = L("attn_output.weight", &lw.attn_output)).ok()) return st;
            if (!(st = V("attn_q_norm.weight", &lw.attn_q_norm)).ok()) return st;
            if (!(st = V("attn_k_norm.weight", &lw.attn_k_norm)).ok()) return st;
            if (!(st = L("indexer.q_proj.weight", &lw.idx_q_proj)).ok()) return st;
            if (!(st = L("indexer.k_proj.weight", &lw.idx_k_proj)).ok()) return st;
            if (!(st = V("indexer.q_norm.weight", &lw.idx_q_norm)).ok()) return st;
            if (!(st = V("indexer.k_norm.weight", &lw.idx_k_norm)).ok()) return st;
        } else {
            if (!(st = R("attn_qkv_gate.weight", 0, cfg.gdn_conv_dim, &lw.attn_qkv)).ok()) return st;
            if (!(st = R("attn_qkv_gate.weight", cfg.gdn_conv_dim,
                        cfg.gdn_hv * cfg.gdn_s, &lw.attn_gate)).ok()) return st;
            if (!(st = L("ssm_beta_alpha.weight", &lw.ssm_beta_alpha)).ok()) return st;
            // GGUF ssm_conv1d.weight is F32 [tap, conv_dim], index c*tap+k.
            if (!(st = L("ssm_conv1d.weight", &lw.ssm_conv1d)).ok()) return st;
            if (!(st = L("ssm_out.weight", &lw.ssm_out)).ok()) return st;
            if (!(st = V("ssm_a", &lw.ssm_a)).ok()) return st;
            if (!(st = V("ssm_dt.bias", &lw.ssm_dt_bias)).ok()) return st;
            if (!(st = V("ssm_norm.weight", &lw.ssm_norm)).ok()) return st;
        }

        if (l == cfg.ple_layer) {
            if (!(st = L("ple_key.weight", &lw.ple_key)).ok()) return st;
            if (!(st = L("ple_value.weight", &lw.ple_value)).ok()) return st;
            if (!(st = V("ple_norm_key.weight", &lw.ple_norm_key)).ok()) return st;
            if (!(st = V("ple_norm_query.weight", &lw.ple_norm_query)).ok()) return st;
            if (!(st = V("ple_norm_conv.weight", &lw.ple_norm_conv)).ok()) return st;
            // Raw F16, GGML-native flat index k + tap*c (ne0=tap fast).
            if (!(st = L("ple_conv1d.weight", &lw.ple_conv1d)).ok()) return st;
        }
        if (verbose && (l % 10 == 0)) {
            std::cout << "[qwen4] loaded layer " << l << "/" << cfg.n_layers << "\n";
        }
    }
    if (verbose) {
        std::cout << "[qwen4] total uploaded weights: " << (loaded_bytes >> 20) << " MiB\n";
    }
    *out = std::move(model);
    return Status::Ok();
}

}  // namespace

// Defined in qwen4_exec.cpp
core::Result<std::unique_ptr<Qwen4Executor>> CreateQwen4Executor(
    const Qwen4Model& model, const AceDeviceRef& dev, int max_tokens,
    int max_seqs, int max_blocks_per_seq, int kv_block_size,
    const Qwen4KvCache& kv);

Status LoadQwen4Runtime(const std::string& path, const AceDeviceRef& dev,
                        std::unique_ptr<Qwen4Model>* model, bool verbose) {
    return LoadQwen4Weights(path, dev, model, verbose);
}

}  // namespace agserve::runtime
