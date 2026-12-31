#include "qwen4.h"

#include <ace.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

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

// Per-device VRAM budget tracker. Budgets come from Qwen4Placement (CLI/API),
// or from AGERVE_VRAM_BUDGET_MIB per device index (e.g. "0:6144,1:5600").
class VramBudget {
public:
    static VramBudget& Instance() {
        static VramBudget inst;
        return inst;
    }
    void Set(const std::vector<size_t>& mib_per_device) {
        limits_ = mib_per_device;
        used_.assign(limits_.size(), 0);
        if (limits_.empty()) {
            const char* env = std::getenv("AGERVE_VRAM_BUDGET_MIB");
            if (env && *env) ParseEnv(env);
        }
    }
    // Reserves `bytes` on `dev_idx`; returns false when the budget is exceeded,
    // in which case the caller must keep the tensor host-resident.
    bool TryReserve(int dev_idx, size_t bytes) {
        if (dev_idx < 0 || static_cast<size_t>(dev_idx) >= limits_.size()) return true;
        size_t cap = limits_[static_cast<size_t>(dev_idx)] * 1024ull * 1024ull;
        if (cap == 0) return true;
        if (used_[static_cast<size_t>(dev_idx)] + bytes > cap) return false;
        used_[static_cast<size_t>(dev_idx)] += bytes;
        return true;
    }
    size_t used(int dev_idx) const {
        if (dev_idx < 0 || static_cast<size_t>(dev_idx) >= used_.size()) return 0;
        return used_[static_cast<size_t>(dev_idx)];
    }
    size_t UsedMib(int dev_idx) const { return used(dev_idx) >> 20; }
    size_t LimitMib(int dev_idx) const {
        if (dev_idx < 0 || static_cast<size_t>(dev_idx) >= limits_.size()) return 0;
        return limits_[static_cast<size_t>(dev_idx)];
    }

private:
    void ParseEnv(const char* env) {
        std::string spec(env);
        size_t start = 0;
        while (start <= spec.size()) {
            size_t comma = spec.find(',', start);
            std::string tok = spec.substr(start, comma == std::string::npos
                                                 ? std::string::npos : comma - start);
            size_t colon = tok.find(':');
            if (colon != std::string::npos && colon + 1 < tok.size()) {
                int idx = std::atoi(tok.substr(0, colon).c_str());
                size_t mib = static_cast<size_t>(std::strtoull(tok.c_str() + colon + 1, nullptr, 10));
                if (static_cast<size_t>(idx) + 1 > limits_.size()) limits_.resize(idx + 1, 0);
                limits_[static_cast<size_t>(idx)] = mib;
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        used_.assign(limits_.size(), 0);
    }

    std::vector<size_t> limits_;
    std::vector<size_t> used_;
};

// True when `bytes` may be uploaded to device `dev_idx` under its VRAM budget.
bool FitsVram(size_t bytes, int dev_idx) {
    return VramBudget::Instance().TryReserve(dev_idx, bytes);
}

// Load a raw GGUF tensor into a device buffer without changing its quantization.
Status UploadTensor(const GgufCollection& coll, const std::string& name,
                    const AceDeviceRef& dev, int dev_idx, Q4Tensor* out) {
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
    if (!FitsVram(bytes, dev_idx)) {
        out->host = coll.Data(*ref);
        out->host_bytes = bytes;
        out->format = fmt;
        out->ggml_type = ref->info->type;
        out->rows = ref->info->dims.size() >= 2 ? static_cast<int64_t>(ref->info->dims[1]) : 1;
        out->cols = static_cast<int64_t>(ref->info->dims[0]);
        out->device = dev_idx;
        return Status::Ok();
    }
    Status st;
    out->buf = DeviceBuffer::Allocate(dev, bytes, &st);
    if (!out->buf) return st;
    st = out->buf->Upload(coll.Data(*ref), bytes);
    if (!st.ok()) return st;
    out->format = fmt;
    out->ggml_type = ref->info->type;
    out->rows = ref->info->dims.size() >= 2 ? static_cast<int64_t>(ref->info->dims[1]) : 1;
    out->cols = static_cast<int64_t>(ref->info->dims[0]);
    out->device = dev_idx;
    return Status::Ok();
}

// Upload a contiguous row range [row_begin, row_begin+row_count) of a 2D tensor.
Status UploadTensorRows(const GgufCollection& coll, const std::string& name,
                        int64_t row_begin, int64_t row_count,
                        const AceDeviceRef& dev, int dev_idx, Q4Tensor* out) {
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
    const uint8_t* src = coll.Data(*ref) + static_cast<size_t>(row_begin) * row_bytes;
    if (!FitsVram(bytes, dev_idx)) {
        out->host = src;
        out->host_bytes = bytes;
        out->format = fmt;
        out->ggml_type = ref->info->type;
        out->rows = row_count;
        out->cols = static_cast<int64_t>(ref->info->dims[0]);
        out->device = dev_idx;
        return Status::Ok();
    }
    Status st;
    out->buf = DeviceBuffer::Allocate(dev, bytes, &st);
    if (!out->buf) return st;
    st = out->buf->Upload(src, bytes);
    if (!st.ok()) return st;
    out->format = fmt;
    out->ggml_type = ref->info->type;
    out->rows = row_count;
    out->cols = static_cast<int64_t>(ref->info->dims[0]);
    out->device = dev_idx;
    return Status::Ok();
}

// Gather arbitrary expert row blocks from a quantized GGUF tensor (2D [K, rows]
// or 3D [K, inter, n_experts]) into one contiguous device buffer (physical
// slot i <- expert_ids[i]).
Status UploadExpertRows(const GgufCollection& coll, const std::string& name,
                        const std::vector<int32_t>& expert_ids, int32_t rows_per_expert,
                        const AceDeviceRef& dev, int dev_idx, Q4Tensor* out,
                        Qwen4Model* model) {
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
    // Expert count: total rows below the K dim divided by rows per expert.
    // The fused tensors are 3D [K, inter, n_experts]; 2D [K, rows] also works.
    int64_t total_rows = 1;
    for (size_t di = 1; di < ref->info->dims.size(); ++di) {
        total_rows *= static_cast<int64_t>(ref->info->dims[di]);
    }
    int64_t total_experts = total_rows / rows_per_expert;
    size_t block_bytes = static_cast<size_t>(rows_per_expert) * row_bytes;
    size_t bytes = expert_ids.size() * block_bytes;
    const uint8_t* src = coll.Data(*ref);
    for (size_t i = 0; i < expert_ids.size(); ++i) {
        int32_t e = expert_ids[i];
        if (e < 0 || e >= total_experts) {
            return Status::Error(StatusCode::kInvalidArgument, "Qwen4 expert id out of range");
        }
    }
    // Expert blocks are contiguous in the GGUF file, so a contiguous id range
    // can stay host-resident and point straight at the mmap without copying.
    bool contiguous = !expert_ids.empty();
    for (size_t i = 1; i < expert_ids.size() && contiguous; ++i) {
        if (expert_ids[i] != expert_ids[i - 1] + 1) contiguous = false;
    }
    if (!FitsVram(bytes, dev_idx)) {
        if (contiguous) {
            out->host = src + static_cast<size_t>(expert_ids.front()) * block_bytes;
            out->host_bytes = bytes;
        } else {
            std::vector<uint8_t> packed(bytes);
            for (size_t i = 0; i < expert_ids.size(); ++i) {
                std::memcpy(packed.data() + i * block_bytes,
                            src + static_cast<size_t>(expert_ids[i]) * block_bytes, block_bytes);
            }
            out->host = packed.data();
            out->host_bytes = bytes;
            model->host_expert_blobs.push_back(std::move(packed));
        }
        out->format = fmt;
        out->ggml_type = ref->info->type;
        out->rows = static_cast<int64_t>(expert_ids.size()) * rows_per_expert;
        out->cols = static_cast<int64_t>(ref->info->dims[0]);
        out->device = dev_idx;
        return Status::Ok();
    }
    std::vector<uint8_t> host(bytes);
    for (size_t i = 0; i < expert_ids.size(); ++i) {
        std::memcpy(host.data() + i * block_bytes,
                    src + static_cast<size_t>(expert_ids[i]) * block_bytes, block_bytes);
    }
    Status st;
    out->buf = DeviceBuffer::Allocate(dev, bytes, &st);
    if (!out->buf) return st;
    st = out->buf->Upload(host.data(), bytes);
    if (!st.ok()) return st;
    out->format = fmt;
    out->ggml_type = ref->info->type;
    out->rows = static_cast<int64_t>(expert_ids.size()) * rows_per_expert;
    out->cols = static_cast<int64_t>(ref->info->dims[0]);
    out->device = dev_idx;
    return Status::Ok();
}

Status UploadF32Vector(const GgufCollection& coll, const std::string& name,
                       const AceDeviceRef& dev, int dev_idx, Q4Tensor* out) {
    const GgufTensorRef* ref = coll.Tensor(name);
    if (!ref || !ref->info) {
        return Status::Error(StatusCode::kNotFound, "Qwen4 missing tensor: " + name);
    }
    if (ref->info->type != 0) {
        return Status::Error(StatusCode::kUnsupported, "Qwen4 expected F32: " + name);
    }
    size_t bytes = coll.Bytes(*ref);
    if (!FitsVram(bytes, dev_idx)) {
        out->host = coll.Data(*ref);
        out->host_bytes = bytes;
        out->format = core::QuantFormat::kF32;
        out->ggml_type = 0;
        out->rows = static_cast<int64_t>(ref->info->n_elements);
        out->cols = 1;
        out->device = dev_idx;
        return Status::Ok();
    }
    Status st;
    out->buf = DeviceBuffer::Allocate(dev, bytes, &st);
    if (!out->buf) return st;
    st = out->buf->Upload(coll.Data(*ref), bytes);
    if (!st.ok()) return st;
    out->format = core::QuantFormat::kF32;
    out->ggml_type = 0;
    out->rows = static_cast<int64_t>(ref->info->n_elements);
    out->cols = 1;
    out->device = dev_idx;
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
    std::vector<const AceDeviceRef*> devs(static_cast<size_t>(std::max(0, n_qsa_layers)), &dev);
    return Init(devs, kv_heads, head_dim, block_size, num_blocks);
}

Status Qwen4KvCache::Init(const std::vector<const AceDeviceRef*>& layer_devs, int kv_heads,
                          int head_dim, int block_size, int num_blocks) {
    if (layer_devs.empty() || block_size <= 0 || (block_size % 4) != 0 || num_blocks <= 0) {
        return Status::Error(StatusCode::kInvalidArgument, "invalid Qwen4 KV geometry");
    }
    block_size_ = block_size;
    num_blocks_ = num_blocks;
    layers_.clear();
    free_blocks_.clear();
    size_t bytes = static_cast<size_t>(num_blocks) * kv_heads * block_size * head_dim *
                   sizeof(uint16_t);
    for (const AceDeviceRef* dev : layer_devs) {
        if (!dev) return Status::Error(StatusCode::kInvalidArgument, "null Qwen4 KV device");
        Status st;
        auto k = DeviceBuffer::Allocate(*dev, bytes, &st);
        if (!k) return st;
        st = k->Zero();
        if (!st.ok()) return st;
        auto v = DeviceBuffer::Allocate(*dev, bytes, &st);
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

// Reads an STRP v1 ranked (layer, expert) profile and builds the per-layer hot
// expert order (descending routing frequency) plus the physical-slot permutation
// used by the MoE router: hot experts occupy slots [0, n_hot), cold [n_hot, E).
Status LoadExpertHotOrder(const std::string& path, int n_layers, int n_experts,
                          int n_hot, std::vector<std::vector<int32_t>>* hot_order,
                          std::vector<std::vector<int32_t>>* perm) {
    n_hot = std::max(0, std::min(n_hot, n_experts));
    hot_order->assign(static_cast<size_t>(n_layers), {});
    perm->assign(static_cast<size_t>(n_layers), std::vector<int32_t>(static_cast<size_t>(n_experts), 0));
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_experts; ++e) (*perm)[static_cast<size_t>(l)][static_cast<size_t>(e)] = e;
        for (int e = 0; e < n_hot; ++e) (*hot_order)[static_cast<size_t>(l)].push_back(e);
    }
    if (path.empty()) return Status::Ok();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return Status::Error(StatusCode::kNotFound, "cannot open expert profile: " + path);
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::fread(hdr, 4, 5, f) == 5 &&
              std::memcmp(magic, "STRP", 4) == 0 && hdr[0] == 1 &&
              static_cast<int>(hdr[1]) == n_layers && static_cast<int>(hdr[2]) == n_experts;
    if (!ok) {
        std::fclose(f);
        return Status::Error(StatusCode::kInvalidArgument, "invalid STRP v1 expert profile: " + path);
    }
    uint32_t n_ranked = hdr[4];
    std::vector<uint16_t> raw(static_cast<size_t>(n_ranked) * 2);
    if (n_ranked > 0 && std::fread(raw.data(), 2, raw.size(), f) != raw.size()) {
        std::fclose(f);
        return Status::Error(StatusCode::kInvalidArgument, "truncated STRP expert profile");
    }
    std::fclose(f);
    std::vector<std::vector<bool>> seen(static_cast<size_t>(n_layers),
                                        std::vector<bool>(static_cast<size_t>(n_experts), false));
    for (uint32_t i = 0; i < n_ranked; ++i) {
        int l = static_cast<int>(raw[static_cast<size_t>(i) * 2]);
        int e = static_cast<int>(raw[static_cast<size_t>(i) * 2 + 1]);
        if (l < 0 || l >= n_layers || e < 0 || e >= n_experts) continue;
        auto& ho = (*hot_order)[static_cast<size_t>(l)];
        if (static_cast<int>(ho.size()) >= n_hot) continue;
        if (seen[static_cast<size_t>(l)][static_cast<size_t>(e)]) continue;
        seen[static_cast<size_t>(l)][static_cast<size_t>(e)] = true;
        ho.push_back(e);
    }
    for (int l = 0; l < n_layers; ++l) {
        auto& ho = (*hot_order)[static_cast<size_t>(l)];
        auto& pm = (*perm)[static_cast<size_t>(l)];
        std::fill(pm.begin(), pm.end(), -1);
        int slot = 0;
        for (int e : ho) pm[static_cast<size_t>(e)] = slot++;
        for (int e = 0; e < n_experts; ++e) {
            if (pm[static_cast<size_t>(e)] < 0) pm[static_cast<size_t>(e)] = slot++;
        }
    }
    return Status::Ok();
}

Status LoadQwen4Weights(const std::string& path, const Qwen4Placement& place,
                        std::unique_ptr<Qwen4Model>* out, bool verbose) {
    if (place.devices.empty()) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 requires at least one device");
    }
    if (place.mode == Qwen4Placement::Mode::kHotCold && place.devices.size() < 2) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "hot/cold expert placement requires two devices");
    }
    VramBudget::Instance().Set(place.vram_budget_mib);
    const AceDeviceRef& dev = *place.devices[0];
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
    st = UploadTensor(coll, "token_embd.weight", dev, 0, &model->token_embd);
    if (!st.ok()) return st;
    st = UploadTensor(coll, "output.weight", dev, 0, &model->output);
    if (!st.ok()) return st;
    st = UploadF32Vector(coll, "output_hc_norm.weight", dev, 0, &model->output_hc_norm);
    if (!st.ok()) return st;
    st = UploadTensor(coll, "output_hc_down.weight", dev, 0, &model->output_hc_down);
    if (!st.ok()) return st;
    st = UploadTensor(coll, "output_hc_up.weight", dev, 0, &model->output_hc_up);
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

    const bool hot_cold = place.mode == Qwen4Placement::Mode::kHotCold;
    const int n_hot = hot_cold ? std::max(1, std::min(place.hot_experts, cfg.n_experts - 1))
                               : cfg.n_experts;
    std::vector<std::vector<int32_t>> hot_order, perm_host;
    if (hot_cold) {
        st = LoadExpertHotOrder(place.expert_profile, cfg.n_layers, cfg.n_experts, n_hot,
                                &hot_order, &perm_host);
        if (!st.ok()) return st;
        model->expert_perm.resize(static_cast<size_t>(cfg.n_layers));
        for (int l = 0; l < cfg.n_layers; ++l) {
            Status s;
            model->expert_perm[static_cast<size_t>(l)] =
                DeviceBuffer::Allocate(dev, perm_host[static_cast<size_t>(l)].size() * sizeof(int32_t), &s);
            if (!model->expert_perm[static_cast<size_t>(l)]) return s;
            s = model->expert_perm[static_cast<size_t>(l)]->Upload(
                perm_host[static_cast<size_t>(l)].data(),
                perm_host[static_cast<size_t>(l)].size() * sizeof(int32_t));
            if (!s.ok()) return s;
        }
    }

    // Optional layer subset (tight VRAM budgets): layers outside the range are
    // left unloaded and must not be executed.
    int lay_begin = place.layer_begin;
    int lay_count = place.layer_count;
    if (lay_count <= 0 || lay_begin + lay_count > cfg.n_layers) {
        lay_begin = 0;
        lay_count = cfg.n_layers;
    }
    if (lay_begin < 0) lay_begin = 0;
    if (lay_count <= 0) {
        return Status::Error(StatusCode::kInvalidArgument, "Qwen4 empty layer subset");
    }
    model->layer_begin = lay_begin;
    model->layer_end = lay_begin + lay_count;
    model->layers.resize(static_cast<size_t>(cfg.n_layers));
    size_t loaded_bytes = 0;
    size_t host_bytes = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        // Classify every layer, loaded or not, so the executor's QSA/GDN
        // ordinals and KV cache sizing match a full-model run.
        model->layers[static_cast<size_t>(l)].is_qsa =
            recurrent.empty() ? ((l % 4) == 3) : !recurrent[static_cast<size_t>(l)];
        if (l < lay_begin || l >= lay_begin + lay_count) continue;
        Q4Layer& lw = model->layers[static_cast<size_t>(l)];
        std::string p = "blk." + std::to_string(l) + ".";
        auto L = [&](const std::string& suffix, Q4Tensor* t) -> Status {
            Status s = UploadTensor(coll, p + suffix, dev, 0, t);
            if (s.ok()) {
                if (t->buf) loaded_bytes += t->buf->bytes();
                else host_bytes += t->host_bytes;
            }
            return s;
        };
        auto V = [&](const std::string& suffix, Q4Tensor* t) -> Status {
            Status s = UploadF32Vector(coll, p + suffix, dev, 0, t);
            if (s.ok()) {
                if (t->buf) loaded_bytes += t->buf->bytes();
                else host_bytes += t->host_bytes;
            }
            return s;
        };
        auto R = [&](const std::string& suffix, int64_t begin, int64_t count,
                     Q4Tensor* t) -> Status {
            Status s = UploadTensorRows(coll, p + suffix, begin, count, dev, 0, t);
            if (s.ok()) {
                if (t->buf) loaded_bytes += t->buf->bytes();
                else host_bytes += t->host_bytes;
            }
            return s;
        };
        auto E = [&](const std::string& suffix, const std::vector<int32_t>& ids,
                     int32_t rows_per_expert, int dev_idx, Q4Tensor* t) -> Status {
            Status s = UploadExpertRows(coll, p + suffix, ids, rows_per_expert,
                                        *place.devices[static_cast<size_t>(dev_idx)], dev_idx,
                                        t, model.get());
            if (s.ok()) {
                if (t->buf) loaded_bytes += t->buf->bytes();
                else host_bytes += t->host_bytes;
            }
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

        // MoE weights (hot experts on CUDA main device, cold on HIP in hot/cold mode).
        if (!(st = L("ffn_gate_inp.weight", &lw.router)).ok()) return st;
        if (!(st = V("ffn_gate_inp_shexp.weight", &lw.shared_logit_vec)).ok()) return st;
        if (hot_cold) {
            const auto& ho = hot_order[static_cast<size_t>(l)];
            std::vector<int32_t> cold_ids;
            for (int e = 0; e < cfg.n_experts; ++e) {
                bool is_hot = false;
                for (int h : ho) if (h == e) { is_hot = true; break; }
                if (!is_hot) cold_ids.push_back(e);
            }
            Q4ExpertSlice hot, cold;
            hot.device = 0;
            hot.expert_begin = 0;
            hot.expert_end = n_hot;
            hot.expert_shift = 0;
            cold.device = 1;
            cold.expert_begin = n_hot;
            cold.expert_end = cfg.n_experts;
            cold.expert_shift = n_hot;
            if (!(st = E("ffn_gate_exps.weight", ho, cfg.inter, 0, &hot.gate)).ok()) return st;
            if (!(st = E("ffn_up_exps.weight", ho, cfg.inter, 0, &hot.up)).ok()) return st;
            if (!(st = E("ffn_down_exps.weight", ho, cfg.hidden, 0, &hot.down)).ok()) return st;
            if (!(st = E("ffn_gate_exps.weight", cold_ids, cfg.inter, 1, &cold.gate)).ok()) return st;
            if (!(st = E("ffn_up_exps.weight", cold_ids, cfg.inter, 1, &cold.up)).ok()) return st;
            if (!(st = E("ffn_down_exps.weight", cold_ids, cfg.hidden, 1, &cold.down)).ok()) return st;
            lw.expert_slices.push_back(std::move(hot));
            lw.expert_slices.push_back(std::move(cold));
        } else {
            Q4ExpertSlice all;
            all.device = 0;
            all.expert_begin = 0;
            all.expert_end = cfg.n_experts;
            all.expert_shift = 0;
            if (!(st = L("ffn_gate_exps.weight", &all.gate)).ok()) return st;
            if (!(st = L("ffn_up_exps.weight", &all.up)).ok()) return st;
            if (!(st = L("ffn_down_exps.weight", &all.down)).ok()) return st;
            lw.expert_slices.push_back(std::move(all));
        }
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
    // MTP draft block (GGUF blk.<n_layers>.* + blk.<n_layers>.nextn.*). Only
    // single-device placement is supported; hot/cold leaves MTP disabled.
    if (!hot_cold && lay_begin == 0 && lay_count == cfg.n_layers) {
        const std::string mp = "blk." + std::to_string(cfg.n_layers) + ".";
        const GgufTensorRef* mtp_probe = coll.Tensor(mp + "attn_q.weight");
        const GgufTensorRef* eh = coll.Tensor(mp + "nextn.eh_proj.weight");
        if (mtp_probe && mtp_probe->info && eh && eh->info) {
            model->layers.resize(static_cast<size_t>(cfg.n_layers) + 1);
            Q4Layer& lw = model->layers[static_cast<size_t>(cfg.n_layers)];
            lw.is_qsa = true;
            auto L = [&](const std::string& suffix, Q4Tensor* t) -> Status {
                Status s = UploadTensor(coll, mp + suffix, dev, 0, t);
                if (s.ok()) {
                    if (t->buf) loaded_bytes += t->buf->bytes();
                    else host_bytes += t->host_bytes;
                }
                return s;
            };
            auto V = [&](const std::string& suffix, Q4Tensor* t) -> Status {
                Status s = UploadF32Vector(coll, mp + suffix, dev, 0, t);
                if (s.ok()) {
                    if (t->buf) loaded_bytes += t->buf->bytes();
                    else host_bytes += t->host_bytes;
                }
                return s;
            };
            auto R = [&](const std::string& suffix, int64_t begin, int64_t count,
                         Q4Tensor* t) -> Status {
                Status s = UploadTensorRows(coll, mp + suffix, begin, count, dev, 0, t);
                if (s.ok()) {
                    if (t->buf) loaded_bytes += t->buf->bytes();
                    else host_bytes += t->host_bytes;
                }
                return s;
            };
            if (!(st = V("hc_attn_norm.weight", &lw.hc_attn_norm)).ok()) return st;
            if (!(st = R("hc_attn_down_inject.weight", 0, cfg.hc_rank, &lw.hc_attn_down)).ok()) return st;
            if (!(st = R("hc_attn_down_inject.weight", cfg.hc_rank, cfg.hc, &lw.hc_attn_inject)).ok()) return st;
            if (!(st = L("hc_attn_up.weight", &lw.hc_attn_up)).ok()) return st;
            if (!(st = V("hc_ffn_norm.weight", &lw.hc_ffn_norm)).ok()) return st;
            if (!(st = R("hc_ffn_down_inject.weight", 0, cfg.hc_rank, &lw.hc_ffn_down)).ok()) return st;
            if (!(st = R("hc_ffn_down_inject.weight", cfg.hc_rank, cfg.hc, &lw.hc_ffn_inject)).ok()) return st;
            if (!(st = L("hc_ffn_up.weight", &lw.hc_ffn_up)).ok()) return st;
            if (!(st = L("ffn_gate_inp.weight", &lw.router)).ok()) return st;
            if (!(st = V("ffn_gate_inp_shexp.weight", &lw.shared_logit_vec)).ok()) return st;
            {
                Q4ExpertSlice all;
                all.device = 0;
                all.expert_begin = 0;
                all.expert_end = cfg.n_experts;
                all.expert_shift = 0;
                if (!(st = L("ffn_gate_exps.weight", &all.gate)).ok()) return st;
                if (!(st = L("ffn_up_exps.weight", &all.up)).ok()) return st;
                if (!(st = L("ffn_down_exps.weight", &all.down)).ok()) return st;
                lw.expert_slices.push_back(std::move(all));
            }
            if (!(st = L("ffn_gate_shexp.weight", &lw.ffn_gate_shexp)).ok()) return st;
            if (!(st = L("ffn_up_shexp.weight", &lw.ffn_up_shexp)).ok()) return st;
            if (!(st = L("ffn_down_shexp.weight", &lw.ffn_down_shexp)).ok()) return st;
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
            if (!(st = V("nextn.enorm.weight", &model->mtp_enorm)).ok()) return st;
            if (!(st = V("nextn.hnorm.weight", &model->mtp_hnorm)).ok()) return st;
            if (!(st = V("nextn.hc_head_norm.weight", &model->mtp_hc_head_norm)).ok()) return st;
            if (!(st = L("nextn.hc_head_down.weight", &model->mtp_hc_head_down)).ok()) return st;
            if (!(st = L("nextn.hc_head_up.weight", &model->mtp_hc_head_up)).ok()) return st;
            // Split nextn.eh_proj [K=2*hidden, N=hidden] into fc_embedding
            // (first half of each row's blocks) and fc_hidden (second half).
            core::QuantFormat eh_fmt;
            if (!GgmlTypeToQuant(eh->info->type, &eh_fmt)) {
                return Status::Error(StatusCode::kUnsupported, "Qwen4 unsupported eh_proj type");
            }
            size_t eh_row = 0;
            if (!GgmlTypeRowBytes(eh->info->type, eh->info->dims[0], &eh_row) ||
                (eh_row % 2) != 0) {
                return Status::Error(StatusCode::kInvalidArgument, "Qwen4 invalid eh_proj shape");
            }
            const int64_t eh_n = static_cast<int64_t>(eh->info->dims[1]);
            const int64_t eh_k = static_cast<int64_t>(eh->info->dims[0]);
            const size_t half = eh_row / 2;
            const uint8_t* esrc = coll.Data(*eh);
            std::vector<uint8_t> emb_host(static_cast<size_t>(eh_n) * half);
            std::vector<uint8_t> hid_host(static_cast<size_t>(eh_n) * half);
            for (int64_t r = 0; r < eh_n; ++r) {
                std::memcpy(emb_host.data() + static_cast<size_t>(r) * half,
                            esrc + static_cast<size_t>(r) * eh_row, half);
                std::memcpy(hid_host.data() + static_cast<size_t>(r) * half,
                            esrc + static_cast<size_t>(r) * eh_row + half, half);
            }
            auto upload_split = [&](const std::vector<uint8_t>& host, Q4Tensor* t) -> Status {
                t->buf = DeviceBuffer::Allocate(dev, host.size(), &st);
                if (!t->buf) return st;
                st = t->buf->Upload(host.data(), host.size());
                if (!st.ok()) return st;
                t->format = eh_fmt;
                t->ggml_type = eh->info->type;
                t->rows = eh_n;
                t->cols = eh_k / 2;
                t->device = 0;
                loaded_bytes += host.size();
                return Status::Ok();
            };
            if (!(st = upload_split(emb_host, &model->mtp_fc_emb)).ok()) return st;
            if (!(st = upload_split(hid_host, &model->mtp_fc_hid)).ok()) return st;
            model->has_mtp = true;
            if (verbose) std::cout << "[qwen4] MTP draft block loaded (blk." << cfg.n_layers << ")\n";
        }
    }
    if (verbose) {
        std::cout << "[qwen4] uploaded weights: " << (loaded_bytes >> 20) << " MiB, "
                  << "host-resident: " << (host_bytes >> 20) << " MiB"
                  << ", layers [" << lay_begin << ", " << (lay_begin + lay_count) << ") of "
                  << cfg.n_layers << "\n";
        for (size_t d = 0; d < place.devices.size(); ++d) {
            std::cout << "[qwen4] device " << d << " (" << place.devices[d]->name << ") budget "
                      << VramBudget::Instance().UsedMib(static_cast<int>(d)) << " MiB\n";
        }
    }
    *out = std::move(model);
    return Status::Ok();
}

}  // namespace

Status LoadQwen4Runtime(const std::string& path, const Qwen4Placement& place,
                        std::unique_ptr<Qwen4Model>* model, bool verbose) {
    return LoadQwen4Weights(path, place, model, verbose);
}

Status LoadQwen4Runtime(const std::string& path, const AceDeviceRef& dev,
                        std::unique_ptr<Qwen4Model>* model, bool verbose) {
    Qwen4Placement place;
    place.devices.push_back(&dev);
    return LoadQwen4Weights(path, place, model, verbose);
}

}  // namespace agserve::runtime
