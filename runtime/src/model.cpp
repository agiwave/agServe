#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

#include "gguf.h"

namespace agserve::runtime {

namespace {

using core::Status;
using core::StatusCode;

struct ShardSpec {
    int device = 0;
    int64_t row_begin = 0;
    int64_t rows = 0;
};

std::vector<ShardSpec> FullSpec(int device, int64_t rows) {
    return {ShardSpec{device, 0, rows}};
}

std::vector<ShardSpec> ReplicatedSpecs(int ndev, int64_t rows) {
    std::vector<ShardSpec> specs;
    specs.reserve(static_cast<size_t>(ndev));
    for (int d = 0; d < ndev; ++d) specs.push_back(ShardSpec{d, 0, rows});
    return specs;
}

// Split `rows` into ndev contiguous contiguous ranges. If `unit` > 1 the split
// is performed in units of `unit` rows (e.g. one attention head = head_dim rows).
std::vector<ShardSpec> SplitSpecs(int ndev, int64_t rows, int64_t unit = 1) {
    std::vector<ShardSpec> specs;
    int64_t total_units = rows / unit;
    int64_t base = total_units / ndev;
    int64_t rem = total_units % ndev;
    int64_t begin = 0;
    for (int d = 0; d < ndev; ++d) {
        int64_t units = base + (d < rem ? 1 : 0);
        specs.push_back(ShardSpec{d, begin, units * unit});
        begin += units * unit;
    }
    return specs;
}

Status GetKvU32(const GgufFile& file, const std::string& key, int64_t* out, bool required,
                int64_t fallback) {
    const GgufValue* v = file.Get(key);
    if (!v) {
        if (required) {
            return Status::Error(StatusCode::kInvalidArgument, "GGUF missing key: " + key);
        }
        *out = fallback;
        return Status::Ok();
    }
    *out = v->AsI64();
    return Status::Ok();
}

Status GetKvF32(const GgufFile& file, const std::string& key, float* out, float fallback) {
    const GgufValue* v = file.Get(key);
    *out = v ? v->AsF32() : fallback;
    return Status::Ok();
}

}  // namespace

PlacementMode ParsePlacementMode(const std::string& s, bool* ok) {
    *ok = true;
    if (s == "single" || s == "auto" || s.empty()) return PlacementMode::kSingle;
    if (s == "layer" || s == "pipeline" || s == "layer_pipeline") {
        return PlacementMode::kLayerPipeline;
    }
    if (s == "tensor" || s == "shard" || s == "tensor_shard") {
        return PlacementMode::kTensorShard;
    }
    *ok = false;
    return PlacementMode::kSingle;
}

const ShardBuffer* Model::ShardOn(const TensorWeight& t, int device) const {
    for (const auto& s : t.shards) {
        if (s.device == device) return &s;
    }
    return nullptr;
}

const ShardBuffer* Model::BiasOn(const BiasWeight& b, int device) const {
    for (const auto& s : b.shards) {
        if (s.device == device) return &s;
    }
    return nullptr;
}

core::Result<std::unique_ptr<Model>> Model::Load(
    const std::string& path, const std::vector<const AceDeviceRef*>& devices,
    PlacementMode placement, int32_t requested_context, bool verbose) {
    if (devices.empty()) {
        return Status::Error(StatusCode::kInvalidArgument, "no compute devices selected");
    }
    auto gguf_result = GgufFile::Open(path);
    if (!gguf_result.ok()) return gguf_result.status();
    std::unique_ptr<GgufFile> file = std::move(gguf_result.value());

    auto model = std::unique_ptr<Model>(new Model());
    ModelConfig& cfg = model->config;

    const GgufValue* arch_v = file->Get("general.architecture");
    if (!arch_v) {
        return Status::Error(StatusCode::kInvalidArgument, "GGUF missing general.architecture");
    }
    cfg.arch = arch_v->AsStr();
    if (cfg.arch != "qwen2" && cfg.arch != "llama" && cfg.arch != "mistral") {
        return Status::Error(StatusCode::kUnsupported,
                             "unsupported model architecture: " + cfg.arch);
    }

    int64_t val = 0;
    AGSERVE_RETURN_IF_ERROR(GetKvU32(*file, cfg.arch + ".block_count", &val, true, 0));
    cfg.n_layers = static_cast<int32_t>(val);
    AGSERVE_RETURN_IF_ERROR(GetKvU32(*file, cfg.arch + ".embedding_length", &val, true, 0));
    cfg.hidden_size = static_cast<int32_t>(val);
    AGSERVE_RETURN_IF_ERROR(GetKvU32(*file, cfg.arch + ".feed_forward_length", &val, true, 0));
    cfg.intermediate_size = static_cast<int32_t>(val);
    AGSERVE_RETURN_IF_ERROR(GetKvU32(*file, cfg.arch + ".attention.head_count", &val, true, 0));
    cfg.n_heads = static_cast<int32_t>(val);
    AGSERVE_RETURN_IF_ERROR(
        GetKvU32(*file, cfg.arch + ".attention.head_count_kv", &val, false, cfg.n_heads));
    cfg.n_kv_heads = static_cast<int32_t>(val);
    AGSERVE_RETURN_IF_ERROR(GetKvU32(*file, cfg.arch + ".attention.key_length", &val, false, 0));
    cfg.head_dim = val > 0 ? static_cast<int32_t>(val) : cfg.hidden_size / cfg.n_heads;
    if (cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 || cfg.head_dim <= 0 ||
        cfg.n_heads % cfg.n_kv_heads != 0) {
        return Status::Error(StatusCode::kInvalidArgument, "invalid attention head configuration");
    }
    AGSERVE_RETURN_IF_ERROR(
        GetKvU32(*file, cfg.arch + ".context_length", &val, false, 4096));
    cfg.context_length = static_cast<int32_t>(val);
    AGSERVE_RETURN_IF_ERROR(GetKvF32(*file, cfg.arch + ".attention.layer_norm_rms_epsilon",
                                     &cfg.rms_eps, 1e-5f));
    AGSERVE_RETURN_IF_ERROR(
        GetKvF32(*file, cfg.arch + ".rope.freq_base", &cfg.rope_freq_base, 10000.0f));
    cfg.rope_mode = (cfg.arch == "qwen2") ? 1 : 0;

    // Tokenizer
    AGSERVE_RETURN_IF_ERROR(Tokenizer::FromGguf(*file, &model->tokenizer));

    const GgufTensorInfo* emb_info = file->Tensor("token_embd.weight");
    if (!emb_info || emb_info->dims.size() != 2) {
        return Status::Error(StatusCode::kInvalidArgument, "GGUF missing token_embd.weight");
    }
    if (static_cast<int64_t>(emb_info->dims[0]) != cfg.hidden_size) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "token_embd weight dim mismatch with hidden_size");
    }
    cfg.vocab_size = static_cast<int32_t>(emb_info->dims[1]);

    int32_t max_positions = cfg.context_length;
    if (requested_context > 0) max_positions = std::min<int32_t>(max_positions, requested_context);
    if (max_positions <= 0) max_positions = 2048;
    model->max_positions = max_positions;
    model->rope_half_dim = cfg.head_dim / 2;

    const int ndev = static_cast<int>(devices.size());
    std::vector<int> layer_device(static_cast<size_t>(cfg.n_layers), 0);
    if (placement == PlacementMode::kLayerPipeline) {
        if (ndev > cfg.n_layers) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "layer pipeline needs at least one layer per device");
        }
        for (int l = 0; l < cfg.n_layers; ++l) {
            layer_device[static_cast<size_t>(l)] = l * ndev / cfg.n_layers;
        }
    }
    int last_device = placement == PlacementMode::kLayerPipeline ? ndev - 1 : 0;
    if (placement == PlacementMode::kTensorShard) {
        if (cfg.n_heads % ndev != 0 || cfg.n_kv_heads % ndev != 0) {
            return Status::Error(
                StatusCode::kInvalidArgument,
                "tensor shard requires devices to divide n_heads and n_kv_heads");
        }
    }

    auto make_tensor = [&](const GgufTensorInfo& ti, const std::vector<ShardSpec>& specs,
                           bool replicated, TensorWeight* out) -> Status {
        core::QuantFormat format;
        if (!GgmlTypeToQuant(ti.type, &format)) {
            return Status::Error(StatusCode::kUnsupported,
                                 "unsupported tensor type " + std::to_string(ti.type) + " (" +
                                     GgmlTypeName(ti.type) + ") for " + ti.name);
        }
        size_t total_bytes = 0;
        if (!GgmlTypeBytes(ti.type, ti.n_elements, &total_bytes)) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "tensor byte size mismatch for " + ti.name);
        }
        int64_t full_rows = ti.dims.size() > 1 ? static_cast<int64_t>(ti.dims[1]) : 1;
        int64_t row_bytes = full_rows > 0 ? static_cast<int64_t>(total_bytes) / full_rows : 0;
        out->name = ti.name;
        out->ggml_type = ti.type;
        out->format = format;
        out->ndim = static_cast<int>(ti.dims.size());
        out->rows = ti.dims.size() > 1 ? static_cast<int64_t>(ti.dims[1])
                                       : static_cast<int64_t>(ti.dims[0]);
        out->cols = static_cast<int64_t>(ti.dims[0]);
        out->replicated = replicated;
        out->shards.clear();
        const uint8_t* src = file->TensorData(ti);
        for (const auto& spec : specs) {
            if (spec.device < 0 || spec.device >= ndev) {
                return Status::Error(StatusCode::kInvalidArgument, "invalid shard device index");
            }
            if (ti.dims.size() == 1) {
                if (spec.row_begin != 0 || spec.rows != 1) {
                    return Status::Error(StatusCode::kInternal, "1D tensor shard must be full");
                }
            } else if (spec.row_begin < 0 || spec.rows <= 0 ||
                       spec.row_begin + spec.rows > full_rows) {
                return Status::Error(StatusCode::kInternal,
                                     "row shard out of range for " + ti.name);
            }
            size_t bytes = static_cast<size_t>(spec.rows * row_bytes);
            if (ti.dims.size() == 1) bytes = total_bytes;
            Status st;
            auto buf = DeviceBuffer::Allocate(*devices[static_cast<size_t>(spec.device)],
                                              bytes, &st);
            if (!buf) return st;
            size_t src_offset = 0;
            if (ti.dims.size() > 1) {
                src_offset = static_cast<size_t>(spec.row_begin * row_bytes);
            }
            if (src_offset + bytes > total_bytes) {
                return Status::Error(StatusCode::kInternal, "tensor slice out of bounds");
            }
            AGSERVE_RETURN_IF_ERROR(buf->Upload(src + src_offset, bytes));
            ShardBuffer sb;
            sb.data = std::move(buf);
            sb.device = spec.device;
            sb.row_begin = spec.row_begin;
            sb.rows = spec.rows;
            out->shards.push_back(std::move(sb));
        }
        return Status::Ok();
    };

    auto load_required = [&](const std::string& name, const std::vector<ShardSpec>& specs,
                             bool replicated, TensorWeight* out) -> Status {
        const GgufTensorInfo* ti = file->Tensor(name);
        if (!ti) {
            return Status::Error(StatusCode::kNotFound, "GGUF missing tensor: " + name);
        }
        return make_tensor(*ti, specs, replicated, out);
    };

    auto load_bias = [&](const std::string& name, const std::vector<ShardSpec>& specs,
                         int64_t expected_rows, BiasWeight* out) -> Status {
        const GgufTensorInfo* ti = file->Tensor(name);
        if (!ti) {
            out->present = false;
            return Status::Ok();
        }
        if (ti->dims.size() != 1) {
            return Status::Error(StatusCode::kInvalidArgument, "bias tensor must be 1D: " + name);
        }
        if (static_cast<int64_t>(ti->dims[0]) != expected_rows) {
            return Status::Error(StatusCode::kInvalidArgument, "bias dim mismatch: " + name);
        }
        size_t bytes = 0;
        if (!GgmlTypeBytes(ti->type, ti->n_elements, &bytes) || ti->type != 0) {
            return Status::Error(StatusCode::kUnsupported, "bias must be F32: " + name);
        }
        const uint8_t* src = file->TensorData(*ti);
        out->present = true;
        out->rows = expected_rows;
        out->shards.clear();
        for (const auto& spec : specs) {
            size_t n = static_cast<size_t>(spec.rows) * 4u;
            Status st;
            auto buf = DeviceBuffer::Allocate(*devices[static_cast<size_t>(spec.device)], n, &st);
            if (!buf) return st;
            AGSERVE_RETURN_IF_ERROR(
                buf->Upload(src + static_cast<size_t>(spec.row_begin) * 4u, n));
            ShardBuffer sb;
            sb.data = std::move(buf);
            sb.device = spec.device;
            sb.row_begin = spec.row_begin;
            sb.rows = spec.rows;
            out->shards.push_back(std::move(sb));
        }
        return Status::Ok();
    };

    // Helper buffers per selected device.
    model->zero_bias.resize(static_cast<size_t>(ndev));
    model->rope_cos.resize(static_cast<size_t>(ndev));
    model->rope_sin.resize(static_cast<size_t>(ndev));
    int64_t zero_elems = std::max<int64_t>({cfg.vocab_size, cfg.intermediate_size,
                                             cfg.hidden_size});
    for (int d = 0; d < ndev; ++d) {
        Status st;
        auto zb = DeviceBuffer::Allocate(*devices[static_cast<size_t>(d)],
                                         static_cast<size_t>(zero_elems) * sizeof(float), &st);
        if (!zb) return st;
        AGSERVE_RETURN_IF_ERROR(zb->Zero());
        model->zero_bias[static_cast<size_t>(d)] = std::move(zb);

        size_t table_bytes = static_cast<size_t>(max_positions) *
                             static_cast<size_t>(model->rope_half_dim) * sizeof(float);
        auto cb = DeviceBuffer::Allocate(*devices[static_cast<size_t>(d)], table_bytes, &st);
        if (!cb) return st;
        auto sb = DeviceBuffer::Allocate(*devices[static_cast<size_t>(d)], table_bytes, &st);
        if (!sb) return st;
        std::vector<float> host_cos(table_bytes / sizeof(float));
        std::vector<float> host_sin(table_bytes / sizeof(float));
        for (int pos = 0; pos < max_positions; ++pos) {
            for (int i = 0; i < model->rope_half_dim; ++i) {
                double inv_freq = 1.0 / std::pow(static_cast<double>(cfg.rope_freq_base),
                                                 (2.0 * i) / static_cast<double>(cfg.head_dim));
                double angle = static_cast<double>(pos) * inv_freq;
                host_cos[static_cast<size_t>(pos * model->rope_half_dim + i)] =
                    static_cast<float>(std::cos(angle));
                host_sin[static_cast<size_t>(pos * model->rope_half_dim + i)] =
                    static_cast<float>(std::sin(angle));
            }
        }
        AGSERVE_RETURN_IF_ERROR(cb->Upload(host_cos.data(), table_bytes));
        AGSERVE_RETURN_IF_ERROR(sb->Upload(host_sin.data(), table_bytes));
        model->rope_cos[static_cast<size_t>(d)] = std::move(cb);
        model->rope_sin[static_cast<size_t>(d)] = std::move(sb);
    }

    if (placement == PlacementMode::kTensorShard) {
        // Embeddings replicated on all devices; output sharded along vocab rows.
        AGSERVE_RETURN_IF_ERROR(load_required("token_embd.weight", ReplicatedSpecs(ndev, cfg.vocab_size),
                                              true, &model->token_embd));
        const GgufTensorInfo* out_info = file->Tensor("output.weight");
        if (!out_info) {
            out_info = emb_info;
            cfg.tied_embeddings = true;
        } else {
            cfg.tied_embeddings = false;
        }
        AGSERVE_RETURN_IF_ERROR(make_tensor(*out_info, SplitSpecs(ndev, cfg.vocab_size), false,
                                            &model->output));
        AGSERVE_RETURN_IF_ERROR(load_required("output_norm.weight", ReplicatedSpecs(ndev, 1), true,
                                              &model->output_norm));
    } else {
        AGSERVE_RETURN_IF_ERROR(load_required("token_embd.weight", FullSpec(0, cfg.vocab_size),
                                              false, &model->token_embd));
        const GgufTensorInfo* out_info = file->Tensor("output.weight");
        if (!out_info) {
            out_info = emb_info;
            cfg.tied_embeddings = true;
        } else {
            cfg.tied_embeddings = false;
        }
        AGSERVE_RETURN_IF_ERROR(make_tensor(*out_info, FullSpec(last_device, cfg.vocab_size),
                                            false, &model->output));
        AGSERVE_RETURN_IF_ERROR(load_required("output_norm.weight", FullSpec(last_device, 1),
                                              false, &model->output_norm));
    }

    model->layers.resize(static_cast<size_t>(cfg.n_layers));
    const int64_t q_rows = static_cast<int64_t>(cfg.n_heads) * cfg.head_dim;
    const int64_t kv_rows = static_cast<int64_t>(cfg.n_kv_heads) * cfg.head_dim;

    std::vector<ShardSpec> norm_specs;
    std::vector<ShardSpec> q_specs, k_specs, v_specs, o_specs, gu_specs, d_specs;
    if (placement == PlacementMode::kTensorShard) {
        norm_specs = ReplicatedSpecs(ndev, 1);
        q_specs = SplitSpecs(ndev, q_rows, cfg.head_dim);
        k_specs = SplitSpecs(ndev, kv_rows, cfg.head_dim);
        v_specs = SplitSpecs(ndev, kv_rows, cfg.head_dim);
        o_specs = SplitSpecs(ndev, cfg.hidden_size);
        gu_specs = SplitSpecs(ndev, cfg.intermediate_size);
        d_specs = SplitSpecs(ndev, cfg.hidden_size);
    }

    for (int l = 0; l < cfg.n_layers; ++l) {
        LayerWeights& lw = model->layers[static_cast<size_t>(l)];
        lw.device = layer_device[static_cast<size_t>(l)];
        const int dev = lw.device;
        const std::string prefix = "blk." + std::to_string(l) + ".";
        auto specs_for = [&](const std::vector<ShardSpec>& sharded, int64_t rows) {
            if (placement == PlacementMode::kTensorShard) return sharded;
            return FullSpec(dev, rows);
        };
        auto norm_specs_for = [&]() {
            if (placement == PlacementMode::kTensorShard) return norm_specs;
            return FullSpec(dev, 1);
        };

        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "attn_norm.weight", norm_specs_for(),
                                              placement == PlacementMode::kTensorShard,
                                              &lw.attn_norm));
        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "attn_q.weight",
                                              specs_for(q_specs, q_rows),
                                              false, &lw.wq));
        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "attn_k.weight",
                                              specs_for(k_specs, kv_rows),
                                              false, &lw.wk));
        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "attn_v.weight",
                                              specs_for(v_specs, kv_rows),
                                              false, &lw.wv));
        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "attn_output.weight",
                                              specs_for(o_specs, cfg.hidden_size),
                                              false, &lw.wo));
        AGSERVE_RETURN_IF_ERROR(load_bias(prefix + "attn_q.bias", specs_for(q_specs, q_rows),
                                          q_rows, &lw.bq));
        AGSERVE_RETURN_IF_ERROR(load_bias(prefix + "attn_k.bias", specs_for(k_specs, kv_rows),
                                          kv_rows, &lw.bk));
        AGSERVE_RETURN_IF_ERROR(load_bias(prefix + "attn_v.bias", specs_for(v_specs, kv_rows),
                                          kv_rows, &lw.bv));
        AGSERVE_RETURN_IF_ERROR(load_bias(prefix + "attn_output.bias",
                                          specs_for(o_specs, cfg.hidden_size),
                                          cfg.hidden_size, &lw.bo));

        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "ffn_norm.weight", norm_specs_for(),
                                              placement == PlacementMode::kTensorShard,
                                              &lw.ffn_norm));
        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "ffn_gate.weight",
                                              specs_for(gu_specs, cfg.intermediate_size),
                                              false, &lw.gate));
        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "ffn_up.weight",
                                              specs_for(gu_specs, cfg.intermediate_size),
                                              false, &lw.up));
        AGSERVE_RETURN_IF_ERROR(load_required(prefix + "ffn_down.weight",
                                              specs_for(d_specs, cfg.hidden_size),
                                              false, &lw.down));
        AGSERVE_RETURN_IF_ERROR(load_bias(prefix + "ffn_gate.bias",
                                          specs_for(gu_specs, cfg.intermediate_size),
                                          cfg.intermediate_size, &lw.b_gate));
        AGSERVE_RETURN_IF_ERROR(load_bias(prefix + "ffn_up.bias",
                                          specs_for(gu_specs, cfg.intermediate_size),
                                          cfg.intermediate_size, &lw.b_up));
        AGSERVE_RETURN_IF_ERROR(load_bias(prefix + "ffn_down.bias",
                                          specs_for(d_specs, cfg.hidden_size),
                                          cfg.hidden_size, &lw.b_down));
    }

    if (verbose) {
        size_t total_bytes = 0;
        auto sum_tensor = [&](const TensorWeight& t) {
            for (const auto& s : t.shards) total_bytes += s.data->bytes();
        };
        // Only count unique device shards to report weight footprint.
        std::cout << "[agServe] model: arch=" << cfg.arch << " layers=" << cfg.n_layers
                  << " hidden=" << cfg.hidden_size << " ffn=" << cfg.intermediate_size
                  << " heads=" << cfg.n_heads << " kv_heads=" << cfg.n_kv_heads
                  << " head_dim=" << cfg.head_dim << " vocab=" << cfg.vocab_size
                  << " ctx=" << cfg.context_length << " tied=" << cfg.tied_embeddings
                  << std::endl;
    }
    return model;
}

}  // namespace agserve::runtime
