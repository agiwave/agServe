#include "dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "agserve/core/module.h"
#include "agserve/core/registry.h"
#include "qwen4.h"

namespace agserve::runtime {

namespace {

using core::Status;
using core::StatusCode;

float HalfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const int exp = static_cast<int>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x3FFu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | (static_cast<uint32_t>(exp + 112) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

core::QuantFormat FormatFromName(const std::string& dtype) {
    if (dtype == "q8_0") return core::QuantFormat::kQ8_0;
    if (dtype == "q4_0") return core::QuantFormat::kQ4_0;
    if (dtype == "bf16") return core::QuantFormat::kBF16;
    return core::QuantFormat::kF32;
}

}  // namespace

core::Result<std::unique_ptr<Dflash2Drafter>> Dflash2Drafter::Create(
    const std::string& pack_path, const AceDeviceRef& dev, Qwen4Executor& exec,
    int max_seqs, float conf_threshold) {
    auto d = std::unique_ptr<Dflash2Drafter>(new Dflash2Drafter(dev, exec));
    d->max_seqs_ = std::max(1, max_seqs);
    d->conf_ = conf_threshold;
    Status st = d->LoadPack(pack_path);
    if (!st.ok()) return st;
    d->tap_rows_ = exec.tap_max_rows();
    if (d->tap_rows_ <= 0) {
        return Status::Error(StatusCode::kInvalidArgument, "dflash2: invalid tap row capacity");
    }
    if (d->layers_.size() != static_cast<size_t>(d->layers_n_)) {
        return Status::Error(StatusCode::kInvalidArgument, "dflash2: missing layer weights");
    }
    if (!d->fc_.buf || !d->hidden_norm_.buf || !d->norm_.buf || !d->sel_hp_.buf) {
        return Status::Error(StatusCode::kInvalidArgument, "dflash2: missing pack tensors");
    }
    if (d->pred_raw_.empty() || d->succ_raw_.empty()) {
        return Status::Error(StatusCode::kInvalidArgument, "dflash2: missing selector codebooks");
    }
    for (const LayerW& lw : d->layers_) {
        if (!lw.ln1.buf || !lw.ln2.buf || !lw.q_norm.buf || !lw.k_norm.buf ||
            !lw.base_attn.buf || !lw.base_mlp.buf || !lw.q_proj.buf || !lw.k_proj.buf ||
            !lw.v_proj.buf || !lw.o_proj.buf || !lw.gate.buf || !lw.up.buf || !lw.down.buf ||
            !lw.attn_kp.buf || !lw.mlp_kp.buf) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "dflash2: incomplete layer tensors in pack");
        }
    }
    const int groups = d->hidden_ / d->conv_group_;
    const size_t hidden = static_cast<size_t>(d->hidden_);
    const size_t ctx_pack_elems =
        static_cast<size_t>(kCtxChunk) * static_cast<size_t>(d->tap_count()) * hidden;
    AGSERVE_RETURN_IF_ERROR(d->Alloc(static_cast<size_t>(std::max(d->vocab_, d->inter_)) *
                                         sizeof(float),
                                     &d->zero_bias_));
    AGSERVE_RETURN_IF_ERROR(d->zero_bias_->Zero());
    d->scratch_floats_ = 1 << 20;
    AGSERVE_RETURN_IF_ERROR(d->Alloc(static_cast<size_t>(d->scratch_floats_) * sizeof(float),
                                     &d->scratch_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(static_cast<size_t>(d->block_) * sizeof(int32_t),
                                     &d->tokens_d_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(static_cast<size_t>(kCtxChunk) * sizeof(int32_t),
                                     &d->positions_d_));
    const size_t tab_elems = static_cast<size_t>(std::max(kCtxChunk, d->block_)) *
                             static_cast<size_t>(d->hd_ / 2);
    AGSERVE_RETURN_IF_ERROR(d->Alloc(tab_elems * sizeof(float), &d->cos_tab_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(tab_elems * sizeof(float), &d->sin_tab_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(ctx_pack_elems * sizeof(float), &d->ctx_pack_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(static_cast<size_t>(kCtxChunk) * hidden * sizeof(float), &d->ctx_h_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(static_cast<size_t>(kCtxChunk) * hidden * sizeof(float), &d->ctx_hn_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(static_cast<size_t>(kCtxChunk) * d->nkv_ * d->hd_ *
                                         sizeof(float),
                                     &d->ctx_k_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(static_cast<size_t>(kCtxChunk) * d->nkv_ * d->hd_ *
                                         sizeof(float),
                                     &d->ctx_kn_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(static_cast<size_t>(kCtxChunk) * d->nkv_ * d->hd_ *
                                         sizeof(float),
                                     &d->ctx_v_));
    const size_t b = static_cast<size_t>(d->block_);
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_h0_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_h1_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_x_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_x2_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * static_cast<size_t>(2 * d->conv_kernel_ * groups) *
                                         sizeof(float),
                                     &d->d_dyn_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(b * static_cast<size_t>(d->nh_ * d->hd_) * sizeof(float), &d->d_q_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(b * static_cast<size_t>(d->nkv_ * d->hd_) * sizeof(float), &d->d_k_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(b * static_cast<size_t>(d->nkv_ * d->hd_) * sizeof(float), &d->d_v_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(b * static_cast<size_t>(d->nh_ * d->hd_) * sizeof(float), &d->d_a_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_o_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_tmp_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(b * static_cast<size_t>(d->inter_) * sizeof(float), &d->d_g_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(b * static_cast<size_t>(d->inter_) * sizeof(float), &d->d_u_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_m_));
    AGSERVE_RETURN_IF_ERROR(d->Alloc(b * hidden * sizeof(float), &d->d_hn_));
    const size_t max_d = static_cast<size_t>(std::max(1, d->max_drafts()));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(max_d * static_cast<size_t>(d->vocab_) * sizeof(float), &d->d_logits_));
    AGSERVE_RETURN_IF_ERROR(
        d->Alloc(max_d * static_cast<size_t>(d->rank_) * sizeof(float), &d->d_hp_));
    const size_t ring_bytes =
        static_cast<size_t>(d->nkv_) * static_cast<size_t>(d->ring_) *
        static_cast<size_t>(d->hd_) * sizeof(float);
    d->ring_k_.resize(static_cast<size_t>(d->max_seqs_));
    d->ring_v_.resize(static_cast<size_t>(d->max_seqs_));
    for (int s = 0; s < d->max_seqs_; ++s) {
        d->ring_k_[static_cast<size_t>(s)].resize(static_cast<size_t>(d->layers_n_));
        d->ring_v_[static_cast<size_t>(s)].resize(static_cast<size_t>(d->layers_n_));
        for (int l = 0; l < d->layers_n_; ++l) {
            AGSERVE_RETURN_IF_ERROR(
                d->Alloc(ring_bytes, &d->ring_k_[static_cast<size_t>(s)][static_cast<size_t>(l)]));
            AGSERVE_RETURN_IF_ERROR(
                d->Alloc(ring_bytes, &d->ring_v_[static_cast<size_t>(s)][static_cast<size_t>(l)]));
        }
    }
    d->slot_ctx_len_.assign(static_cast<size_t>(d->max_seqs_), 0);
    return d;
}

std::vector<int32_t> Dflash2Drafter::tap_layers() const {
    std::vector<int32_t> out;
    out.reserve(taps_.size());
    for (int32_t t : taps_) out.push_back(t + 1);
    return out;
}

void Dflash2Drafter::ResetSlot(int slot) {
    if (slot < 0 || slot >= static_cast<int>(slot_ctx_len_.size())) return;
    slot_ctx_len_[static_cast<size_t>(slot)] = 0;
}

Status Dflash2Drafter::CallOp(core::OpCode op, const void* args) {
    auto* reg = &core::ModuleRegistry::Instance();
    core::ComputeModule* mod = reg->ModuleForOp(op);
    if (!mod) {
        return Status::Error(StatusCode::kFailedPrecondition,
                             std::string("missing compute module for ") +
                                 core::OpCodeName(op));
    }
    core::OpCall call;
    call.op = op;
    call.device = reinterpret_cast<core::DeviceHandle>(dev_->handle);
    call.args = args;
    return mod->Execute(call);
}

Status Dflash2Drafter::Alloc(size_t bytes, std::unique_ptr<DeviceBuffer>* out) {
    Status st;
    *out = DeviceBuffer::Allocate(*dev_, bytes, &st);
    if (!*out) return st;
    return Status::Ok();
}

Status Dflash2Drafter::Gemm(int m, int n, int k, const Df2Tensor& w, const DeviceBuffer& x,
                            DeviceBuffer* y) {
    core::GemmArgs a;
    a.x = x.handle();
    a.weight = w.buf->handle();
    a.bias = zero_bias_->handle();
    a.y = y->handle();
    a.scratch = scratch_->handle();
    a.m = m;
    a.n = n;
    a.k = k;
    a.scratch_elems = scratch_floats_;
    a.format = w.fmt;
    return CallOp(core::OpCode::kGemm, &a);
}

Status Dflash2Drafter::RmsNorm(const DeviceBuffer& x, const DeviceBuffer& weight,
                               DeviceBuffer* y, int rows, int dim) {
    core::RMSNormArgs a;
    a.x = x.handle();
    a.weight = weight.handle();
    a.y = y->handle();
    a.rows = rows;
    a.dim = dim;
    a.eps = eps_;
    return CallOp(core::OpCode::kRMSNorm, &a);
}

Status Dflash2Drafter::Conv(const DeviceBuffer& x, const DeviceBuffer& dyn,
                            const Df2Tensor& base, DeviceBuffer* out, int rows, int dim,
                            int dyn_off, int base_off) {
    const int groups = dim / conv_group_;
    core::DflashConvArgs a;
    a.x = x.handle();
    a.dyn = dyn.handle();
    a.base = base.buf->handle();
    a.out = out->handle();
    a.rows = rows;
    a.dim = dim;
    a.kernel = conv_kernel_;
    a.group_size = conv_group_;
    a.dyn_stride = 2 * conv_kernel_ * groups;
    a.dyn_off = dyn_off;
    a.base_off = base_off;
    return CallOp(core::OpCode::kDflashConv, &a);
}

Status Dflash2Drafter::RoPE(const DeviceBuffer& x, const DeviceBuffer& cos_tab,
                            const DeviceBuffer& sin_tab, int rows, int heads) {
    core::DflashRoPEArgs a;
    a.x = x.handle();
    a.cos_tab = cos_tab.handle();
    a.sin_tab = sin_tab.handle();
    a.rows = rows;
    a.heads = heads;
    a.head_dim = hd_;
    return CallOp(core::OpCode::kDflashRoPE, &a);
}

Status Dflash2Drafter::Add(const DeviceBuffer& a, const DeviceBuffer& b, DeviceBuffer* out,
                           int n) {
    core::AddArgs args;
    args.a = a.handle();
    args.b = b.handle();
    args.out = out->handle();
    args.n = n;
    return CallOp(core::OpCode::kAdd, &args);
}

Status Dflash2Drafter::SwiGLU(const DeviceBuffer& gate, const DeviceBuffer& up,
                              DeviceBuffer* out, int n) {
    core::SwiGLUArgs args;
    args.gate = gate.handle();
    args.up = up.handle();
    args.out = out->handle();
    args.n = n;
    return CallOp(core::OpCode::kSwiGLU, &args);
}

void Dflash2Drafter::FillCosSin(const std::vector<int32_t>& positions,
                                std::vector<float>* cosv, std::vector<float>* sinv) const {
    const int half = hd_ / 2;
    const int rows = static_cast<int>(positions.size());
    cosv->resize(static_cast<size_t>(rows) * static_cast<size_t>(half));
    sinv->resize(static_cast<size_t>(rows) * static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        const double inv =
            std::pow(static_cast<double>(theta_),
                     -2.0 * static_cast<double>(i) / static_cast<double>(hd_));
        for (int r = 0; r < rows; ++r) {
            const double ang = static_cast<double>(positions[static_cast<size_t>(r)]) * inv;
            (*cosv)[static_cast<size_t>(r) * half + i] = static_cast<float>(std::cos(ang));
            (*sinv)[static_cast<size_t>(r) * half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

Status Dflash2Drafter::LoadPack(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return Status::Error(StatusCode::kIOError, "dflash2: cannot open " + path);
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { std::fclose(f); }
    } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "dflash2: " + path + " is not a DF2P v1 pack");
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        return Status::Error(StatusCode::kIOError, "dflash2: pack index is truncated");
    }
    const long data_off = 12 + static_cast<long>(hdr[2]);
    struct PackTensor {
        std::string name;
        std::string dtype;
        long long rows = 0;
        long long cols = 0;
        long long off = 0;
        long long bytes = 0;
    };
    std::vector<PackTensor> tensors;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256];
        char b[64];
        char c[256];
        long long v1 = 0;
        long long v2 = 0;
        long long v3 = 0;
        long long v4 = 0;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            const std::string val = c;
            if (key == "hidden") hidden_ = std::atoi(c);
            else if (key == "layers") layers_n_ = std::atoi(c);
            else if (key == "heads") nh_ = std::atoi(c);
            else if (key == "kv_heads") nkv_ = std::atoi(c);
            else if (key == "head_dim") hd_ = std::atoi(c);
            else if (key == "inter") inter_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = static_cast<float>(std::atof(c));
            else if (key == "eps") eps_ = static_cast<float>(std::atof(c));
            else if (key == "block") block_ = std::atoi(c);
            else if (key == "conv_group") conv_group_ = std::atoi(c);
            else if (key == "conv_kernel") conv_kernel_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "top_k") top_k_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoi(c);
            else if (key == "causal") causal_ = std::atoi(c);
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) {
                    taps_.push_back(std::atoi(q));
                    while (*q && *q != ',') ++q;
                    if (*q == ',') ++q;
                }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1,
                               &v2, &v3, &v4) == 6) {
            PackTensor t;
            t.name = a;
            t.dtype = b;
            t.rows = v1;
            t.cols = v2;
            t.off = v3;
            t.bytes = v4;
            tensors.push_back(t);
        }
    }
    if (taps_.empty() || hidden_ <= 0 || layers_n_ <= 0 || layers_n_ > 64 || nh_ <= 0 ||
        nkv_ <= 0 || hd_ <= 0 || hd_ > 256 || inter_ <= 0 || window_ <= 0 ||
        conv_group_ <= 0 || (hidden_ % conv_group_) != 0 || conv_kernel_ != 2 ||
        block_ < 2 || block_ > 64 || rank_ <= 0 || top_k_ <= 0 || top_k_ > 64 ||
        vocab_ <= 0 || mask_token_ < 0 || mask_token_ >= vocab_ ||
        (nh_ % nkv_) != 0) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "dflash2: unsupported pack geometry");
    }
    int ring = 1;
    while (ring < window_) ring <<= 1;
    ring_ = ring;
    layers_.resize(static_cast<size_t>(layers_n_));
    uint64_t max_bytes = 0;
    for (const PackTensor& t : tensors) {
        max_bytes = std::max<uint64_t>(max_bytes, static_cast<uint64_t>(t.bytes));
    }
    std::vector<uint8_t> stage(max_bytes);
    for (const PackTensor& t : tensors) {
        if (t.bytes <= 0 || t.bytes > static_cast<long long>(max_bytes)) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "dflash2: invalid tensor size for " + t.name);
        }
        if (fseeko(f, data_off + static_cast<off_t>(t.off), SEEK_SET) != 0 ||
            std::fread(stage.data(), 1, static_cast<size_t>(t.bytes), f) !=
                static_cast<size_t>(t.bytes)) {
            return Status::Error(StatusCode::kIOError,
                                 "dflash2: pack is shorter than its index (" + t.name + ")");
        }
        const bool is_book = t.name == "candidate_selector.predecessor_codebook" ||
                             t.name == "candidate_selector.successor_codebook";
        if (is_book) {
            if (t.dtype == "q4_0") {
                codebook_dtype_ = 0;
            } else if (t.dtype == "bf16") {
                codebook_dtype_ = 1;
            } else {
                return Status::Error(StatusCode::kUnsupported,
                                     "dflash2: unsupported codebook dtype " + t.dtype);
            }
            codebook_rows_ = t.rows;
            codebook_cols_ = t.cols;
            std::vector<uint8_t> raw(stage.begin(), stage.begin() + static_cast<size_t>(t.bytes));
            if (t.name == "candidate_selector.predecessor_codebook") {
                pred_raw_ = std::move(raw);
            } else {
                succ_raw_ = std::move(raw);
            }
            continue;
        }
        Df2Tensor* dst = nullptr;
        if (t.name == "fc.weight") dst = &fc_;
        else if (t.name == "hidden_norm.weight") dst = &hidden_norm_;
        else if (t.name == "norm.weight") dst = &norm_;
        else if (t.name == "candidate_selector.hidden_projection.weight") dst = &sel_hp_;
        else if (t.name.rfind("layers.", 0) == 0) {
            const size_t dot1 = t.name.find('.', 7);
            if (dot1 == std::string::npos) continue;
            const int li = std::atoi(t.name.substr(7, dot1 - 7).c_str());
            if (li < 0 || li >= layers_n_) continue;
            const std::string rest = t.name.substr(dot1 + 1);
            LayerW& lw = layers_[static_cast<size_t>(li)];
            if (rest == "input_layernorm.weight") dst = &lw.ln1;
            else if (rest == "post_attention_layernorm.weight") dst = &lw.ln2;
            else if (rest == "self_attn.q_norm.weight") dst = &lw.q_norm;
            else if (rest == "self_attn.k_norm.weight") dst = &lw.k_norm;
            else if (rest == "attention_conv.base_kernel") dst = &lw.base_attn;
            else if (rest == "mlp_conv.base_kernel") dst = &lw.base_mlp;
            else if (rest == "self_attn.q_proj.weight") dst = &lw.q_proj;
            else if (rest == "self_attn.k_proj.weight") dst = &lw.k_proj;
            else if (rest == "self_attn.v_proj.weight") dst = &lw.v_proj;
            else if (rest == "self_attn.o_proj.weight") dst = &lw.o_proj;
            else if (rest == "mlp.gate_proj.weight") dst = &lw.gate;
            else if (rest == "mlp.up_proj.weight") dst = &lw.up;
            else if (rest == "mlp.down_proj.weight") dst = &lw.down;
            else if (rest == "attention_conv.kernel_projection.weight") dst = &lw.attn_kp;
            else if (rest == "mlp_conv.kernel_projection.weight") dst = &lw.mlp_kp;
        }
        if (dst == nullptr) continue;  // unknown/optional tensor
        Status ast;
        dst->buf = DeviceBuffer::Allocate(*dev_, static_cast<size_t>(t.bytes), &ast);
        if (!dst->buf) return ast;
        Status ust = dst->buf->Upload(stage.data(), static_cast<size_t>(t.bytes));
        if (!ust.ok()) return ust;
        dst->fmt = FormatFromName(t.dtype);
        dst->rows = t.rows;
        dst->cols = t.cols;
    }
    return Status::Ok();
}

void Dflash2Drafter::DequantCodebookRow(const std::vector<uint8_t>& raw, int token,
                                        float* out) const {
    const int cols = static_cast<int>(codebook_cols_);
    if (codebook_dtype_ == 1) {
        const size_t off = static_cast<size_t>(token) * static_cast<size_t>(cols) * 2;
        for (int i = 0; i < cols; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, raw.data() + off + static_cast<size_t>(i) * 2, 2);
            const uint32_t u = static_cast<uint32_t>(bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            out[i] = f;
        }
        return;
    }
    const int blocks = cols / 32;
    const size_t row_bytes = static_cast<size_t>(blocks) * 18;
    const uint8_t* p = raw.data() + static_cast<size_t>(token) * row_bytes;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* blk = p + static_cast<size_t>(b) * 18;
        uint16_t hbits = 0;
        std::memcpy(&hbits, blk, 2);
        const float d = HalfToFloat(hbits);
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = blk[2 + i];
            const int qlo = static_cast<int>(byte & 0x0Fu);
            const int qhi = static_cast<int>(byte >> 4);
            out[b * 32 + i] = d * static_cast<float>(qlo - 8);
            out[b * 32 + 16 + i] = d * static_cast<float>(qhi - 8);
        }
    }
}

Status Dflash2Drafter::RecordContext(int slot, const DeviceBuffer& taps, int src_row0,
                                     int rows, int pos0) {
    if (slot < 0 || slot >= max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "dflash2: slot out of range");
    }
    if (rows <= 0) return Status::Ok();
    if (pos0 != slot_ctx_len_[static_cast<size_t>(slot)]) {
        return Status::Error(StatusCode::kFailedPrecondition,
                             "dflash2: context position gap (pos0=" + std::to_string(pos0) +
                                 " expected=" +
                                 std::to_string(slot_ctx_len_[static_cast<size_t>(slot)]) + ")");
    }
    if (src_row0 < 0 || src_row0 + rows > tap_rows_) {
        return Status::Error(StatusCode::kInvalidArgument, "dflash2: tap rows out of range");
    }
    const int tap_n = tap_count() * hidden_;
    const int half = hd_ / 2;
    std::vector<int32_t> pos(static_cast<size_t>(kCtxChunk));
    std::vector<float> cosv;
    std::vector<float> sinv;
    for (int off = 0; off < rows; off += kCtxChunk) {
        const int n = std::min(kCtxChunk, rows - off);
        core::DflashTapPackArgs tp;
        tp.src = taps.handle();
        tp.dst = ctx_pack_->handle();
        tp.rows = n;
        tp.n_taps = tap_count();
        tp.dim = hidden_;
        tp.src_rows = tap_rows_;
        tp.src_row0 = src_row0 + off;
        AGSERVE_RETURN_IF_ERROR(CallOp(core::OpCode::kDflashTapPack, &tp));
        for (int i = 0; i < n; ++i) pos[static_cast<size_t>(i)] = pos0 + off + i;
        pos.resize(static_cast<size_t>(n));
        AGSERVE_RETURN_IF_ERROR(
            positions_d_->Upload(pos.data(), static_cast<size_t>(n) * sizeof(int32_t)));
        FillCosSin(pos, &cosv, &sinv);
        AGSERVE_RETURN_IF_ERROR(
            cos_tab_->Upload(cosv.data(), static_cast<size_t>(n) * half * sizeof(float)));
        AGSERVE_RETURN_IF_ERROR(
            sin_tab_->Upload(sinv.data(), static_cast<size_t>(n) * half * sizeof(float)));
        AGSERVE_RETURN_IF_ERROR(Gemm(n, hidden_, tap_n, fc_, *ctx_pack_, ctx_h_.get()));
        AGSERVE_RETURN_IF_ERROR(
            RmsNorm(*ctx_h_, *hidden_norm_.buf, ctx_hn_.get(), n, hidden_));
        for (int l = 0; l < layers_n_; ++l) {
            const LayerW& lw = layers_[static_cast<size_t>(l)];
            AGSERVE_RETURN_IF_ERROR(Gemm(n, nkv_ * hd_, hidden_, lw.k_proj, *ctx_hn_,
                                         ctx_k_.get()));
            AGSERVE_RETURN_IF_ERROR(Gemm(n, nkv_ * hd_, hidden_, lw.v_proj, *ctx_hn_,
                                         ctx_v_.get()));
            AGSERVE_RETURN_IF_ERROR(
                RmsNorm(*ctx_k_, *lw.k_norm.buf, ctx_kn_.get(), n * nkv_, hd_));
            AGSERVE_RETURN_IF_ERROR(RoPE(*ctx_kn_, *cos_tab_, *sin_tab_, n, nkv_));
            core::DflashKVStoreArgs ks;
            ks.k_new = ctx_kn_->handle();
            ks.v_new = ctx_v_->handle();
            ks.k_ring = ring_k_[static_cast<size_t>(slot)][static_cast<size_t>(l)]->handle();
            ks.v_ring = ring_v_[static_cast<size_t>(slot)][static_cast<size_t>(l)]->handle();
            ks.positions = positions_d_->handle();
            ks.rows = n;
            ks.n_kv_heads = nkv_;
            ks.head_dim = hd_;
            ks.ring = ring_;
            AGSERVE_RETURN_IF_ERROR(CallOp(core::OpCode::kDflashKVStore, &ks));
        }
        pos.resize(static_cast<size_t>(kCtxChunk));
    }
    slot_ctx_len_[static_cast<size_t>(slot)] = pos0 + rows;
    return Status::Ok();
}

Status Dflash2Drafter::Draft(int slot, int32_t anchor, int s, int width,
                             std::vector<int32_t>* drafts, std::vector<float>* probs) {
    drafts->clear();
    probs->clear();
    if (slot < 0 || slot >= max_seqs_) {
        return Status::Error(StatusCode::kInvalidArgument, "dflash2: slot out of range");
    }
    if (width <= 0) return Status::Ok();
    if (width > block_ - 1) width = block_ - 1;
    const int b = block_;
    const int half = hd_ / 2;
    const int groups = hidden_ / conv_group_;
    std::vector<int32_t> toks(static_cast<size_t>(b), mask_token_);
    toks[0] = anchor;
    AGSERVE_RETURN_IF_ERROR(tokens_d_->Upload(toks.data(), static_cast<size_t>(b) * 4));
    AGSERVE_RETURN_IF_ERROR(exec_.EmbedIds(*tokens_d_, b, d_h0_.get()));
    std::vector<int32_t> pos(static_cast<size_t>(b));
    for (int i = 0; i < b; ++i) pos[static_cast<size_t>(i)] = s + i;
    std::vector<float> cosv;
    std::vector<float> sinv;
    FillCosSin(pos, &cosv, &sinv);
    AGSERVE_RETURN_IF_ERROR(
        cos_tab_->Upload(cosv.data(), static_cast<size_t>(b) * half * sizeof(float)));
    AGSERVE_RETURN_IF_ERROR(
        sin_tab_->Upload(sinv.data(), static_cast<size_t>(b) * half * sizeof(float)));
    DeviceBuffer* cur = d_h0_.get();
    DeviceBuffer* nxt = d_h1_.get();
    const int dyn_dim = 2 * conv_kernel_ * groups;
    const int finish_dyn_off = conv_kernel_ * groups;
    const int finish_base_off = conv_kernel_ * hidden_;
    for (int l = 0; l < layers_n_; ++l) {
        const LayerW& lw = layers_[static_cast<size_t>(l)];
        // Attention sub-layer.
        AGSERVE_RETURN_IF_ERROR(RmsNorm(*cur, *lw.ln1.buf, d_x_.get(), b, hidden_));
        AGSERVE_RETURN_IF_ERROR(Gemm(b, dyn_dim, hidden_, lw.attn_kp, *d_x_, d_dyn_.get()));
        AGSERVE_RETURN_IF_ERROR(
            Conv(*d_x_, *d_dyn_, lw.base_attn, d_x2_.get(), b, hidden_, 0, 0));
        AGSERVE_RETURN_IF_ERROR(
            Gemm(b, nh_ * hd_, hidden_, lw.q_proj, *d_x2_, d_q_.get()));
        AGSERVE_RETURN_IF_ERROR(
            Gemm(b, nkv_ * hd_, hidden_, lw.k_proj, *d_x2_, d_k_.get()));
        AGSERVE_RETURN_IF_ERROR(
            Gemm(b, nkv_ * hd_, hidden_, lw.v_proj, *d_x2_, d_v_.get()));
        AGSERVE_RETURN_IF_ERROR(RmsNorm(*d_q_, *lw.q_norm.buf, d_q_.get(), b * nh_, hd_));
        AGSERVE_RETURN_IF_ERROR(RmsNorm(*d_k_, *lw.k_norm.buf, d_k_.get(), b * nkv_, hd_));
        AGSERVE_RETURN_IF_ERROR(RoPE(*d_q_, *cos_tab_, *sin_tab_, b, nh_));
        AGSERVE_RETURN_IF_ERROR(RoPE(*d_k_, *cos_tab_, *sin_tab_, b, nkv_));
        core::DflashAttentionArgs aa;
        aa.q = d_q_->handle();
        aa.k_blk = d_k_->handle();
        aa.v_blk = d_v_->handle();
        aa.k_ring = ring_k_[static_cast<size_t>(slot)][static_cast<size_t>(l)]->handle();
        aa.v_ring = ring_v_[static_cast<size_t>(slot)][static_cast<size_t>(l)]->handle();
        aa.out = d_a_->handle();
        aa.rows = b;
        aa.n_heads = nh_;
        aa.n_kv_heads = nkv_;
        aa.head_dim = hd_;
        aa.ring = ring_;
        aa.ctx_len = slot_ctx_len_[static_cast<size_t>(slot)];
        aa.window = window_;
        aa.block_pos0 = s;
        aa.causal = causal_;
        AGSERVE_RETURN_IF_ERROR(CallOp(core::OpCode::kDflashAttention, &aa));
        AGSERVE_RETURN_IF_ERROR(
            Gemm(b, hidden_, nh_ * hd_, lw.o_proj, *d_a_, d_o_.get()));
        AGSERVE_RETURN_IF_ERROR(Conv(*d_o_, *d_dyn_, lw.base_attn, d_tmp_.get(), b, hidden_,
                                     finish_dyn_off, finish_base_off));
        AGSERVE_RETURN_IF_ERROR(Add(*cur, *d_tmp_, nxt, b * hidden_));
        std::swap(cur, nxt);
        // MLP sub-layer.
        AGSERVE_RETURN_IF_ERROR(RmsNorm(*cur, *lw.ln2.buf, d_x_.get(), b, hidden_));
        AGSERVE_RETURN_IF_ERROR(Gemm(b, dyn_dim, hidden_, lw.mlp_kp, *d_x_, d_dyn_.get()));
        AGSERVE_RETURN_IF_ERROR(
            Conv(*d_x_, *d_dyn_, lw.base_mlp, d_x2_.get(), b, hidden_, 0, 0));
        AGSERVE_RETURN_IF_ERROR(Gemm(b, inter_, hidden_, lw.gate, *d_x2_, d_g_.get()));
        AGSERVE_RETURN_IF_ERROR(Gemm(b, inter_, hidden_, lw.up, *d_x2_, d_u_.get()));
        AGSERVE_RETURN_IF_ERROR(SwiGLU(*d_g_, *d_u_, d_g_.get(), b * inter_));
        AGSERVE_RETURN_IF_ERROR(Gemm(b, hidden_, inter_, lw.down, *d_g_, d_m_.get()));
        AGSERVE_RETURN_IF_ERROR(Conv(*d_m_, *d_dyn_, lw.base_mlp, d_tmp_.get(), b, hidden_,
                                     finish_dyn_off, finish_base_off));
        AGSERVE_RETURN_IF_ERROR(Add(*cur, *d_tmp_, nxt, b * hidden_));
        std::swap(cur, nxt);
    }
    AGSERVE_RETURN_IF_ERROR(RmsNorm(*cur, *norm_.buf, d_hn_.get(), b, hidden_));
    const size_t row_bytes = static_cast<size_t>(hidden_) * sizeof(float);
    auto rows_view = d_hn_->View(row_bytes, static_cast<size_t>(width) * row_bytes);
    if (!rows_view) {
        return Status::Error(StatusCode::kInternal, "dflash2: draft row view failed");
    }
    AGSERVE_RETURN_IF_ERROR(exec_.OutputLogits(width, *rows_view, d_logits_.get()));
    AGSERVE_RETURN_IF_ERROR(
        Gemm(width, rank_, hidden_, sel_hp_, *rows_view, d_hp_.get()));
    std::vector<float> logits(static_cast<size_t>(width) * static_cast<size_t>(vocab_));
    std::vector<float> hp(static_cast<size_t>(width) * static_cast<size_t>(rank_));
    AGSERVE_RETURN_IF_ERROR(
        d_logits_->Download(logits.data(), logits.size() * sizeof(float)));
    AGSERVE_RETURN_IF_ERROR(d_hp_->Download(hp.data(), hp.size() * sizeof(float)));

    const int k = top_k_;
    std::vector<float> best_val(static_cast<size_t>(k));
    std::vector<int> best_id(static_cast<size_t>(k));
    std::vector<float> pred_vec(static_cast<size_t>(rank_));
    std::vector<float> bvec(static_cast<size_t>(rank_));
    std::vector<float> scores(static_cast<size_t>(k));
    int32_t pred = anchor;
    const bool debug = std::getenv("AGSERVE_DFLASH2_DEBUG") != nullptr;
    for (int i = 0; i < width; ++i) {
        const float* L = logits.data() + static_cast<size_t>(i) * static_cast<size_t>(vocab_);
        int cnt = 0;
        for (int v = 0; v < vocab_; ++v) {
            const float x = L[v];
            if (cnt == k && x <= best_val[static_cast<size_t>(k - 1)]) continue;
            int p = cnt < k ? cnt : k - 1;
            if (cnt < k) ++cnt;
            while (p > 0 && best_val[static_cast<size_t>(p - 1)] < x) {
                best_val[static_cast<size_t>(p)] = best_val[static_cast<size_t>(p - 1)];
                best_id[static_cast<size_t>(p)] = best_id[static_cast<size_t>(p - 1)];
                --p;
            }
            best_val[static_cast<size_t>(p)] = x;
            best_id[static_cast<size_t>(p)] = v;
        }
        DequantCodebookRow(pred_raw_, pred, pred_vec.data());
        const float* hp_row = hp.data() + static_cast<size_t>(i) * static_cast<size_t>(rank_);
        for (int c = 0; c < rank_; ++c) pred_vec[static_cast<size_t>(c)] *= hp_row[c];
        for (int j = 0; j < cnt; ++j) {
            DequantCodebookRow(succ_raw_, best_id[static_cast<size_t>(j)], bvec.data());
            float dot = 0.0f;
            for (int c = 0; c < rank_; ++c) {
                dot += bvec[static_cast<size_t>(c)] * pred_vec[static_cast<size_t>(c)];
            }
            scores[static_cast<size_t>(j)] = best_val[static_cast<size_t>(j)] + dot;
        }
        float mx = scores[0];
        int arg = 0;
        for (int j = 1; j < cnt; ++j) {
            if (scores[static_cast<size_t>(j)] > mx) {
                mx = scores[static_cast<size_t>(j)];
                arg = j;
            }
        }
        float sum = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            sum += std::exp(scores[static_cast<size_t>(j)] - mx);
        }
        const float prob = 1.0f / sum;
        const int32_t chosen = best_id[static_cast<size_t>(arg)];
        if (debug) {
            std::fprintf(stderr, "[dflash-draft] row=%d top1=%d chosen=%d prob=%.4f\n", i,
                         best_id[0], chosen, prob);
        }
        if (prob < conf_) break;
        drafts->push_back(chosen);
        probs->push_back(prob);
        pred = chosen;
    }
    return Status::Ok();
}

}  // namespace agserve::runtime
