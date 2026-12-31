#include "vision.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#define STBI_NO_STDIO
#include "stb_image.h"

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

namespace agserve::runtime {

namespace {

using core::ComputeModule;
using core::OpCall;
using core::OpCode;
using core::Status;
using core::StatusCode;
using core::QuantFormat;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
inline float Bf16ToF32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct ImageU8 {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
};

struct Size2 {
    int w = 0, h = 0;
};

constexpr int kPrecisionBits = 32 - 8 - 2;

inline double CubicWeight(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) {
        double t = (a + 2.0) * x;
        t = t - (a + 3.0);
        t = t * x;
        t = t * x;
        return t + 1.0;
    }
    if (x < 2.0) {
        double t = x - 5.0;
        t = t * x;
        t = t + 8.0;
        t = t * x;
        t = t - 4.0;
        return t * a;
    }
    return 0.0;
}

struct Taps {
    int stride = 0;
    std::vector<int> first;
    std::vector<int> count;
    std::vector<int32_t> w;
};

Taps MakeTaps(int in_size, int out_size) {
    Taps t;
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filter_scale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filter_scale;
    t.stride = static_cast<int>(std::ceil(support)) * 2 + 1;
    t.first.assign(static_cast<size_t>(out_size), 0);
    t.count.assign(static_cast<size_t>(out_size), 0);
    t.w.assign(static_cast<size_t>(out_size) * static_cast<size_t>(t.stride), 0);
    std::vector<double> real(static_cast<size_t>(t.stride));
    const double inv_fs = 1.0 / filter_scale;
    for (int o = 0; o < out_size; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = static_cast<int>(center - support + 0.5);
        if (lo < 0) lo = 0;
        int hi = static_cast<int>(center + support + 0.5);
        if (hi > in_size) hi = in_size;
        const int n = hi - lo;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = CubicWeight((i + lo - center + 0.5) * inv_fs);
            real[static_cast<size_t>(i)] = v;
            sum += v;
        }
        int32_t* dst = &t.w[static_cast<size_t>(o) * static_cast<size_t>(t.stride)];
        for (int i = 0; i < n; ++i) {
            double v = real[static_cast<size_t>(i)];
            if (sum != 0.0) v = v / sum;
            dst[i] = v < 0.0
                         ? static_cast<int32_t>(-0.5 + v * static_cast<double>(1 << kPrecisionBits))
                         : static_cast<int32_t>(0.5 + v * static_cast<double>(1 << kPrecisionBits));
        }
        t.first[static_cast<size_t>(o)] = lo;
        t.count[static_cast<size_t>(o)] = n;
    }
    return t;
}

inline uint8_t ClipFixed(int64_t acc) {
    const int64_t v = acc >> kPrecisionBits;
    return v < 0 ? 0 : (v > 255 ? 255 : static_cast<uint8_t>(v));
}

void PassX(const uint8_t* src, int w, int h, uint8_t* dst, int out_w) {
    const Taps t = MakeTaps(w, out_w);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * w * 3;
        uint8_t* orow = dst + static_cast<size_t>(y) * out_w * 3;
        for (int o = 0; o < out_w; ++o) {
            const int32_t* k = &t.w[static_cast<size_t>(o) * static_cast<size_t>(t.stride)];
            const int n = t.count[static_cast<size_t>(o)];
            const uint8_t* p = row + static_cast<size_t>(t.first[static_cast<size_t>(o)]) * 3;
            int64_t a0 = static_cast<int64_t>(1) << (kPrecisionBits - 1);
            int64_t a1 = a0, a2 = a0;
            for (int i = 0; i < n; ++i) {
                a0 += static_cast<int64_t>(p[3 * i + 0]) * k[i];
                a1 += static_cast<int64_t>(p[3 * i + 1]) * k[i];
                a2 += static_cast<int64_t>(p[3 * i + 2]) * k[i];
            }
            orow[3 * o + 0] = ClipFixed(a0);
            orow[3 * o + 1] = ClipFixed(a1);
            orow[3 * o + 2] = ClipFixed(a2);
        }
    }
}

void PassY(const uint8_t* src, int w, int h, uint8_t* dst, int out_h) {
    const Taps t = MakeTaps(h, out_h);
    const size_t rb = static_cast<size_t>(w) * 3;
    for (int o = 0; o < out_h; ++o) {
        const int32_t* k = &t.w[static_cast<size_t>(o) * static_cast<size_t>(t.stride)];
        const int n = t.count[static_cast<size_t>(o)];
        const uint8_t* base = src + static_cast<size_t>(t.first[static_cast<size_t>(o)]) * rb;
        uint8_t* orow = dst + static_cast<size_t>(o) * rb;
        for (size_t x = 0; x < rb; ++x) {
            int64_t a = static_cast<int64_t>(1) << (kPrecisionBits - 1);
            for (int i = 0; i < n; ++i) a += static_cast<int64_t>(base[static_cast<size_t>(i) * rb + x]) * k[i];
            orow[x] = ClipFixed(a);
        }
    }
}

void ResizeBicubic(const ImageU8& src, ImageU8& dst, int target_w, int target_h) {
    if (src.w <= 0 || src.h <= 0 || target_w <= 0 || target_h <= 0 ||
        src.rgb.size() < static_cast<size_t>(src.w) * src.h * 3) {
        dst.w = dst.h = 0;
        dst.rgb.clear();
        return;
    }
    const bool need_x = target_w != src.w;
    const bool need_y = target_h != src.h;
    ImageU8 out;
    out.w = target_w;
    out.h = target_h;
    if (!need_x && !need_y) {
        out.rgb.assign(src.rgb.begin(), src.rgb.begin() + static_cast<size_t>(src.w) * src.h * 3);
    } else if (need_x && !need_y) {
        out.rgb.resize(static_cast<size_t>(target_w) * target_h * 3);
        PassX(src.rgb.data(), src.w, src.h, out.rgb.data(), target_w);
    } else if (!need_x && need_y) {
        out.rgb.resize(static_cast<size_t>(target_w) * target_h * 3);
        PassY(src.rgb.data(), src.w, src.h, out.rgb.data(), target_h);
    } else {
        std::vector<uint8_t> mid(static_cast<size_t>(target_w) * src.h * 3);
        PassX(src.rgb.data(), src.w, src.h, mid.data(), target_w);
        out.rgb.resize(static_cast<size_t>(target_w) * target_h * 3);
        PassY(mid.data(), target_w, src.h, out.rgb.data(), target_h);
    }
    dst = std::move(out);
}

Size2 SmartResizeQwen(int w, int h, int align, int min_pixels, int max_pixels) {
    if (w <= 0 || h <= 0 || align <= 0) return Size2{0, 0};
    if (std::max(w, h) / static_cast<double>(std::min(w, h)) > 200.0) return Size2{0, 0};
    const float wf = static_cast<float>(w), hf = static_cast<float>(h), af = static_cast<float>(align);
    int w_bar = std::max(align, static_cast<int>(std::round(wf / af)) * align);
    int h_bar = std::max(align, static_cast<int>(std::round(hf / af)) * align);
    const int64_t area = static_cast<int64_t>(h_bar) * w_bar;
    if (max_pixels > 0 && area > static_cast<int64_t>(max_pixels)) {
        const float beta = std::sqrt((hf * wf) / static_cast<float>(max_pixels));
        h_bar = std::max(align, static_cast<int>(std::floor(hf / beta / af)) * align);
        w_bar = std::max(align, static_cast<int>(std::floor(wf / beta / af)) * align);
    } else if (min_pixels > 0 && area < static_cast<int64_t>(min_pixels)) {
        const float beta = std::sqrt(static_cast<float>(min_pixels) / (hf * wf));
        h_bar = static_cast<int>(std::ceil(hf * beta / af)) * align;
        w_bar = static_cast<int>(std::ceil(wf * beta / af)) * align;
    }
    return Size2{w_bar, h_bar};
}

void ResizePadCeil(const ImageU8& src, ImageU8& dst, Size2 target) {
    if (src.w <= 0 || src.h <= 0 || target.w <= 0 || target.h <= 0) {
        dst.w = dst.h = 0;
        dst.rgb.clear();
        return;
    }
    const double r = std::min(static_cast<double>(target.w) / static_cast<double>(src.w),
                              static_cast<double>(target.h) / static_cast<double>(src.h));
    const int nw = std::min(target.w, static_cast<int>(std::ceil(static_cast<double>(src.w) * r)));
    const int nh = std::min(target.h, static_cast<int>(std::ceil(static_cast<double>(src.h) * r)));
    ImageU8 res;
    ResizeBicubic(src, res, nw, nh);
    ImageU8 out;
    out.w = target.w;
    out.h = target.h;
    if (nw == target.w && nh == target.h) {
        out.rgb = std::move(res.rgb);
    } else {
        out.rgb.assign(static_cast<size_t>(target.w) * target.h * 3, 0);
        const int left = (target.w - nw) / 2;
        const int top = (target.h - nh) / 2;
        for (int y = 0; y < nh; ++y) {
            std::memcpy(&out.rgb[(static_cast<size_t>(y + top) * target.w + left) * 3],
                        &res.rgb[static_cast<size_t>(y) * nw * 3], static_cast<size_t>(nw) * 3);
        }
    }
    dst = std::move(out);
}

bool DecodeImage(const uint8_t* data, size_t n, ImageU8& out, std::string& err) {
    int nx = 0, ny = 0, nc = 0;
    if (n == 0 || n > 0x7FFFFFFFu) {
        err = "picture is empty or too large";
        return false;
    }
    unsigned char* px = stbi_load_from_memory(data, static_cast<int>(n), &nx, &ny, &nc, 3);
    if (!px) {
        err = std::string("cannot decode picture: ") + stbi_failure_reason();
        return false;
    }
    out.w = nx;
    out.h = ny;
    out.rgb.assign(px, px + static_cast<size_t>(nx) * ny * 3);
    stbi_image_free(px);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// VisionEncoder implementation
// ---------------------------------------------------------------------------
struct VisionEncoder::Impl {
    VisionConfig cfg;
    const AceDeviceRef* dev = nullptr;
    std::shared_ptr<GgufCollection> coll;
    std::mutex mu;
    bool ready = false;

    // Host-side weights kept for preprocessing.
    std::vector<float> patch_w;  // [hidden, 3*patch*patch]
    std::vector<float> patch_b;  // [hidden]
    std::vector<float> pos;      // [pos_grid*pos_grid, hidden]
    std::vector<float> post_w, post_b;

    struct LayerDev {
        std::unique_ptr<DeviceBuffer> ln1_w, ln1_b, ln2_w, ln2_b;
        std::unique_ptr<DeviceBuffer> qkv_w, qkv_b, o_w, o_b, up_w, up_b, down_w, down_b;
    };
    std::vector<LayerDev> layers;
    std::unique_ptr<DeviceBuffer> patch_w_d, patch_b_d, post_w_d, post_b_d;
    std::unique_ptr<DeviceBuffer> mm0_w_d, mm0_b_d, mm2_w_d, mm2_b_d;

    // Reusable device workspaces (sized for cfg.max_tokens merged tokens).
    std::unique_ptr<DeviceBuffer> a_d, x_d, pos_d, h_d, qkv_d, ctx_d, tmp_d, up_d;
    std::unique_ptr<DeviceBuffer> m1_d, rows_d, cos_d, sin_d, scratch_d;
    int64_t scratch_floats = 4 * 1024 * 1024;

    ComputeModule* gemm_mod = nullptr;
    ComputeModule* add_mod = nullptr;
    ComputeModule* vision_mod = nullptr;

    Status Alloc(size_t bytes, std::unique_ptr<DeviceBuffer>* out) {
        Status st;
        *out = DeviceBuffer::Allocate(*dev, bytes, &st);
        if (!*out) return st;
        return Status::Ok();
    }

    Status CallOp(OpCode op, const void* args) {
        ComputeModule* mod = core::ModuleRegistry::Instance().ModuleForOp(op);
        if (!mod) {
            return Status::Error(StatusCode::kFailedPrecondition,
                                 std::string("missing compute module for ") + core::OpCodeName(op));
        }
        OpCall call;
        call.op = op;
        call.device = reinterpret_cast<core::DeviceHandle>(dev->handle);
        call.args = args;
        return mod->Execute(call);
    }

    Status ReadFloat(const std::string& name, int64_t expected_elems, std::vector<float>* out) {
        const GgufTensorRef* ref = coll->Tensor(name);
        if (!ref || !ref->info) {
            return Status::Error(StatusCode::kInvalidArgument, "vision mmproj missing tensor " + name);
        }
        const uint64_t n = ref->info->n_elements;
        if (expected_elems > 0 && static_cast<int64_t>(n) != expected_elems) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "vision tensor " + name + " has unexpected element count");
        }
        const size_t bytes = coll->Bytes(*ref);
        const uint8_t* data = coll->Data(*ref);
        out->resize(static_cast<size_t>(n));
        if (ref->info->type == 30) {  // BF16
            if (bytes < n * 2) {
                return Status::Error(StatusCode::kInvalidArgument, "truncated BF16 tensor " + name);
            }
            const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
            for (uint64_t i = 0; i < n; ++i) (*out)[static_cast<size_t>(i)] = Bf16ToF32(src[i]);
        } else if (ref->info->type == 0) {  // F32
            if (bytes < n * 4) {
                return Status::Error(StatusCode::kInvalidArgument, "truncated F32 tensor " + name);
            }
            std::memcpy(out->data(), data, static_cast<size_t>(n) * sizeof(float));
        } else {
            return Status::Error(StatusCode::kUnsupported,
                                 "vision tensor " + name + " has unsupported GGML type " +
                                     std::to_string(ref->info->type));
        }
        return Status::Ok();
    }

    Status UploadRawBf16(const std::string& name, int64_t rows, int64_t cols,
                         std::unique_ptr<DeviceBuffer>* out) {
        const GgufTensorRef* ref = coll->Tensor(name);
        if (!ref || !ref->info) {
            return Status::Error(StatusCode::kInvalidArgument, "vision mmproj missing tensor " + name);
        }
        if (ref->info->type != 30) {
            return Status::Error(StatusCode::kUnsupported,
                                 "vision weight " + name + " is not BF16");
        }
        const size_t bytes = coll->Bytes(*ref);
        if (bytes != static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "vision weight " + name + " has unexpected byte size");
        }
        Status st = Alloc(bytes, out);
        if (!st.ok()) return st;
        return (*out)->Upload(coll->Data(*ref), bytes);
    }

    Status UploadFloats(const std::vector<float>& v, std::unique_ptr<DeviceBuffer>* out) {
        Status st = Alloc(v.size() * sizeof(float), out);
        if (!st.ok()) return st;
        return (*out)->Upload(v.data(), v.size() * sizeof(float));
    }

    Status LoadHostWeights();
    Status EnsureDevice();
    Status RunGemm(const DeviceBuffer& x, const DeviceBuffer& w, const DeviceBuffer& bias,
                   DeviceBuffer* y, int m, int n, int k, QuantFormat fmt);
    Status EncodeLocked(const uint8_t* data, size_t n, VisionImage* out);
};

Status VisionEncoder::Impl::LoadHostWeights() {
    const VisionConfig& c = cfg;
    const int64_t W = c.hidden, F = c.ffn, P = c.patch;
    const int64_t K0 = 3 * P * P;
    std::vector<float> w0, w1;
    Status st = ReadFloat("v.patch_embd.weight", W * K0, &w0);
    if (!st.ok()) return st;
    st = ReadFloat("v.patch_embd.weight.1", W * K0, &w1);
    if (!st.ok()) return st;
    patch_w.resize(w0.size());
    for (size_t i = 0; i < w0.size(); ++i) patch_w[i] = w0[i] + w1[i];
    st = ReadFloat("v.patch_embd.bias", W, &patch_b);
    if (!st.ok()) return st;
    st = ReadFloat("v.position_embd.weight", -1, &pos);
    if (!st.ok()) return st;
    if (pos.size() != static_cast<size_t>(c.pos_grid) * c.pos_grid * c.hidden) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "vision position table size does not match grid");
    }
    st = ReadFloat("v.post_ln.weight", W, &post_w);
    if (!st.ok()) return st;
    st = ReadFloat("v.post_ln.bias", W, &post_b);
    if (!st.ok()) return st;
    // Validate the merger shapes.
    const GgufTensorRef* m0 = coll->Tensor("mm.0.weight");
    const GgufTensorRef* m2 = coll->Tensor("mm.2.weight");
    if (!m0 || !m0->info || !m2 || !m2->info) {
        return Status::Error(StatusCode::kInvalidArgument, "vision mmproj missing merger weights");
    }
    if (m0->info->dims.size() != 2 || static_cast<int>(m0->info->dims[0]) != c.merger_in ||
        m2->info->dims.size() != 2 || static_cast<int>(m2->info->dims[0]) != c.merger_hidden ||
        static_cast<int>(m2->info->dims[1]) != c.out_dim) {
        return Status::Error(StatusCode::kInvalidArgument, "vision merger weight shape mismatch");
    }
    // Validate layer tensor presence/shapes.
    for (int il = 0; il < c.depth; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        struct Req {
            const char* suffix;
            int64_t rows, cols;
        };
        const Req reqs[] = {
            {"ln1.weight", 1, W}, {"ln1.bias", 1, W},
            {"ln2.weight", 1, W}, {"ln2.bias", 1, W},
            {"attn_qkv.weight", 3 * W, W}, {"attn_qkv.bias", 1, 3 * W},
            {"attn_out.weight", W, W}, {"attn_out.bias", 1, W},
            {"ffn_up.weight", F, W}, {"ffn_up.bias", 1, F},
            {"ffn_down.weight", W, F}, {"ffn_down.bias", 1, W},
        };
        for (const Req& r : reqs) {
            const GgufTensorRef* ref = coll->Tensor(p + r.suffix);
            if (!ref || !ref->info) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "vision mmproj missing tensor " + p + r.suffix);
            }
            const int64_t expect = r.rows * r.cols;
            if (static_cast<int64_t>(ref->info->n_elements) != expect) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "vision tensor " + p + r.suffix + " has unexpected shape");
            }
        }
    }
    (void)F;
    return Status::Ok();
}

Status VisionEncoder::Impl::EnsureDevice() {
    if (ready) return Status::Ok();
    auto* reg = &core::ModuleRegistry::Instance();
    gemm_mod = reg->ModuleForOp(OpCode::kGemm);
    add_mod = reg->ModuleForOp(OpCode::kAdd);
    vision_mod = reg->ModuleForOp(OpCode::kVisionLayerNorm);
    if (!gemm_mod || !add_mod || !vision_mod) {
        return Status::Error(StatusCode::kFailedPrecondition,
                             "vision encoder requires gemm, elementwise and vision modules");
    }
    const VisionConfig& c = cfg;
    const int64_t W = c.hidden, F = c.ffn, D = c.out_dim;
    Status st = UploadFloats(patch_w, &patch_w_d);
    if (!st.ok()) return st;
    st = UploadFloats(patch_b, &patch_b_d);
    if (!st.ok()) return st;
    st = UploadFloats(post_w, &post_w_d);
    if (!st.ok()) return st;
    st = UploadFloats(post_b, &post_b_d);
    if (!st.ok()) return st;
    st = UploadRawBf16("mm.0.weight", c.merger_hidden, c.merger_in, &mm0_w_d);
    if (!st.ok()) return st;
    {
        std::vector<float> b;
        st = ReadFloat("mm.0.bias", c.merger_hidden, &b);
        if (!st.ok()) return st;
        st = UploadFloats(b, &mm0_b_d);
        if (!st.ok()) return st;
        b.clear();
        st = ReadFloat("mm.2.bias", D, &b);
        if (!st.ok()) return st;
        st = UploadFloats(b, &mm2_b_d);
        if (!st.ok()) return st;
    }
    st = UploadRawBf16("mm.2.weight", D, c.merger_hidden, &mm2_w_d);
    if (!st.ok()) return st;

    layers.resize(static_cast<size_t>(c.depth));
    for (int il = 0; il < c.depth; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        LayerDev& L = layers[static_cast<size_t>(il)];
        std::vector<float> b;
        auto upf = [&](const char* name, int64_t n, std::unique_ptr<DeviceBuffer>* dst) -> Status {
            std::vector<float> tmp;
            Status s = ReadFloat(name, n, &tmp);
            if (!s.ok()) return s;
            return UploadFloats(tmp, dst);
        };
        st = upf((p + "ln1.weight").c_str(), W, &L.ln1_w);
        if (!st.ok()) return st;
        st = upf((p + "ln1.bias").c_str(), W, &L.ln1_b);
        if (!st.ok()) return st;
        st = upf((p + "ln2.weight").c_str(), W, &L.ln2_w);
        if (!st.ok()) return st;
        st = upf((p + "ln2.bias").c_str(), W, &L.ln2_b);
        if (!st.ok()) return st;
        st = UploadRawBf16(p + "attn_qkv.weight", 3 * W, W, &L.qkv_w);
        if (!st.ok()) return st;
        st = upf((p + "attn_qkv.bias").c_str(), 3 * W, &L.qkv_b);
        if (!st.ok()) return st;
        st = UploadRawBf16(p + "attn_out.weight", W, W, &L.o_w);
        if (!st.ok()) return st;
        st = upf((p + "attn_out.bias").c_str(), W, &L.o_b);
        if (!st.ok()) return st;
        st = UploadRawBf16(p + "ffn_up.weight", F, W, &L.up_w);
        if (!st.ok()) return st;
        st = upf((p + "ffn_up.bias").c_str(), F, &L.up_b);
        if (!st.ok()) return st;
        st = UploadRawBf16(p + "ffn_down.weight", W, F, &L.down_w);
        if (!st.ok()) return st;
        st = upf((p + "ffn_down.bias").c_str(), W, &L.down_b);
        if (!st.ok()) return st;
    }

    const size_t nmax = static_cast<size_t>(c.max_tokens) * static_cast<size_t>(c.merge) *
                        static_cast<size_t>(c.merge);  // max patch tokens
    const size_t mmax = nmax / 4;
    const size_t k0 = static_cast<size_t>(3) * c.patch * c.patch;
    auto alloc = [&](size_t elems, std::unique_ptr<DeviceBuffer>* dst) -> Status {
        return Alloc(elems * sizeof(float), dst);
    };
    st = alloc(nmax * k0, &a_d);
    if (!st.ok()) return st;
    st = alloc(nmax * W, &x_d);
    if (!st.ok()) return st;
    st = alloc(nmax * W, &pos_d);
    if (!st.ok()) return st;
    st = alloc(nmax * W, &h_d);
    if (!st.ok()) return st;
    st = alloc(nmax * 3 * W, &qkv_d);
    if (!st.ok()) return st;
    st = alloc(nmax * W, &ctx_d);
    if (!st.ok()) return st;
    st = alloc(nmax * W, &tmp_d);
    if (!st.ok()) return st;
    st = alloc(nmax * F, &up_d);
    if (!st.ok()) return st;
    st = alloc(mmax * c.merger_hidden, &m1_d);
    if (!st.ok()) return st;
    st = alloc(mmax * D, &rows_d);
    if (!st.ok()) return st;
    st = alloc(nmax * static_cast<size_t>(c.head_dim / 2), &cos_d);
    if (!st.ok()) return st;
    st = alloc(nmax * static_cast<size_t>(c.head_dim / 2), &sin_d);
    if (!st.ok()) return st;
    st = alloc(static_cast<size_t>(scratch_floats), &scratch_d);
    if (!st.ok()) return st;
    ready = true;
    return Status::Ok();
}

Status VisionEncoder::Impl::RunGemm(const DeviceBuffer& x, const DeviceBuffer& w,
                                    const DeviceBuffer& bias, DeviceBuffer* y, int m, int n,
                                    int k, QuantFormat fmt) {
    core::GemmArgs ga;
    ga.x = x.handle();
    ga.weight = w.handle();
    ga.bias = bias.handle();
    ga.y = y->handle();
    ga.scratch = scratch_d->handle();
    ga.m = m;
    ga.n = n;
    ga.k = k;
    ga.scratch_elems = scratch_floats;
    ga.format = fmt;
    return CallOp(OpCode::kGemm, &ga);
}

Status VisionEncoder::Impl::EncodeLocked(const uint8_t* data, size_t n, VisionImage* out) {
    const VisionConfig& c = cfg;
    ImageU8 img;
    std::string err;
    if (!DecodeImage(data, n, img, err)) {
        return Status::Error(StatusCode::kInvalidArgument, err);
    }
    const int align = c.align();
    const int min_px = c.min_tokens * c.patch * c.patch * c.merge * c.merge;
    const int max_px = c.max_tokens * c.patch * c.patch * c.merge * c.merge;
    Size2 target = SmartResizeQwen(img.w, img.h, align, min_px, max_px);
    if (target.w <= 0 || target.h <= 0) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "picture has an unusable size or aspect ratio");
    }
    ImageU8 res;
    ResizePadCeil(img, res, target);
    const int P = c.patch, D = c.hidden, H = c.heads, HD = c.head_dim;
    const int pw = target.w / P, ph = target.h / P;
    if (pw % 2 != 0 || ph % 2 != 0 || pw <= 0 || ph <= 0) {
        return Status::Error(StatusCode::kInvalidArgument, "vision patch grid is not merge-aligned");
    }
    const int N = pw * ph;
    const int M = N / 4;
    if (N > c.max_tokens * c.merge * c.merge) {
        return Status::Error(StatusCode::kInvalidArgument, "picture exceeds vision token budget");
    }
    const int nbx = pw / 2;
    const int K0 = 3 * P * P;

    std::vector<int> ty(static_cast<size_t>(N)), tx(static_cast<size_t>(N));
    for (int t = 0; t < N; ++t) {
        const int b = t / 4, r = t % 4;
        ty[static_cast<size_t>(t)] = 2 * (b / nbx) + r / 2;
        tx[static_cast<size_t>(t)] = 2 * (b % nbx) + r % 2;
    }

    // Patchify in merge-block order, normalised to the model's image stats.
    std::vector<float> A(static_cast<size_t>(N) * K0);
    float lut[3][256];
    for (int ch = 0; ch < 3; ++ch) {
        for (int v = 0; v < 256; ++v) {
            const float a = static_cast<float>(v) / 255.0f;
            lut[ch][v] = (a - c.mean[ch]) / c.stdv[ch];
        }
    }
    const size_t plane = static_cast<size_t>(target.w) * target.h;
    for (int t = 0; t < N; ++t) {
        float* a = &A[static_cast<size_t>(t) * K0];
        const int py = ty[static_cast<size_t>(t)], px = tx[static_cast<size_t>(t)];
        for (int ch = 0; ch < 3; ++ch) {
            for (int ky = 0; ky < P; ++ky) {
                const size_t row = static_cast<size_t>(py * P + ky) * target.w + px * P;
                for (int kx = 0; kx < P; ++kx) {
                    const size_t idx = (row + kx) * 3 + ch;
                    a[ch * P * P + ky * P + kx] = lut[ch][res.rgb[idx]];
                }
            }
        }
    }
    (void)plane;

    // Bilinear-resized position embedding (align corners) per patch token.
    std::vector<float> pos_add(static_cast<size_t>(N) * D);
    {
        const int G = c.pos_grid;
        float sfx = static_cast<float>(pw) / G, sfy = static_cast<float>(ph) / G;
        if (pw > 1 && G > 1) sfx = static_cast<float>(pw - 1) / (G - 1);
        if (ph > 1 && G > 1) sfy = static_cast<float>(ph - 1) / (G - 1);
        for (int t = 0; t < N; ++t) {
            const float fy = static_cast<float>(ty[static_cast<size_t>(t)]) / sfy;
            const float fx = static_cast<float>(tx[static_cast<size_t>(t)]) / sfx;
            int y0 = static_cast<int>(std::floor(fy)), x0 = static_cast<int>(std::floor(fx));
            int y1 = y0 + 1, x1 = x0 + 1;
            y0 = std::max(0, std::min(y0, G - 1));
            y1 = std::max(0, std::min(y1, G - 1));
            x0 = std::max(0, std::min(x0, G - 1));
            x1 = std::max(0, std::min(x1, G - 1));
            const float dy = std::max(0.0f, std::min(fy - static_cast<float>(y0), 1.0f));
            const float dx = std::max(0.0f, std::min(fx - static_cast<float>(x0), 1.0f));
            const float* a = &pos[(static_cast<size_t>(y0) * G + x0) * D];
            const float* b = &pos[(static_cast<size_t>(y0) * G + x1) * D];
            const float* cc = &pos[(static_cast<size_t>(y1) * G + x0) * D];
            const float* d = &pos[(static_cast<size_t>(y1) * G + x1) * D];
            float* xr = &pos_add[static_cast<size_t>(t) * D];
            for (int i = 0; i < D; ++i) {
                xr[i] = a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) +
                        cc[i] * (1 - dx) * dy + d[i] * dx * dy;
            }
        }
    }

    // 2D rotary tables: pair j of a head rotates with the row for j < HD/4
    // and with the column for the rest.
    const int half = HD / 2, quarter = HD / 4;
    std::vector<float> rcos(static_cast<size_t>(N) * half), rsin(static_cast<size_t>(N) * half);
    {
        const float theta_scale = std::pow(10000.0f, -2.0f / static_cast<float>(half));
        std::vector<float> inv_freq(static_cast<size_t>(quarter));
        float th = 1.0f;
        for (int j = 0; j < quarter; ++j) {
            inv_freq[static_cast<size_t>(j)] = th;
            th *= theta_scale;
        }
        for (int t = 0; t < N; ++t) {
            for (int j = 0; j < half; ++j) {
                const float p = static_cast<float>(j < quarter ? ty[static_cast<size_t>(t)]
                                                               : tx[static_cast<size_t>(t)]);
                const float ang = p * inv_freq[static_cast<size_t>(j % quarter)];
                rcos[static_cast<size_t>(t) * half + j] = std::cos(ang);
                rsin[static_cast<size_t>(t) * half + j] = std::sin(ang);
            }
        }
    }

    Status st = EnsureDevice();
    if (!st.ok()) return st;
    st = a_d->Upload(A.data(), A.size() * sizeof(float));
    if (!st.ok()) return st;
    st = pos_d->Upload(pos_add.data(), pos_add.size() * sizeof(float));
    if (!st.ok()) return st;
    st = cos_d->Upload(rcos.data(), rcos.size() * sizeof(float));
    if (!st.ok()) return st;
    st = sin_d->Upload(rsin.data(), rsin.size() * sizeof(float));
    if (!st.ok()) return st;

    // Patch embedding + position table.
    st = RunGemm(*a_d, *patch_w_d, *patch_b_d, x_d.get(), N, D, K0, QuantFormat::kF32);
    if (!st.ok()) return st;
    {
        core::AddArgs aa;
        aa.a = x_d->handle();
        aa.b = pos_d->handle();
        aa.out = x_d->handle();
        aa.n = static_cast<int64_t>(N) * D;
        st = CallOp(OpCode::kAdd, &aa);
        if (!st.ok()) return st;
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    for (int il = 0; il < c.depth; ++il) {
        LayerDev& L = layers[static_cast<size_t>(il)];
        {
            core::VisionLayerNormArgs ln;
            ln.x = x_d->handle();
            ln.y = h_d->handle();
            ln.weight = L.ln1_w->handle();
            ln.bias = L.ln1_b->handle();
            ln.rows = N;
            ln.dim = D;
            ln.eps = c.eps;
            st = CallOp(OpCode::kVisionLayerNorm, &ln);
            if (!st.ok()) return st;
        }
        st = RunGemm(*h_d, *L.qkv_w, *L.qkv_b, qkv_d.get(), N, 3 * D, D, QuantFormat::kBF16);
        if (!st.ok()) return st;
        {
            core::VisionRoPEArgs rp;
            rp.qkv = qkv_d->handle();
            rp.cos_tab = cos_d->handle();
            rp.sin_tab = sin_d->handle();
            rp.rows = N;
            rp.dim = D;
            rp.heads = H;
            rp.head_dim = HD;
            st = CallOp(OpCode::kVisionRoPE, &rp);
            if (!st.ok()) return st;
        }
        {
            core::VisionAttentionArgs at;
            at.qkv = qkv_d->handle();
            at.out = ctx_d->handle();
            at.rows = N;
            at.heads = H;
            at.head_dim = HD;
            at.scale = scale;
            st = CallOp(OpCode::kVisionAttention, &at);
            if (!st.ok()) return st;
        }
        st = RunGemm(*ctx_d, *L.o_w, *L.o_b, tmp_d.get(), N, D, D, QuantFormat::kBF16);
        if (!st.ok()) return st;
        {
            core::AddArgs aa;
            aa.a = x_d->handle();
            aa.b = tmp_d->handle();
            aa.out = x_d->handle();
            aa.n = static_cast<int64_t>(N) * D;
            st = CallOp(OpCode::kAdd, &aa);
            if (!st.ok()) return st;
        }
        {
            core::VisionLayerNormArgs ln;
            ln.x = x_d->handle();
            ln.y = h_d->handle();
            ln.weight = L.ln2_w->handle();
            ln.bias = L.ln2_b->handle();
            ln.rows = N;
            ln.dim = D;
            ln.eps = c.eps;
            st = CallOp(OpCode::kVisionLayerNorm, &ln);
            if (!st.ok()) return st;
        }
        st = RunGemm(*h_d, *L.up_w, *L.up_b, up_d.get(), N, c.ffn, D, QuantFormat::kBF16);
        if (!st.ok()) return st;
        {
            core::VisionGeluArgs ga;
            ga.x = up_d->handle();
            ga.n = static_cast<int64_t>(N) * c.ffn;
            st = CallOp(OpCode::kVisionGelu, &ga);
            if (!st.ok()) return st;
        }
        st = RunGemm(*up_d, *L.down_w, *L.down_b, tmp_d.get(), N, D, c.ffn, QuantFormat::kBF16);
        if (!st.ok()) return st;
        {
            core::AddArgs aa;
            aa.a = x_d->handle();
            aa.b = tmp_d->handle();
            aa.out = x_d->handle();
            aa.n = static_cast<int64_t>(N) * D;
            st = CallOp(OpCode::kAdd, &aa);
            if (!st.ok()) return st;
        }
    }

    // Post norm and 2x2 merger.
    {
        core::VisionLayerNormArgs ln;
        ln.x = x_d->handle();
        ln.y = h_d->handle();
        ln.weight = post_w_d->handle();
        ln.bias = post_b_d->handle();
        ln.rows = N;
        ln.dim = D;
        ln.eps = c.eps;
        st = CallOp(OpCode::kVisionLayerNorm, &ln);
        if (!st.ok()) return st;
    }
    st = RunGemm(*h_d, *mm0_w_d, *mm0_b_d, m1_d.get(), M, c.merger_hidden, c.merger_in,
                 QuantFormat::kBF16);
    if (!st.ok()) return st;
    {
        core::VisionGeluArgs ga;
        ga.x = m1_d->handle();
        ga.n = static_cast<int64_t>(M) * c.merger_hidden;
        st = CallOp(OpCode::kVisionGelu, &ga);
        if (!st.ok()) return st;
    }
    st = RunGemm(*m1_d, *mm2_w_d, *mm2_b_d, rows_d.get(), M, c.out_dim, c.merger_hidden,
                 QuantFormat::kBF16);
    if (!st.ok()) return st;

    out->gh = ph;
    out->gw = pw;
    out->rows.resize(static_cast<size_t>(M) * c.out_dim);
    st = rows_d->Download(out->rows.data(), out->rows.size() * sizeof(float));
    if (!st.ok()) return st;
    return Status::Ok();
}

core::Result<std::unique_ptr<VisionEncoder>> VisionEncoder::Create(const std::string& path,
                                                                   const AceDeviceRef& dev) {
    auto coll_res = GgufCollection::Open(path);
    if (!coll_res.ok()) return coll_res.status();
    auto enc = std::unique_ptr<VisionEncoder>(new VisionEncoder());
    enc->impl_ = std::make_unique<Impl>();
    Impl& I = *enc->impl_;
    I.dev = &dev;
    I.coll = std::shared_ptr<GgufCollection>(std::move(coll_res.value()));
    const GgufCollection& coll = *I.coll;
    const GgufValue* arch = coll.Get("general.architecture");
    if (!arch || arch->AsStr() != "clip") {
        return Status::Error(StatusCode::kInvalidArgument,
                             "mmproj is not a clip vision projector: " + path);
    }
    const GgufValue* has_v = coll.Get("clip.has_vision_encoder");
    if (!has_v || !has_v->AsBool()) {
        return Status::Error(StatusCode::kInvalidArgument, "mmproj has no vision encoder");
    }
    const GgufValue* proj = coll.Get("clip.projector_type");
    if (!proj || proj->AsStr() != "qwen3vl_merger") {
        return Status::Error(StatusCode::kUnsupported,
                             "unsupported vision projector type (expected qwen3vl_merger)");
    }
    const GgufValue* use_gelu = coll.Get("clip.use_gelu");
    if (use_gelu && !use_gelu->AsBool()) {
        return Status::Error(StatusCode::kUnsupported, "vision projector does not use tanh GELU");
    }
    auto need_u32 = [&](const char* key, int* out) -> bool {
        const GgufValue* v = coll.Get(key);
        if (!v) return false;
        *out = static_cast<int>(v->AsU64());
        return *out > 0;
    };
    VisionConfig& c = I.cfg;
    if (!need_u32("clip.vision.block_count", &c.depth) ||
        !need_u32("clip.vision.embedding_length", &c.hidden) ||
        !need_u32("clip.vision.attention.head_count", &c.heads) ||
        !need_u32("clip.vision.feed_forward_length", &c.ffn) ||
        !need_u32("clip.vision.patch_size", &c.patch) ||
        !need_u32("clip.vision.projection_dim", &c.out_dim)) {
        return Status::Error(StatusCode::kInvalidArgument, "mmproj vision config is incomplete");
    }
    int merge = 2;
    if (const GgufValue* v = coll.Get("clip.vision.spatial_merge_size")) {
        merge = static_cast<int>(v->AsU64());
    }
    if (merge != 2) {
        return Status::Error(StatusCode::kUnsupported, "vision spatial merge size must be 2");
    }
    c.merge = merge;
    if (c.hidden % c.heads != 0) {
        return Status::Error(StatusCode::kInvalidArgument, "vision hidden/heads mismatch");
    }
    c.head_dim = c.hidden / c.heads;
    if (c.head_dim % 4 != 0) {
        return Status::Error(StatusCode::kUnsupported, "vision head_dim must be a multiple of 4");
    }
    if (const GgufValue* v = coll.Get("clip.vision.attention.layer_norm_epsilon")) {
        c.eps = v->AsF32();
    }
    auto read_stats = [&](const char* key, float dst[3]) -> bool {
        const GgufValue* v = coll.Get(key);
        if (!v || !v->IsArray() || v->arr.size() != 3) return false;
        for (int i = 0; i < 3; ++i) dst[i] = v->arr[static_cast<size_t>(i)].AsF32();
        return true;
    };
    if (!read_stats("clip.vision.image_mean", c.mean) ||
        !read_stats("clip.vision.image_std", c.stdv)) {
        return Status::Error(StatusCode::kInvalidArgument, "mmproj vision image stats missing");
    }
    const GgufTensorRef* pos_ref = coll.Tensor("v.position_embd.weight");
    if (!pos_ref || !pos_ref->info || pos_ref->info->dims.size() != 2) {
        return Status::Error(StatusCode::kInvalidArgument, "mmproj position table missing");
    }
    const uint64_t pos_rows = pos_ref->info->dims[1];
    int grid = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pos_rows))));
    if (static_cast<uint64_t>(grid) * grid != pos_rows) {
        return Status::Error(StatusCode::kInvalidArgument, "mmproj position grid is not square");
    }
    c.pos_grid = grid;
    c.merger_in = c.hidden * c.merge * c.merge;
    const GgufTensorRef* mm0 = coll.Tensor("mm.0.weight");
    if (!mm0 || !mm0->info || mm0->info->dims.size() != 2) {
        return Status::Error(StatusCode::kInvalidArgument, "mmproj merger mm.0 missing");
    }
    c.merger_hidden = static_cast<int>(mm0->info->dims[1]);
    c.min_tokens = 8;
    c.max_tokens = 1024;
    c.image_token_id = 248056;
    c.vision_start_token_id = 248053;
    c.vision_end_token_id = 248054;
    Status st = I.LoadHostWeights();
    if (!st.ok()) return st;
    return enc;
}

VisionEncoder::~VisionEncoder() = default;

const VisionConfig& VisionEncoder::config() const {
    static const VisionConfig kDefault;
    return impl_ ? impl_->cfg : kDefault;
}

core::Status VisionEncoder::EncodeImage(const uint8_t* data, size_t n, VisionImage* out) {
    if (!impl_ || !out) {
        return Status::Error(StatusCode::kInvalidArgument, "vision encoder is not initialized");
    }
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->EncodeLocked(data, n, out);
}

core::Status VisionEncoder::EncodeFile(const std::string& path, VisionImage* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return Status::Error(StatusCode::kNotFound, "cannot open picture: " + path);
    }
    std::vector<uint8_t> buf;
    uint8_t tmp[1 << 16];
    size_t k;
    while ((k = std::fread(tmp, 1, sizeof(tmp), f)) > 0) buf.insert(buf.end(), tmp, tmp + k);
    std::fclose(f);
    return EncodeImage(buf.data(), buf.size(), out);
}

// ---------------------------------------------------------------------------
// Qwen M-RoPE table
// ---------------------------------------------------------------------------
core::Status BuildQwenMropeTable(const std::vector<int32_t>& ids,
                                 const std::vector<std::pair<int32_t, int32_t>>& grids,
                                 int32_t image_token_id, int32_t max_positions,
                                 std::vector<int32_t>* table) {
    const int n = static_cast<int>(ids.size());
    if (n <= 0 || max_positions <= 0 || !table) {
        return Status::Error(StatusCode::kInvalidArgument, "invalid mrope arguments");
    }
    std::vector<int32_t> p0(static_cast<size_t>(n)), p1(static_cast<size_t>(n)),
        p2(static_cast<size_t>(n));
    int next = 0;
    size_t k = 0;
    for (int i = 0; i < n;) {
        if (ids[static_cast<size_t>(i)] != image_token_id) {
            p0[static_cast<size_t>(i)] = next;
            p1[static_cast<size_t>(i)] = next;
            p2[static_cast<size_t>(i)] = next;
            ++next;
            ++i;
            continue;
        }
        int j = i;
        while (j < n && ids[static_cast<size_t>(j)] == image_token_id) ++j;
        if (k >= grids.size()) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "prompt has more image runs than pictures");
        }
        const int lh = grids[k].first / 2, lw = grids[k].second / 2;
        if (j - i != lh * lw) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "image placeholder count does not match picture tokens");
        }
        for (int r = 0; r < lh; ++r) {
            for (int cc = 0; cc < lw; ++cc) {
                const size_t idx = static_cast<size_t>(i + r * lw + cc);
                p0[idx] = next;
                p1[idx] = next + r;
                p2[idx] = next + cc;
            }
        }
        next += std::max(lh, lw);
        i = j;
        ++k;
    }
    if (k != grids.size()) {
        return Status::Error(StatusCode::kInvalidArgument,
                             "prompt has fewer image runs than pictures");
    }
    const int delta = next - n;
    table->assign(static_cast<size_t>(max_positions) * 3, 0);
    for (int i = 0; i < max_positions; ++i) {
        int32_t a, b, cc;
        if (i < n) {
            a = p0[static_cast<size_t>(i)];
            b = p1[static_cast<size_t>(i)];
            cc = p2[static_cast<size_t>(i)];
        } else {
            a = b = cc = i + delta;
        }
        if (a < 0 || b < 0 || cc < 0 || a >= max_positions || b >= max_positions ||
            cc >= max_positions) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "mrope position exceeds the model context");
        }
        (*table)[static_cast<size_t>(i) * 3 + 0] = a;
        (*table)[static_cast<size_t>(i) * 3 + 1] = b;
        (*table)[static_cast<size_t>(i) * 3 + 2] = cc;
    }
    return Status::Ok();
}

}  // namespace agserve::runtime
