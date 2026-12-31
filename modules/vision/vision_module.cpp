// Vision encoder module: LayerNorm, tanh-GELU, 2D rotary, global attention
// and embedding-row override used by the Qwen3-VL style vision tower.
#include <ace.h>

#include <cstdint>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// LayerNorm: y[r, j] = (x[r, j] - mean) / sqrt(var + eps) * w[j] + b[j].
ACE_KERNEL(ags_vision_layernorm,
    void ags_vision_layernorm(int rows, int dim, float eps, ACE_T* x, ACE_T* y,
                              ACE_T* w, ACE_T* b) {
        int r = GID;
        if (r >= rows) return;
        int base = r * dim;
        float sum = 0.0f;
        for (int i = 0; i < dim; i++) sum += k_to_float(x[base + i]);
        float mean = sum / (float)dim;
        float var = 0.0f;
        for (int i = 0; i < dim; i++) {
            float d = k_to_float(x[base + i]) - mean;
            var += d * d;
        }
        float scale = krsqrt(var / (float)dim + eps);
        for (int i = 0; i < dim; i++) {
            float v = (k_to_float(x[base + i]) - mean) * scale;
            y[base + i] = k_from_float(v * k_to_float(w[i]) + k_to_float(b[i]));
        }
    }
)

// Tanh GELU in place: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))).
ACE_KERNEL(ags_vision_gelu,
    void ags_vision_gelu(int n, ACE_T* x) {
        int g = GID;
        if (g >= n) return;
        float v = k_to_float(x[g]);
        float inner = 0.7978845608028654f * v * (1.0f + 0.044715f * v * v);
        float a = inner;
        if (a < 0.0f) a = -a;
        float e = kexp(-2.0f * a);
        float th = (1.0f - e) / (1.0f + e);
        if (inner < 0.0f) th = -th;
        x[g] = k_from_float(0.5f * v * (1.0f + th));
    }
)

// Half-split 2D rotary on the Q and K thirds of qkv [rows, 3*dim].
ACE_KERNEL(ags_vision_rope,
    void ags_vision_rope(int rows, int dim, int heads, int head_dim, ACE_T* qkv,
                         ACE_T* cos_tab, ACE_T* sin_tab) {
        int half = head_dim / 2;
        int total = rows * 2 * heads * half;
        int g = GID;
        if (g >= total) return;
        int j = g % half;
        int t = g / half;
        int hh = t % heads;
        t = t / heads;
        int part = t % 2;
        int r = t / 2;
        int base = r * 3 * dim + part * dim + hh * head_dim;
        float c = k_to_float(cos_tab[r * half + j]);
        float s = k_to_float(sin_tab[r * half + j]);
        float a = k_to_float(qkv[base + j]);
        float b = k_to_float(qkv[base + j + half]);
        qkv[base + j] = k_from_float(a * c - b * s);
        qkv[base + j + half] = k_from_float(a * s + b * c);
    }
)

// Global bidirectional attention over fused qkv [rows, 3*dim].
ACE_KERNEL(ags_vision_attention,
    void ags_vision_attention(int rows, int heads, int head_dim, float scale,
                              ACE_T* qkv, ACE_T* out) {
        int total = rows * heads;
        int gid = GID;
        if (gid >= total) return;
        int hh = gid % heads;
        int i = gid / heads;
        int dim = heads * head_dim;
        int qbase = i * 3 * dim + hh * head_dim;
        int kbase = dim + hh * head_dim;
        int vbase = 2 * dim + hh * head_dim;
        int stride = 3 * dim;
        float acc[128];
        for (int d = 0; d < head_dim; d++) acc[d] = 0.0f;
        float m_max = -1.0e30f;
        float l = 0.0f;
        for (int j = 0; j < rows; j++) {
            int kb = j * stride + kbase;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += k_to_float(qkv[qbase + d]) * k_to_float(qkv[kb + d]);
            }
            dot *= scale;
            int vb = j * stride + vbase;
            if (dot > m_max) {
                float alpha = kexp(m_max - dot);
                l = l * alpha + 1.0f;
                for (int d = 0; d < head_dim; d++) {
                    acc[d] = acc[d] * alpha + k_to_float(qkv[vb + d]);
                }
                m_max = dot;
            } else {
                float wgt = kexp(dot - m_max);
                l += wgt;
                for (int d = 0; d < head_dim; d++) {
                    acc[d] += wgt * k_to_float(qkv[vb + d]);
                }
            }
        }
        float inv = 1.0f / l;
        int obase = i * dim + hh * head_dim;
        for (int d = 0; d < head_dim; d++) {
            out[obase + d] = k_from_float(acc[d] * inv);
        }
    }
)

// Embedding-row override: x[r, :] = override[rows_idx[r], :] for rows_idx[r] >= 0.
ACE_KERNEL(ags_vision_embed_override,
    void ags_vision_embed_override(int m, int dim, ACE_T* x, ACE_T* override_data,
                                   int* rows_idx) {
        int g = GID;
        if (g >= m * dim) return;
        int r = g / dim;
        int row = rows_idx[r];
        if (row >= 0) {
            x[g] = override_data[row * dim + (g - r * dim)];
        }
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::core::VisionAttentionArgs;
using agserve::core::VisionEmbedOverrideArgs;
using agserve::core::VisionGeluArgs;
using agserve::core::VisionLayerNormArgs;
using agserve::core::VisionRoPEArgs;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class VisionModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"vision", "vision",
                          {OpCode::kVisionLayerNorm, OpCode::kVisionGelu, OpCode::kVisionRoPE,
                           OpCode::kVisionAttention, OpCode::kVisionEmbedOverride}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op == OpCode::kVisionLayerNorm) return ExecuteLayerNorm(call);
        if (call.op == OpCode::kVisionGelu) return ExecuteGelu(call);
        if (call.op == OpCode::kVisionRoPE) return ExecuteRoPE(call);
        if (call.op == OpCode::kVisionAttention) return ExecuteAttention(call);
        if (call.op == OpCode::kVisionEmbedOverride) return ExecuteEmbedOverride(call);
        return Status::Error(StatusCode::kInvalidArgument, "vision module: unexpected op");
    }

private:
    Status ExecuteLayerNorm(const OpCall& call) {
        const auto* args = static_cast<const VisionLayerNormArgs*>(call.args);
        if (!args || !args->x || !args->y || !args->weight || !args->bias ||
            args->rows <= 0 || args->dim <= 0) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "vision module: invalid layernorm args");
        }
        int rows = static_cast<int>(args->rows);
        int dim = static_cast<int>(args->dim);
        float eps = args->eps;
        void* kargs[] = {&rows, &dim, &eps, AceBuffer(args->x), AceBuffer(args->y),
                         AceBuffer(args->weight), AceBuffer(args->bias)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(float), 0, 0, 0, 0};
        ace_error_t err = LaunchKernelAsync(
            AceDevice(call.device), call.stream, _ace_get_ags_vision_layernorm(),
            ACE_DTYPE_FLOAT32, static_cast<size_t>(rows), 256, kargs, sizes, 7);
        return CheckAce(err, "vision layernorm launch");
    }

    Status ExecuteGelu(const OpCall& call) {
        const auto* args = static_cast<const VisionGeluArgs*>(call.args);
        if (!args || !args->x || args->n <= 0) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "vision module: invalid gelu args");
        }
        int n = static_cast<int>(args->n);
        void* kargs[] = {&n, AceBuffer(args->x)};
        int sizes[] = {sizeof(int), 0};
        ace_error_t err = LaunchKernelAsync(
            AceDevice(call.device), call.stream, _ace_get_ags_vision_gelu(),
            ACE_DTYPE_FLOAT32, static_cast<size_t>(n), 256, kargs, sizes, 2);
        return CheckAce(err, "vision gelu launch");
    }

    Status ExecuteRoPE(const OpCall& call) {
        const auto* args = static_cast<const VisionRoPEArgs*>(call.args);
        if (!args || !args->qkv || !args->cos_tab || !args->sin_tab || args->rows <= 0 ||
            args->dim <= 0 || args->heads <= 0 || args->head_dim <= 0 ||
            (args->head_dim % 2) != 0) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "vision module: invalid rope args");
        }
        int rows = static_cast<int>(args->rows);
        int dim = static_cast<int>(args->dim);
        int heads = args->heads;
        int head_dim = args->head_dim;
        void* kargs[] = {&rows, &dim, &heads, &head_dim, AceBuffer(args->qkv),
                         AceBuffer(args->cos_tab), AceBuffer(args->sin_tab)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
        size_t total = static_cast<size_t>(rows) * 2 * static_cast<size_t>(heads) *
                       static_cast<size_t>(head_dim / 2);
        ace_error_t err = LaunchKernelAsync(
            AceDevice(call.device), call.stream, _ace_get_ags_vision_rope(),
            ACE_DTYPE_FLOAT32, total, 256, kargs, sizes, 7);
        return CheckAce(err, "vision rope launch");
    }

    Status ExecuteAttention(const OpCall& call) {
        const auto* args = static_cast<const VisionAttentionArgs*>(call.args);
        if (!args || !args->qkv || !args->out || args->rows <= 0 || args->heads <= 0 ||
            args->head_dim <= 0 || args->head_dim > 128) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "vision module: invalid attention args");
        }
        int rows = static_cast<int>(args->rows);
        int heads = args->heads;
        int head_dim = args->head_dim;
        float scale = args->scale;
        void* kargs[] = {&rows, &heads, &head_dim, &scale, AceBuffer(args->qkv),
                         AceBuffer(args->out)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(float), 0, 0};
        ace_error_t err = LaunchKernelAsync(
            AceDevice(call.device), call.stream, _ace_get_ags_vision_attention(),
            ACE_DTYPE_FLOAT32, static_cast<size_t>(rows) * static_cast<size_t>(heads), 256,
            kargs, sizes, 6);
        return CheckAce(err, "vision attention launch");
    }

    Status ExecuteEmbedOverride(const OpCall& call) {
        const auto* args = static_cast<const VisionEmbedOverrideArgs*>(call.args);
        if (!args || !args->x || !args->override_data || !args->rows_idx ||
            args->m <= 0 || args->dim <= 0) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "vision module: invalid embed override args");
        }
        int m = static_cast<int>(args->m);
        int dim = static_cast<int>(args->dim);
        void* kargs[] = {&m, &dim, AceBuffer(args->x), AceBuffer(args->override_data),
                         AceBuffer(args->rows_idx)};
        int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
        ace_error_t err = LaunchKernelAsync(
            AceDevice(call.device), call.stream, _ace_get_ags_vision_embed_override(),
            ACE_DTYPE_FLOAT32, static_cast<size_t>(m) * static_cast<size_t>(dim), 256,
            kargs, sizes, 5);
        return CheckAce(err, "vision embed override launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(VisionModule)
