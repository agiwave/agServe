// Embedding module: token id -> hidden state lookup from (quantized) vocab matrix.
#include <ace.h>

#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

ACE_KERNEL(ags_embedding_lookup,
    float ags_embed_elem(unsigned char* Wq, int nb, int row, int e, int fmt) {
        if (fmt == 0) {
            int base = (row * nb + (e >> 5)) * 34;
            int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int q = (((int)Wq[base + 2 + (e & 31)]) ^ 128) - 128;
            return d * (float)q;
        }
        if (fmt == 1) {
            int l = e & 31;
            int base = (row * nb + (e >> 5)) * 18;
            int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int q = (((int)Wq[base + 2 + (l & 15)]) >> ((l >> 4) * 4)) & 15;
            return d * (float)(q - 8);
        }
        if (fmt == 5) {
            int l = e & 31;
            int base = (row * nb + (e >> 5)) * 22;
            int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            int qh = (int)Wq[base + 2 + (l >> 3)] >> (l & 7);
            int lo = (((int)Wq[base + 6 + (l & 15)]) >> ((l >> 4) * 4)) & 15;
            int q = lo | ((qh & 1) << 4);
            return d * (float)(q - 16);
        }
        int kk = e & 255;
        int j = kk >> 5;
        int l0 = kk & 31;
        if (fmt == 2) {
            int g = j >> 1;
            int nib = j & 1;
            int base = (row * nb + (e >> 8)) * 144;
            int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
            int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            float dmin = k_f16_to_f32((unsigned short)mb);
            int sc;
            int mn;
            if (j < 4) {
                sc = ((int)Wq[base + 4 + j]) & 63;
                mn = ((int)Wq[base + 8 + j]) & 63;
            } else {
                sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
                mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
            }
            int qb = (int)Wq[base + 16 + 32 * g + l0];
            int q = (qb >> (nib * 4)) & 15;
            return d * (float)sc * (float)q - dmin * (float)mn;
        }
        if (fmt == 3) {
            int g = j >> 1;
            int nib = j & 1;
            int base = (row * nb + (e >> 8)) * 176;
            int hb = (int)Wq[base + 0] | ((int)Wq[base + 1] << 8);
            int mb = (int)Wq[base + 2] | ((int)Wq[base + 3] << 8);
            float d = k_f16_to_f32((unsigned short)hb);
            float dmin = k_f16_to_f32((unsigned short)mb);
            int sc;
            int mn;
            if (j < 4) {
                sc = ((int)Wq[base + 4 + j]) & 63;
                mn = ((int)Wq[base + 8 + j]) & 63;
            } else {
                sc = (((int)Wq[base + 8 + j]) & 15) | ((((int)Wq[base + j]) >> 6) << 4);
                mn = (((int)Wq[base + 8 + j]) >> 4) | ((((int)Wq[base + 4 + j]) >> 6) << 4);
            }
            int ql = (int)Wq[base + 48 + 32 * g + l0];
            int qh = (int)Wq[base + 16 + l0];
            int q = ((ql >> (nib * 4)) & 15) + (((qh >> j) & 1) * 16);
            return d * (float)sc * (float)q - dmin * (float)mn;
        }
        int nseg = j >> 2;
        int seg = j & 3;
        int si = nseg * 8 + seg * 2 + ((l0 >> 4) & 1);
        int base = (row * nb + (e >> 8)) * 210;
        int hb = (int)Wq[base + 208] | ((int)Wq[base + 209] << 8);
        float d = k_f16_to_f32((unsigned short)hb);
        int sb = (int)Wq[base + 192 + si];
        int sc = (sb ^ 128) - 128;
        int ql = (int)Wq[base + nseg * 64 + (seg & 1) * 32 + l0];
        int qh = (int)Wq[base + 128 + nseg * 32 + l0];
        int q = (((ql >> ((seg >> 1) * 4)) & 15) | (((qh >> (seg * 2)) & 3) << 4));
        return d * (float)sc * (float)(q - 32);
    }
    void ags_embedding_lookup(int n_tokens, int dim, int nb, int fmt, int* ids,
                              unsigned char* Wq, ACE_T* out) {
        int total = n_tokens * dim;
        int gid = GID;
        if (gid >= total) return;
        int m = gid / dim;
        int d = gid - m * dim;
        int row = ids[m];
        out[gid] = k_from_float(ags_embed_elem(Wq, nb, row, d, fmt));
    }
)

ACE_KERNEL(ags_embedding_f32,
    void ags_embedding_f32(int n_tokens, int dim, int* ids, ACE_T* W, ACE_T* out) {
        int total = n_tokens * dim;
        int gid = GID;
        if (gid >= total) return;
        int m = gid / dim;
        int d = gid - m * dim;
        int row = ids[m];
        out[gid] = k_from_float(k_to_float(W[row * dim + d]));
    }
)

ACE_KERNEL_MIXED(ags_embedding_f16,
    void ags_embedding_f16(int n_tokens, int dim, int* ids, ACE_T2* W, ACE_T* out) {
        int total = n_tokens * dim;
        int gid = GID;
        if (gid >= total) return;
        int m = gid / dim;
        int d = gid - m * dim;
        int row = ids[m];
        out[gid] = k_from_float(k_to_float2(W[row * dim + d]));
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::EmbeddingArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::QuantFormat;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class EmbeddingModule final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"embedding", "embedding", {OpCode::kEmbedding}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op != OpCode::kEmbedding) {
            return Status::Error(StatusCode::kInvalidArgument, "embedding module: unexpected op");
        }
        const auto* args = static_cast<const EmbeddingArgs*>(call.args);
        if (!args || !args->token_ids || !args->weight || !args->out ||
            args->n_tokens <= 0 || args->dim <= 0 || args->vocab <= 0) {
            return Status::Error(StatusCode::kInvalidArgument, "embedding module: invalid args");
        }
        int n_tokens = static_cast<int>(args->n_tokens);
        int dim = static_cast<int>(args->dim);
        int fmt = -1;
        switch (args->format) {
            case QuantFormat::kQ8_0: fmt = 0; break;
            case QuantFormat::kQ4_0: fmt = 1; break;
            case QuantFormat::kQ4_K: fmt = 2; break;
            case QuantFormat::kQ5_K: fmt = 3; break;
            case QuantFormat::kQ6_K: fmt = 4; break;
            case QuantFormat::kQ5_0: fmt = 5; break;
            default: break;
        }
        ace_buffer_t ids = AceBuffer(args->token_ids);
        ace_buffer_t w = AceBuffer(args->weight);
        ace_buffer_t out = AceBuffer(args->out);
        ace_device_t dev = AceDevice(call.device);
        size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(dim);

        ace_error_t err = ACE_ERROR;
        if (args->format == QuantFormat::kF32) {
            void* kargs[] = {&n_tokens, &dim, ids, w, out};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
            err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_embedding_f32(), ACE_DTYPE_FLOAT32,
                               total, 256, kargs, sizes, 5);
        } else if (args->format == QuantFormat::kF16) {
            void* kargs[] = {&n_tokens, &dim, ids, w, out};
            int sizes[] = {sizeof(int), sizeof(int), 0, 0, 0};
            err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_embedding_f16(), ACE_DTYPE_FLOAT32,
                               total, 256, kargs, sizes, 5, ACE_DTYPE_FLOAT16);
        } else {
            if (fmt < 0) {
                return Status::Error(StatusCode::kUnsupported,
                                     "embedding module: unsupported weight format");
            }
            int nb = (fmt >= 2 && fmt <= 4) ? (dim >> 8) : ((dim + 31) >> 5);
            if (fmt >= 2 && fmt <= 4 && (dim % 256) != 0) {
                return Status::Error(StatusCode::kInvalidArgument,
                                     "embedding module: K-quant requires dim multiple of 256");
            }
            void* kargs[] = {&n_tokens, &dim, &nb, &fmt, ids, w, out};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
            err = LaunchKernelAsync(dev, call.stream, _ace_get_ags_embedding_lookup(), ACE_DTYPE_FLOAT32,
                               total, 256, kargs, sizes, 7);
        }
        return CheckAce(err, "embedding launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(EmbeddingModule)
