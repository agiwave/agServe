// DFlash2 drafter module: grouped dynamic convolution, ring-context block
// attention, in-place RoPE, context ring store and tap packing kernels.
#include <ace.h>

#include <cstdint>
#include <memory>

#include "agserve/core/backend/ace_bridge.h"
#include "agserve/core/module.h"
#include "agserve/core/op.h"
#include "agserve/core/registry.h"

// Grouped dynamic convolution: kernel size 2, groups = dim / group_size.
ACE_KERNEL(ags_dflash_conv,
    void ags_dflash_conv(int rows, int dim, int ks, int group_size, int groups,
                         int dyn_stride, int dyn_off, int base_off, ACE_T* x,
                         ACE_T* dyn, ACE_T* base, ACE_T* out) {
        int g = GID;
        if (g >= rows * dim) return;
        int i = g / dim;
        int c = g - i * dim;
        int grp = c / group_size;
        float sum = 0.0f;
        for (int o = 0; o < ks; o++) {
            if (i >= o) {
                float b = k_to_float(base[base_off + o * dim + c]);
                float d = k_to_float(dyn[i * dyn_stride + dyn_off + o * groups + grp]);
                float xv = k_to_float(x[(i - o) * dim + c]);
                sum += (b + d) * xv;
            }
        }
        out[g] = k_from_float(sum);
    }
)

// Draft block attention over a ring context plus the current causal block.
ACE_KERNEL(ags_dflash_attention,
    void ags_dflash_attention(int rows, int n_heads, int n_kv_heads, int head_dim,
                              int ring, int ctx_len, int window, int block_pos0,
                              int causal, ACE_T* q, ACE_T* k_blk, ACE_T* v_blk,
                              ACE_T* k_ring, ACE_T* v_ring, ACE_T* out) {
        int total = rows * n_heads;
        int gid = GID;
        if (gid >= total) return;
        int h = gid % n_heads;
        int i = gid / n_heads;
        int grp = n_heads / n_kv_heads;
        int kvh = h / grp;
        int pos = block_pos0 + i;
        int qbase = (i * n_heads + h) * head_dim;
        float acc[256];
        for (int d = 0; d < head_dim; d++) acc[d] = 0.0f;
        float m_max = -1.0e30f;
        float l = 0.0f;
        float scale = 1.0f / ksqrt((float)head_dim);
        int lo = pos - window + 1;
        if (lo < 0) lo = 0;
        int hi = ctx_len;
        if (hi > pos) hi = pos;
        int ring_mask = ring - 1;
        int ring_base = kvh * ring * head_dim;
        for (int j = lo; j < hi; j++) {
            int slot = j & ring_mask;
            int kbase = ring_base + slot * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += k_to_float(q[qbase + d]) * k_to_float(k_ring[kbase + d]);
            }
            dot *= scale;
            if (dot > m_max) {
                float alpha = kexp(m_max - dot);
                l = l * alpha + 1.0f;
                for (int d = 0; d < head_dim; d++) {
                    acc[d] = acc[d] * alpha + k_to_float(v_ring[kbase + d]);
                }
                m_max = dot;
            } else {
                float wgt = kexp(dot - m_max);
                l += wgt;
                for (int d = 0; d < head_dim; d++) {
                    acc[d] += wgt * k_to_float(v_ring[kbase + d]);
                }
            }
        }
        int jb_hi = rows;
        if (causal != 0) jb_hi = i + 1;
        for (int j = 0; j < jb_hi; j++) {
            int visible = 1;
            if (causal == 0) {
                int diff = pos - (block_pos0 + j);
                if (diff < 0) diff = -diff;
                if (diff >= window) visible = 0;
            }
            if (visible != 0) {
                int kbase = (j * n_kv_heads + kvh) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dot += k_to_float(q[qbase + d]) * k_to_float(k_blk[kbase + d]);
                }
                dot *= scale;
                if (dot > m_max) {
                    float alpha = kexp(m_max - dot);
                    l = l * alpha + 1.0f;
                    for (int d = 0; d < head_dim; d++) {
                        acc[d] = acc[d] * alpha + k_to_float(v_blk[kbase + d]);
                    }
                    m_max = dot;
                } else {
                    float wgt = kexp(dot - m_max);
                    l += wgt;
                    for (int d = 0; d < head_dim; d++) {
                        acc[d] += wgt * k_to_float(v_blk[kbase + d]);
                    }
                }
            }
        }
        float inv = 1.0f / l;
        for (int d = 0; d < head_dim; d++) {
            out[qbase + d] = k_from_float(acc[d] * inv);
        }
    }
)

// In-place half-split RoPE using per-row cos/sin tables.
ACE_KERNEL(ags_dflash_rope,
    void ags_dflash_rope(int rows, int heads, int head_dim, ACE_T* x,
                         ACE_T* cos_tab, ACE_T* sin_tab) {
        int half = head_dim / 2;
        int total = rows * heads * half;
        int g = GID;
        if (g >= total) return;
        int i = g % half;
        int t = g / half;
        int h = t % heads;
        int r = t / heads;
        int base = (r * heads + h) * head_dim;
        float c = k_to_float(cos_tab[r * half + i]);
        float s = k_to_float(sin_tab[r * half + i]);
        float va = k_to_float(x[base + i]);
        float vb = k_to_float(x[base + half + i]);
        x[base + i] = k_from_float(va * c - vb * s);
        x[base + half + i] = k_from_float(va * s + vb * c);
    }
)

// Context ring store: ring[slot = position % ring] = new row.
ACE_KERNEL(ags_dflash_kv_store,
    void ags_dflash_kv_store(int rows, int n_kv_heads, int head_dim, int ring,
                             ACE_T* k_new, ACE_T* v_new, ACE_T* k_ring,
                             ACE_T* v_ring, int* positions) {
        int total = rows * n_kv_heads * head_dim;
        int g = GID;
        if (g >= total) return;
        int d = g % head_dim;
        int t = g / head_dim;
        int kvh = t % n_kv_heads;
        int r = t / n_kv_heads;
        int slot = positions[r] % ring;
        int src = (r * n_kv_heads + kvh) * head_dim + d;
        int dst = (kvh * ring + slot) * head_dim + d;
        k_ring[dst] = k_new[src];
        v_ring[dst] = v_new[src];
    }
)

// Tap pack: [n_taps, src_rows, dim] rows [src_row0, src_row0+rows) -> [rows, n_taps, dim].
ACE_KERNEL(ags_dflash_tap_pack,
    void ags_dflash_tap_pack(int rows, int n_taps, int dim, int src_rows,
                             int src_row0, ACE_T* src, ACE_T* dst) {
        int total = rows * n_taps * dim;
        int g = GID;
        if (g >= total) return;
        int c = g % dim;
        int t = g / dim;
        int tp = t % n_taps;
        int r = t / n_taps;
        int src_idx = (tp * src_rows + src_row0 + r) * dim + c;
        dst[g] = src[src_idx];
    }
)

namespace {

using agserve::core::ComputeModule;
using agserve::core::DflashAttentionArgs;
using agserve::core::DflashConvArgs;
using agserve::core::DflashKVStoreArgs;
using agserve::core::DflashRoPEArgs;
using agserve::core::DflashTapPackArgs;
using agserve::core::ModuleInfo;
using agserve::core::OpCall;
using agserve::core::OpCode;
using agserve::core::Status;
using agserve::core::StatusCode;
using agserve::modules::AceBuffer;
using agserve::modules::AceDevice;
using agserve::modules::CheckAce;
using agserve::modules::LaunchKernelAsync;

class Dflash2Module final : public ComputeModule {
public:
    ModuleInfo info() const override {
        return ModuleInfo{"dflash2", "dflash2",
                          {OpCode::kDflashConv, OpCode::kDflashAttention, OpCode::kDflashRoPE,
                           OpCode::kDflashKVStore, OpCode::kDflashTapPack}};
    }

    Status Execute(const OpCall& call) override {
        if (call.op == OpCode::kDflashConv) return ExecuteConv(call);
        if (call.op == OpCode::kDflashAttention) return ExecuteAttention(call);
        if (call.op == OpCode::kDflashRoPE) return ExecuteRoPE(call);
        if (call.op == OpCode::kDflashKVStore) return ExecuteKVStore(call);
        if (call.op == OpCode::kDflashTapPack) return ExecuteTapPack(call);
        return Status::Error(StatusCode::kInvalidArgument, "dflash2 module: unexpected op");
    }

private:
    Status ExecuteConv(const OpCall& call) {
        const auto* args = static_cast<const DflashConvArgs*>(call.args);
        if (!args || !args->x || !args->dyn || !args->base || !args->out || args->rows <= 0 ||
            args->dim <= 0 || args->kernel <= 0 || args->group_size <= 0 ||
            (args->dim % args->group_size) != 0) {
            return Status::Error(StatusCode::kInvalidArgument, "dflash2 module: invalid conv args");
        }
        int rows = static_cast<int>(args->rows);
        int dim = static_cast<int>(args->dim);
        int ks = args->kernel;
        int group_size = args->group_size;
        int groups = dim / group_size;
        int dyn_stride = args->dyn_stride;
        int dyn_off = args->dyn_off;
        int base_off = args->base_off;
        void* kargs[] = {&rows, &dim, &ks, &group_size, &groups, &dyn_stride, &dyn_off,
                         &base_off, AceBuffer(args->x), AceBuffer(args->dyn),
                         AceBuffer(args->base), AceBuffer(args->out)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                       sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0};
        ace_error_t err = LaunchKernelAsync(
            AceDevice(call.device), call.stream, _ace_get_ags_dflash_conv(), ACE_DTYPE_FLOAT32,
            static_cast<size_t>(rows) * static_cast<size_t>(dim), 256, kargs, sizes, 12);
        return CheckAce(err, "dflash conv launch");
    }

    Status ExecuteAttention(const OpCall& call) {
        const auto* args = static_cast<const DflashAttentionArgs*>(call.args);
        if (!args || !args->q || !args->k_blk || !args->v_blk || !args->k_ring ||
            !args->v_ring || !args->out || args->rows <= 0 || args->n_heads <= 0 ||
            args->n_kv_heads <= 0 || args->head_dim <= 0 || args->head_dim > 256 ||
            args->ring <= 0 || args->window <= 0) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "dflash2 module: invalid attention args");
        }
        int rows = static_cast<int>(args->rows);
        int n_heads = args->n_heads;
        int n_kv_heads = args->n_kv_heads;
        int head_dim = args->head_dim;
        int ring = args->ring;
        int ctx_len = args->ctx_len;
        int window = args->window;
        int block_pos0 = args->block_pos0;
        int causal = args->causal;
        void* kargs[] = {&rows, &n_heads, &n_kv_heads, &head_dim, &ring, &ctx_len, &window,
                         &block_pos0, &causal, AceBuffer(args->q), AceBuffer(args->k_blk),
                         AceBuffer(args->v_blk), AceBuffer(args->k_ring),
                         AceBuffer(args->v_ring), AceBuffer(args->out)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                       sizeof(int), sizeof(int), sizeof(int), sizeof(int),
                       0, 0, 0, 0, 0, 0};
        ace_error_t err = LaunchKernelAsync(
            AceDevice(call.device), call.stream, _ace_get_ags_dflash_attention(),
            ACE_DTYPE_FLOAT32, static_cast<size_t>(rows) * static_cast<size_t>(n_heads), 256,
            kargs, sizes, 15);
        return CheckAce(err, "dflash attention launch");
    }

    Status ExecuteRoPE(const OpCall& call) {
        const auto* args = static_cast<const DflashRoPEArgs*>(call.args);
        if (!args || !args->x || !args->cos_tab || !args->sin_tab || args->rows <= 0 ||
            args->heads <= 0 || args->head_dim <= 0 || (args->head_dim % 2) != 0) {
            return Status::Error(StatusCode::kInvalidArgument, "dflash2 module: invalid rope args");
        }
        int rows = static_cast<int>(args->rows);
        int heads = args->heads;
        int head_dim = args->head_dim;
        void* kargs[] = {&rows, &heads, &head_dim, AceBuffer(args->x),
                         AceBuffer(args->cos_tab), AceBuffer(args->sin_tab)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0};
        size_t total = static_cast<size_t>(rows) * static_cast<size_t>(heads) *
                       static_cast<size_t>(head_dim / 2);
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream,
                                            _ace_get_ags_dflash_rope(), ACE_DTYPE_FLOAT32, total,
                                            256, kargs, sizes, 6);
        return CheckAce(err, "dflash rope launch");
    }

    Status ExecuteKVStore(const OpCall& call) {
        const auto* args = static_cast<const DflashKVStoreArgs*>(call.args);
        if (!args || !args->k_new || !args->v_new || !args->k_ring || !args->v_ring ||
            !args->positions || args->rows <= 0 || args->n_kv_heads <= 0 ||
            args->head_dim <= 0 || args->ring <= 0) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "dflash2 module: invalid kv store args");
        }
        int rows = static_cast<int>(args->rows);
        int n_kv_heads = args->n_kv_heads;
        int head_dim = args->head_dim;
        int ring = args->ring;
        void* kargs[] = {&rows, &n_kv_heads, &head_dim, &ring, AceBuffer(args->k_new),
                         AceBuffer(args->v_new), AceBuffer(args->k_ring),
                         AceBuffer(args->v_ring), AceBuffer(args->positions)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0};
        size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_kv_heads) *
                       static_cast<size_t>(head_dim);
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream,
                                            _ace_get_ags_dflash_kv_store(), ACE_DTYPE_FLOAT32,
                                            total, 256, kargs, sizes, 9);
        return CheckAce(err, "dflash kv store launch");
    }

    Status ExecuteTapPack(const OpCall& call) {
        const auto* args = static_cast<const DflashTapPackArgs*>(call.args);
        if (!args || !args->src || !args->dst || args->rows <= 0 || args->n_taps <= 0 ||
            args->dim <= 0 || args->src_rows <= 0 || args->src_row0 < 0 ||
            args->src_row0 + args->rows > args->src_rows) {
            return Status::Error(StatusCode::kInvalidArgument,
                                 "dflash2 module: invalid tap pack args");
        }
        int rows = static_cast<int>(args->rows);
        int n_taps = args->n_taps;
        int dim = args->dim;
        int src_rows = args->src_rows;
        int src_row0 = args->src_row0;
        void* kargs[] = {&rows, &n_taps, &dim, &src_rows, &src_row0, AceBuffer(args->src),
                         AceBuffer(args->dst)};
        int sizes[] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int), sizeof(int), 0, 0};
        size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_taps) *
                       static_cast<size_t>(dim);
        ace_error_t err = LaunchKernelAsync(AceDevice(call.device), call.stream,
                                            _ace_get_ags_dflash_tap_pack(), ACE_DTYPE_FLOAT32,
                                            total, 256, kargs, sizes, 7);
        return CheckAce(err, "dflash tap pack launch");
    }
};

}  // namespace

AGSERVE_REGISTER_MODULE(Dflash2Module)
