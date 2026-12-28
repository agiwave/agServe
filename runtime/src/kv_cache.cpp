#include "kv_cache.h"

#include <algorithm>

namespace agserve::runtime {

int PagedKVCache::max_blocks_per_seq(int max_positions) const {
    if (block_size_ <= 0) return 0;
    int needed = (max_positions + block_size_ - 1) / block_size_;
    return std::min(needed, num_blocks_);
}

core::Status PagedKVCache::Init(const Model& model, PlacementMode placement,
                                const std::vector<const AceDeviceRef*>& devices,
                                int block_size, int num_blocks) {
    if (block_size <= 0 || num_blocks <= 0) {
        return core::Status::Error(core::StatusCode::kInvalidArgument, "invalid KV cache size");
    }
    block_size_ = block_size;
    num_blocks_ = num_blocks;
    n_layers_ = model.config.n_layers;
    layers_.clear();
    layers_.resize(static_cast<size_t>(n_layers_));
    const int ndev = static_cast<int>(devices.size());
    const int head_dim = model.config.head_dim;

    for (int l = 0; l < n_layers_; ++l) {
        if (placement == PlacementMode::kTensorShard) {
            if (model.config.n_kv_heads % ndev != 0) {
                return core::Status::Error(core::StatusCode::kInvalidArgument,
                                           "KV shard requires ndev dividing n_kv_heads");
            }
            int local_kv = model.config.n_kv_heads / ndev;
            for (int d = 0; d < ndev; ++d) {
                KVShard shard;
                shard.device = d;
                shard.n_kv_heads = local_kv;
                size_t bytes = static_cast<size_t>(num_blocks) * block_size * local_kv *
                               head_dim * sizeof(float);
                core::Status st;
                shard.k = DeviceBuffer::Allocate(*devices[static_cast<size_t>(d)], bytes, &st);
                if (!shard.k) return st;
                shard.v = DeviceBuffer::Allocate(*devices[static_cast<size_t>(d)], bytes, &st);
                if (!shard.v) return st;
                auto kst = shard.k->Zero();
                if (!kst.ok()) return kst;
                auto vst = shard.v->Zero();
                if (!vst.ok()) return vst;
                layers_[static_cast<size_t>(l)].push_back(std::move(shard));
            }
        } else {
            int dev = placement == PlacementMode::kLayerPipeline
                          ? l * ndev / n_layers_
                          : 0;
            int last_dev = placement == PlacementMode::kLayerPipeline ? ndev - 1 : 0;
            (void)last_dev;
            KVShard shard;
            shard.device = dev;
            shard.n_kv_heads = model.config.n_kv_heads;
            size_t bytes = static_cast<size_t>(num_blocks) * block_size * shard.n_kv_heads *
                           head_dim * sizeof(float);
            core::Status st;
            shard.k = DeviceBuffer::Allocate(*devices[static_cast<size_t>(dev)], bytes, &st);
            if (!shard.k) return st;
            shard.v = DeviceBuffer::Allocate(*devices[static_cast<size_t>(dev)], bytes, &st);
            if (!shard.v) return st;
            auto kst = shard.k->Zero();
            if (!kst.ok()) return kst;
            auto vst = shard.v->Zero();
            if (!vst.ok()) return vst;
            layers_[static_cast<size_t>(l)].push_back(std::move(shard));
        }
    }
    Reset();
    return core::Status::Ok();
}

void PagedKVCache::Reset() {
    free_blocks_.clear();
    free_blocks_.reserve(static_cast<size_t>(num_blocks_));
    for (int i = num_blocks_ - 1; i >= 0; --i) free_blocks_.push_back(i);
}

int PagedKVCache::AllocBlock() {
    if (free_blocks_.empty()) return -1;
    int id = free_blocks_.back();
    free_blocks_.pop_back();
    return id;
}

void PagedKVCache::FreeBlock(int id) {
    if (id >= 0 && id < num_blocks_) free_blocks_.push_back(id);
}

const KVShard* PagedKVCache::ShardFor(int layer, int device) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size())) return nullptr;
    for (const auto& s : layers_[static_cast<size_t>(layer)]) {
        if (s.device == device) return &s;
    }
    return nullptr;
}

}  // namespace agserve::runtime
