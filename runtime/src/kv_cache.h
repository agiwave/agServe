#pragma once

#include <memory>
#include <vector>

#include "ace_context.h"
#include "agserve/core/status.h"
#include "model.h"

namespace agserve::runtime {

struct KVShard {
    int device = 0;
    int n_kv_heads = 0;
    std::unique_ptr<DeviceBuffer> k;
    std::unique_ptr<DeviceBuffer> v;
};

// Paged KV cache with a shared block pool across layers and devices.
// A block id indexes the same page slot in every layer's cache buffer.
class PagedKVCache {
public:
    PagedKVCache() = default;

    core::Status Init(const Model& model, PlacementMode placement,
                      const std::vector<const AceDeviceRef*>& devices, int block_size,
                      int num_blocks);

    int block_size() const { return block_size_; }
    int num_blocks() const { return num_blocks_; }
    int free_blocks() const { return static_cast<int>(free_blocks_.size()); }
    int max_blocks_per_seq(int max_positions) const;

    int AllocBlock();
    void FreeBlock(int id);
    void Reset();

    // For a layer, returns the cache shard served by device `device_index`
    // (selected device index, not batch-local).
    const KVShard* ShardFor(int layer, int device) const;

private:
    int block_size_ = 16;
    int num_blocks_ = 0;
    int n_layers_ = 0;
    std::vector<std::vector<KVShard>> layers_;
    std::vector<int> free_blocks_;
};

}  // namespace agserve::runtime
