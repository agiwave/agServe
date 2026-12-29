#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "agserve/core/status.h"
#include "agserve/core/types.h"

namespace agserve::runtime {

struct GgufReader;

struct GgufValue {
    uint32_t type = 0;
    uint32_t array_type = 0;
    uint64_t u64 = 0;
    int64_t i64 = 0;
    double f64 = 0.0;
    std::string str;
    std::vector<GgufValue> arr;

    bool IsArray() const { return type == 9; }
    uint64_t AsU64() const;
    int64_t AsI64() const;
    double AsF64() const;
    float AsF32() const;
    bool AsBool() const;
    const std::string& AsStr() const;
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;  // ggml order: dims[0] is innermost (row length)
    uint32_t type = 0;
    uint64_t offset = 0;         // relative to data section start
    uint64_t n_elements = 1;
};

class GgufFile {
public:
    static core::Result<std::unique_ptr<GgufFile>> Open(const std::string& path);
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const GgufValue* Get(const std::string& key) const;
    const GgufTensorInfo* Tensor(const std::string& name) const;
    const uint8_t* TensorData(const GgufTensorInfo& info) const;
    size_t TensorBytes(const GgufTensorInfo& info) const;
    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, GgufValue>& metadata() const { return kv_; }

private:
    GgufFile() = default;
    bool Parse();
    bool ReadValue(GgufReader& reader, uint32_t type, GgufValue* out);

    const uint8_t* map_ = nullptr;
    size_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    std::map<std::string, GgufValue> kv_;
    std::vector<GgufTensorInfo> tensors_;
    std::map<std::string, size_t> tensor_index_;
};

// GGML tensor type helpers.
bool GgmlTypeToQuant(uint32_t ggml_type, core::QuantFormat* out);
bool GgmlTypeBytes(uint32_t ggml_type, uint64_t n_elements, size_t* out_bytes);
// Bytes needed for one row of `cols` elements (cols is the innermost GGML dim).
bool GgmlTypeRowBytes(uint32_t ggml_type, uint64_t cols, size_t* out_bytes);
const char* GgmlTypeName(uint32_t ggml_type);

// A tensor located in one shard of a (possibly split) GGUF model.
struct GgufTensorRef {
    const GgufFile* file = nullptr;
    const GgufTensorInfo* info = nullptr;
};

// Multi-shard GGUF model view: merges metadata (from the first shard) and
// tensor directories of all shards into one virtual file. Shards are found
// next to `path` either by split metadata or, for a directory path, by
// scanning every *.gguf header for a matching split set.
class GgufCollection {
public:
    static core::Result<std::unique_ptr<GgufCollection>> Open(const std::string& path);
    ~GgufCollection();

    const GgufValue* Get(const std::string& key) const;
    const GgufTensorRef* Tensor(const std::string& name) const;
    const uint8_t* Data(const GgufTensorRef& ref) const;
    size_t Bytes(const GgufTensorRef& ref) const;
    const std::vector<GgufTensorRef>& tensors() const { return tensors_; }
    const GgufFile* primary() const { return files_.empty() ? nullptr : files_[0].get(); }

private:
    GgufCollection() = default;
    std::vector<std::unique_ptr<GgufFile>> files_;
    std::vector<GgufTensorRef> tensors_;
    std::map<std::string, size_t> index_;
};

}  // namespace agserve::runtime
