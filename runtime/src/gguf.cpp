#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <algorithm>
#include <set>

namespace agserve::runtime {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF"

}  // namespace

struct GgufReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool Read(void* dst, size_t n) {
        if (n > size || pos > size - n) return false;
        std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
    template <typename T>
    bool ReadPod(T* out) {
        return Read(out, sizeof(T));
    }
    bool ReadString(std::string* out) {
        uint64_t len = 0;
        if (!ReadPod(&len)) return false;
        if (len > size - pos) return false;
        out->assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }
};

namespace {

const char* TypeName(uint32_t type) {
    static const char* kNames[] = {
        "F32", "F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
    };
    return type < 8 ? kNames[type] : "?";
}

}  // namespace

uint64_t GgufValue::AsU64() const {
    switch (type) {
        case 0: case 2: case 4: case 7: case 10: return u64;
        case 1: case 3: case 5: case 11: return static_cast<uint64_t>(i64);
        case 6: case 12: return static_cast<uint64_t>(f64);
        default: return 0;
    }
}

int64_t GgufValue::AsI64() const {
    switch (type) {
        case 0: case 2: case 4: case 7: case 10: return static_cast<int64_t>(u64);
        case 1: case 3: case 5: case 11: return i64;
        case 6: case 12: return static_cast<int64_t>(f64);
        default: return 0;
    }
}

double GgufValue::AsF64() const {
    if (type == 6 || type == 12) return f64;
    if (type == 0 || type == 2 || type == 4 || type == 7 || type == 10) {
        return static_cast<double>(u64);
    }
    return static_cast<double>(i64);
}

float GgufValue::AsF32() const { return static_cast<float>(AsF64()); }

bool GgufValue::AsBool() const {
    if (type == 7) return u64 != 0;
    return AsI64() != 0;
}

const std::string& GgufValue::AsStr() const { return str; }

bool GgmlTypeToQuant(uint32_t ggml_type, core::QuantFormat* out) {
    switch (ggml_type) {
        case 0: *out = core::QuantFormat::kF32; return true;
        case 1: *out = core::QuantFormat::kF16; return true;
        case 2: *out = core::QuantFormat::kQ4_0; return true;
        case 6: *out = core::QuantFormat::kQ5_0; return true;
        case 8: *out = core::QuantFormat::kQ8_0; return true;
        case 12: *out = core::QuantFormat::kQ4_K; return true;
        case 13: *out = core::QuantFormat::kQ5_K; return true;
        case 14: *out = core::QuantFormat::kQ6_K; return true;
        case 20: *out = core::QuantFormat::kIQ4_NL; return true;
        case 23: *out = core::QuantFormat::kIQ4_XS; return true;
        case 30: *out = core::QuantFormat::kBF16; return true;
        default: return false;
    }
}

bool GgmlTypeBytes(uint32_t ggml_type, uint64_t n_elements, size_t* out_bytes) {
    uint64_t block_elems = 1;
    uint64_t block_bytes = 1;
    switch (ggml_type) {
        case 0: block_elems = 1; block_bytes = 4; break;       // F32
        case 1: block_elems = 1; block_bytes = 2; break;       // F16
        case 2: block_elems = 32; block_bytes = 18; break;     // Q4_0
        case 6: block_elems = 32; block_bytes = 22; break;     // Q5_0
        case 8: block_elems = 32; block_bytes = 34; break;     // Q8_0
        case 12: block_elems = 256; block_bytes = 144; break;  // Q4_K
        case 13: block_elems = 256; block_bytes = 176; break;  // Q5_K
        case 14: block_elems = 256; block_bytes = 210; break;  // Q6_K
        case 20: block_elems = 32; block_bytes = 18; break;    // IQ4_NL
        case 23: block_elems = 256; block_bytes = 136; break;  // IQ4_XS
        case 30: block_elems = 1; block_bytes = 2; break;      // BF16
        default: return false;
    }
    if (n_elements % block_elems != 0) return false;
    *out_bytes = static_cast<size_t>((n_elements / block_elems) * block_bytes);
    return true;
}

bool GgmlTypeRowBytes(uint32_t ggml_type, uint64_t cols, size_t* out_bytes) {
    return GgmlTypeBytes(ggml_type, cols, out_bytes);
}

const char* GgmlTypeName(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 20: return "IQ4_NL";
        case 23: return "IQ4_XS";
        case 30: return "BF16";
        default: return TypeName(ggml_type);
    }
}

GgufFile::~GgufFile() {
    if (map_) {
        munmap(const_cast<uint8_t*>(map_), file_size_);
        map_ = nullptr;
    }
}

core::Result<std::unique_ptr<GgufFile>> GgufFile::Open(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return core::Status::Error(core::StatusCode::kIOError, "cannot open model file: " + path);
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return core::Status::Error(core::StatusCode::kIOError, "cannot stat model file: " + path);
    }
    void* mapped = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return core::Status::Error(core::StatusCode::kIOError, "mmap failed: " + path);
    }
    auto file = std::unique_ptr<GgufFile>(new GgufFile());
    file->map_ = static_cast<const uint8_t*>(mapped);
    file->file_size_ = static_cast<size_t>(st.st_size);
    if (!file->Parse()) {
        return core::Status::Error(core::StatusCode::kInvalidArgument,
                                   "invalid or unsupported GGUF file: " + path);
    }
    return file;
}

bool GgufFile::ReadValue(GgufReader& r, uint32_t type, GgufValue* out) {
    out->type = type;
    switch (type) {
        case 0: { uint8_t v; if (!r.ReadPod(&v)) return false; out->u64 = v; return true; }
        case 1: { int8_t v; if (!r.ReadPod(&v)) return false; out->i64 = v; return true; }
        case 2: { uint16_t v; if (!r.ReadPod(&v)) return false; out->u64 = v; return true; }
        case 3: { int16_t v; if (!r.ReadPod(&v)) return false; out->i64 = v; return true; }
        case 4: { uint32_t v; if (!r.ReadPod(&v)) return false; out->u64 = v; return true; }
        case 5: { int32_t v; if (!r.ReadPod(&v)) return false; out->i64 = v; return true; }
        case 6: { float v; if (!r.ReadPod(&v)) return false; out->f64 = v; return true; }
        case 7: { uint8_t v; if (!r.ReadPod(&v)) return false; out->u64 = v ? 1 : 0; return true; }
        case 8: return r.ReadString(&out->str);
        case 9: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!r.ReadPod(&elem_type) || !r.ReadPod(&count)) return false;
            if (count > (1ull << 28)) return false;
            out->array_type = elem_type;
            out->arr.resize(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                if (!ReadValue(r, elem_type, &out->arr[static_cast<size_t>(i)])) return false;
            }
            return true;
        }
        case 10: { uint64_t v; if (!r.ReadPod(&v)) return false; out->u64 = v; return true; }
        case 11: { int64_t v; if (!r.ReadPod(&v)) return false; out->i64 = v; return true; }
        case 12: { double v; if (!r.ReadPod(&v)) return false; out->f64 = v; return true; }
        default: return false;
    }
}

bool GgufFile::Parse() {
    GgufReader r{map_, file_size_, 0};
    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!r.ReadPod(&magic) || magic != kGgufMagic) return false;
    if (!r.ReadPod(&version) || version < 2 || version > 3) return false;
    if (!r.ReadPod(&tensor_count) || !r.ReadPod(&kv_count)) return false;
    if (tensor_count > (1ull << 20) || kv_count > (1ull << 20)) return false;

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!r.ReadString(&key) || !r.ReadPod(&type)) return false;
        GgufValue value;
        if (!ReadValue(r, type, &value)) return false;
        kv_[key] = std::move(value);
    }

    uint64_t alignment = 32;
    if (auto it = kv_.find("general.alignment"); it != kv_.end()) {
        alignment = it->second.AsU64();
        if (alignment == 0) alignment = 32;
    }

    tensors_.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo info;
        if (!r.ReadString(&info.name)) return false;
        uint32_t n_dims = 0;
        if (!r.ReadPod(&n_dims) || n_dims == 0 || n_dims > 8) return false;
        info.dims.resize(n_dims);
        info.n_elements = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.ReadPod(&info.dims[d])) return false;
            info.n_elements *= info.dims[d];
        }
        if (!r.ReadPod(&info.type) || !r.ReadPod(&info.offset)) return false;
        tensor_index_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    uint64_t pos = r.pos;
    uint64_t aligned = ((pos + alignment - 1) / alignment) * alignment;
    if (aligned > file_size_) return false;
    data_offset_ = aligned;

    for (const auto& info : tensors_) {
        size_t bytes = 0;
        if (!GgmlTypeBytes(info.type, info.n_elements, &bytes)) {
            // Unknown/unsupported type: leave byte validation to load time; keep
            // metadata visible so callers can report a precise error.
            continue;
        }
        if (info.offset > file_size_ - data_offset_ ||
            bytes > file_size_ - data_offset_ - info.offset) {
            return false;
        }
    }
    return true;
}

const GgufValue* GgufFile::Get(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

const GgufTensorInfo* GgufFile::Tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t* GgufFile::TensorData(const GgufTensorInfo& info) const {
    return map_ + data_offset_ + info.offset;
}

size_t GgufFile::TensorBytes(const GgufTensorInfo& info) const {
    size_t bytes = 0;
    if (!GgmlTypeBytes(info.type, info.n_elements, &bytes)) return 0;
    return bytes;
}

// ---------------------------------------------------------------------------
// GgufCollection: multi-shard GGUF model view
// ---------------------------------------------------------------------------

GgufCollection::~GgufCollection() = default;

const GgufValue* GgufCollection::Get(const std::string& key) const {
    const GgufFile* f = primary();
    return f ? f->Get(key) : nullptr;
}

const GgufTensorRef* GgufCollection::Tensor(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* GgufCollection::Data(const GgufTensorRef& ref) const {
    return ref.file->TensorData(*ref.info);
}

size_t GgufCollection::Bytes(const GgufTensorRef& ref) const {
    return ref.file->TensorBytes(*ref.info);
}

namespace {

int SplitNo(const GgufFile& f) {
    if (const GgufValue* v = f.Get("split.no")) return static_cast<int>(v->AsI64());
    return 0;
}

int SplitCount(const GgufFile& f) {
    if (const GgufValue* v = f.Get("split.count")) return static_cast<int>(v->AsI64());
    return 1;
}

bool FileIsGguf(const std::string& path) {
    if (path.size() < 5 || path.compare(path.size() - 5, 5, ".gguf") != 0) return false;
    return true;
}

std::vector<std::string> ListGgufFiles(const std::string& dir) {
    std::vector<std::string> out;
    DIR* d = opendir(dir.c_str());
    if (!d) return out;
    while (dirent* e = readdir(d)) {
        std::string name = e->d_name;
        if (!FileIsGguf(name)) continue;
        out.push_back((dir == "/" ? "" : dir) + "/" + name);
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

std::string DirName(const std::string& path) {
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

}  // namespace

core::Result<std::unique_ptr<GgufCollection>> GgufCollection::Open(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) {
        return core::Status::Error(core::StatusCode::kIOError, "cannot stat model path: " + path);
    }
    std::string dir = path;
    std::vector<std::string> candidates;
    if (S_ISDIR(st.st_mode)) {
        dir = path;
        candidates = ListGgufFiles(dir);
    } else {
        dir = DirName(path);
        candidates = ListGgufFiles(dir);
    }
    if (candidates.empty()) {
        return core::Status::Error(core::StatusCode::kIOError, "no .gguf files under: " + dir);
    }
    // Open headers of the shard set. For a file path, prefer the given file as
    // shard 0; otherwise select the split.no==0 qwen4exp shard (or the first
    // standalone file).
    auto collection = std::unique_ptr<GgufCollection>(new GgufCollection());
    struct Header {
        std::string path;
        std::unique_ptr<GgufFile> file;
        int split_no = 0;
        int split_count = 1;
        bool is_qwen4 = false;
        std::string arch;
    };
    std::vector<Header> headers;
    // Avoid opening huge unrelated files unnecessarily: parse only header is
    // not available, so mmap is cheap (virtual memory) and headers are tiny.
    for (const auto& c : candidates) {
        auto r = GgufFile::Open(c);
        if (!r.ok()) continue;
        Header h;
        h.path = c;
        h.file = std::move(r.value());
        h.split_no = SplitNo(*h.file);
        h.split_count = SplitCount(*h.file);
        const GgufValue* arch = h.file->Get("general.architecture");
        h.arch = arch ? arch->AsStr() : "";
        h.is_qwen4 = h.arch == "qwen4exp";
        headers.push_back(std::move(h));
    }
    if (headers.empty()) {
        return core::Status::Error(core::StatusCode::kInvalidArgument, "no readable GGUF file under: " + dir);
    }
    // Choose shard 0.
    int start_idx = -1;
    if (S_ISDIR(st.st_mode)) {
        // Prefer a qwen4exp split.no==0 shard, else any split.no==0, else first.
        for (size_t i = 0; i < headers.size(); ++i) {
            if (headers[i].is_qwen4 && headers[i].split_no == 0) { start_idx = static_cast<int>(i); break; }
        }
        if (start_idx < 0) {
            for (size_t i = 0; i < headers.size(); ++i) {
                if (headers[i].split_no == 0) { start_idx = static_cast<int>(i); break; }
            }
        }
        if (start_idx < 0) start_idx = 0;
    } else {
        for (size_t i = 0; i < headers.size(); ++i) {
            if (headers[i].path == path) { start_idx = static_cast<int>(i); break; }
        }
        if (start_idx < 0) start_idx = 0;
    }
    int split_count = headers[static_cast<size_t>(start_idx)].split_count;
    bool start_is_qwen4 = headers[static_cast<size_t>(start_idx)].is_qwen4;
    std::vector<int> chosen_index(static_cast<size_t>(split_count), -1);
    chosen_index[0] = start_idx;
    // Fill missing shards by matching split.no within same architecture family.
    for (int no = 1; no < split_count; ++no) {
        for (size_t i = 0; i < headers.size(); ++i) {
            if (static_cast<int>(i) == start_idx) continue;
            if (headers[i].split_no != no) continue;
            if (headers[i].split_count != split_count) continue;
            // Continuation shards may omit general.architecture entirely; only
            // reject a shard that explicitly declares a different architecture.
            if (start_is_qwen4 && !headers[i].arch.empty() && !headers[i].is_qwen4) continue;
            chosen_index[static_cast<size_t>(no)] = static_cast<int>(i);
            break;
        }
    }
    // Keep only the selected shards (in split.no order) in collection->files_.
    std::vector<std::unique_ptr<GgufFile>> ordered;
    for (int no = 0; no < split_count; ++no) {
        int idx = chosen_index[static_cast<size_t>(no)];
        if (idx >= 0) ordered.push_back(std::move(headers[static_cast<size_t>(idx)].file));
    }
    if (ordered.empty()) {
        return core::Status::Error(core::StatusCode::kInvalidArgument, "no usable GGUF shards under: " + dir);
    }
    collection->files_ = std::move(ordered);
    for (const auto& f : collection->files_) {
        for (const auto& t : f->tensors()) {
            // First shard wins on duplicate names (split files should not have
            // duplicates, but guard against directory sets with related files).
            if (collection->index_.count(t.name)) continue;
            GgufTensorRef ref;
            ref.file = f.get();
            ref.info = f->Tensor(t.name);
            collection->index_[t.name] = collection->tensors_.size();
            collection->tensors_.push_back(ref);
        }
    }
    return collection;
}

}  // namespace agserve::runtime
