#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "agserve/core/status.h"

namespace agserve::runtime {

class GgufFile;

// Byte-level BPE tokenizer compatible with GGUF tokenizer.ggml metadata
// (GPT-2 style pre-tokenization + ranked merges; Qwen2/Llama/SmolLM family).
class Tokenizer {
public:
    static core::Status FromGguf(const GgufFile& file, Tokenizer* out);

    core::Result<std::vector<int32_t>> Encode(const std::string& text) const;
    std::string Decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
    std::string DecodeToken(int32_t id, bool skip_special = true) const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t vocab_size() const { return static_cast<int32_t>(tokens_.size()); }
    bool IsSpecial(int32_t id) const;

private:
    void InitByteMaps();
    std::string BytesToMapped(const std::string& bytes) const;
    std::string MappedToBytes(const std::string& mapped) const;
    std::vector<std::string> PreTokenize(const std::string& text) const;
    std::vector<int32_t> Bpe(const std::string& piece) const;

    std::vector<std::string> tokens_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int64_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_literals_;
    std::unordered_map<uint32_t, uint32_t> byte_to_cp_;
    std::unordered_map<uint32_t, uint32_t> cp_to_byte_;
    bool byte_level_ = true;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;
    int32_t unk_id_ = -1;
};

}  // namespace agserve::runtime
