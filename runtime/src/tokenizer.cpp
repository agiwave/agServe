#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstring>

#include "gguf.h"

namespace agserve::runtime {

namespace {

bool Utf8Next(const std::string& s, size_t* pos, uint32_t* cp) {
    if (*pos >= s.size()) return false;
    unsigned char c = static_cast<unsigned char>(s[*pos]);
    size_t len = 1;
    uint32_t v = c;
    if (c < 0x80) {
        len = 1;
        v = c;
    } else if ((c >> 5) == 0x6) {
        len = 2;
        v = c & 0x1F;
    } else if ((c >> 4) == 0xE) {
        len = 3;
        v = c & 0x0F;
    } else if ((c >> 3) == 0x1E) {
        len = 4;
        v = c & 0x07;
    } else {
        *cp = c;
        ++(*pos);
        return true;
    }
    if (*pos + len > s.size()) {
        *cp = c;
        ++(*pos);
        return true;
    }
    for (size_t i = 1; i < len; ++i) {
        unsigned char cc = static_cast<unsigned char>(s[*pos + i]);
        if ((cc >> 6) != 0x2) {
            *cp = c;
            ++(*pos);
            return true;
        }
        v = (v << 6) | (cc & 0x3F);
    }
    *pos += len;
    *cp = v;
    return true;
}

void AppendUtf8(uint32_t cp, std::string* out) {
    if (cp < 0x80) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool IsLetter(unsigned char c) { return std::isalpha(c) || c >= 0x80; }
bool IsDigit(unsigned char c) { return std::isdigit(c); }
bool IsSpace(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

bool StartsWithContract(const std::string& text, size_t pos, size_t* len) {
    if (text[pos] != '\'') return false;
    static const char* kSuffixes[] = {"re", "ve", "ll", "s", "t", "m", "d"};
    for (const char* suf : kSuffixes) {
        size_t sl = std::strlen(suf);
        if (pos + 1 + sl <= text.size()) {
            bool match = true;
            for (size_t i = 0; i < sl; ++i) {
                if (std::tolower(static_cast<unsigned char>(text[pos + 1 + i])) != suf[i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                *len = 1 + sl;
                return true;
            }
        }
    }
    return false;
}

}  // namespace

void Tokenizer::InitByteMaps() {
    byte_to_cp_.clear();
    cp_to_byte_.clear();
    std::vector<int> bs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        byte_to_cp_[static_cast<uint32_t>(bs[i])] = static_cast<uint32_t>(cs[i]);
        cp_to_byte_[static_cast<uint32_t>(cs[i])] = static_cast<uint32_t>(bs[i]);
    }
}

std::string Tokenizer::BytesToMapped(const std::string& bytes) const {
    if (!byte_level_) return bytes;
    std::string out;
    for (unsigned char c : bytes) {
        auto it = byte_to_cp_.find(c);
        uint32_t cp = it == byte_to_cp_.end() ? c : it->second;
        AppendUtf8(cp, &out);
    }
    return out;
}

std::string Tokenizer::MappedToBytes(const std::string& mapped) const {
    if (!byte_level_) return mapped;
    std::string out;
    size_t pos = 0;
    while (pos < mapped.size()) {
        uint32_t cp = 0;
        if (!Utf8Next(mapped, &pos, &cp)) break;
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            AppendUtf8(cp, &out);
        }
    }
    return out;
}

core::Status Tokenizer::FromGguf(const GgufFile& file, Tokenizer* out) {
    const GgufValue* tokens = file.Get("tokenizer.ggml.tokens");
    if (!tokens || !tokens->IsArray()) {
        return core::Status::Error(core::StatusCode::kInvalidArgument,
                                   "GGUF missing tokenizer.ggml.tokens");
    }
    Tokenizer tok;
    const GgufValue* model = file.Get("tokenizer.ggml.model");
    tok.byte_level_ = !model || model->AsStr() != "llama";
    tok.InitByteMaps();
    tok.tokens_.reserve(tokens->arr.size());
    for (const auto& v : tokens->arr) tok.tokens_.push_back(v.AsStr());
    for (size_t i = 0; i < tok.tokens_.size(); ++i) {
        tok.token_to_id_.emplace(tok.tokens_[i], static_cast<int32_t>(i));
    }
    const GgufValue* types = file.Get("tokenizer.ggml.token_type");
    if (types && types->IsArray()) {
        for (const auto& v : types->arr) tok.token_types_.push_back(static_cast<int32_t>(v.AsI64()));
    }
    tok.token_types_.resize(tok.tokens_.size(), 1);

    const GgufValue* merges = file.Get("tokenizer.ggml.merges");
    if (merges && merges->IsArray()) {
        int64_t rank = 0;
        for (const auto& v : merges->arr) {
            const std::string& m = v.AsStr();
            size_t sp = m.find(' ');
            if (sp == std::string::npos) {
                ++rank;
                continue;
            }
            std::string key = m.substr(0, sp) + '\x01' + m.substr(sp + 1);
            tok.merge_ranks_.emplace(std::move(key), rank++);
        }
    }

    auto read_id = [&](const char* key) -> int32_t {
        const GgufValue* v = file.Get(key);
        if (!v) return -1;
        return static_cast<int32_t>(v->AsI64());
    };
    tok.bos_id_ = read_id("tokenizer.ggml.bos_token_id");
    tok.eos_id_ = read_id("tokenizer.ggml.eos_token_id");
    tok.pad_id_ = read_id("tokenizer.ggml.padding_token_id");
    tok.unk_id_ = read_id("tokenizer.ggml.unknown_token_id");

    // Collect special-token literals for direct matching during encoding.
    for (size_t i = 0; i < tok.tokens_.size(); ++i) {
        int32_t type = tok.token_types_[i];
        bool special = (type == 3 || type == 4);
        if (!special && tok.tokens_[i].size() >= 4 && tok.tokens_[i][0] == '<' &&
            tok.tokens_[i][1] == '|' && tok.tokens_[i].back() == '>') {
            special = true;
        }
        if (special && !tok.tokens_[i].empty()) {
            tok.special_literals_.emplace_back(tok.tokens_[i], static_cast<int32_t>(i));
        }
    }
    std::sort(tok.special_literals_.begin(), tok.special_literals_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    *out = std::move(tok);
    return core::Status::Ok();
}

bool Tokenizer::IsSpecial(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(tokens_.size())) return true;
    int32_t type = token_types_[id];
    if (type == 3 || type == 4) return true;
    const std::string& t = tokens_[id];
    return t.size() >= 4 && t[0] == '<' && t[1] == '|' && t.back() == '>';
}

std::vector<std::string> Tokenizer::PreTokenize(const std::string& text) const {
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        size_t len = 0;
        if (StartsWithContract(text, i, &len)) {
            chunks.push_back(text.substr(i, len));
            i += len;
            continue;
        }
        // Optional single leading space + letters.
        size_t j = i;
        if (text[j] == ' ' && j + 1 < n && IsLetter(static_cast<unsigned char>(text[j + 1]))) {
            j++;
        }
        if (j < n && IsLetter(static_cast<unsigned char>(text[j]))) {
            while (j < n && IsLetter(static_cast<unsigned char>(text[j]))) j++;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Optional leading space + digits run.
        j = i;
        if (text[j] == ' ' && j + 1 < n && IsDigit(static_cast<unsigned char>(text[j + 1]))) {
            j++;
        }
        if (j < n && IsDigit(static_cast<unsigned char>(text[j]))) {
            // Qwen2 style: numerals are split one digit at a time, except when
            // merges join them anyway; keep runs of <=3 digits as one piece.
            size_t start = j;
            size_t count = 0;
            while (j < n && IsDigit(static_cast<unsigned char>(text[j])) && count < 3) {
                j++;
                count++;
            }
            (void)start;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Optional leading space + punctuation run (with trailing newlines).
        j = i;
        if (text[j] == ' ' && j + 1 < n &&
            !IsSpace(static_cast<unsigned char>(text[j + 1])) &&
            !IsLetter(static_cast<unsigned char>(text[j + 1])) &&
            !IsDigit(static_cast<unsigned char>(text[j + 1]))) {
            j++;
        }
        if (j < n && !IsSpace(static_cast<unsigned char>(text[j])) &&
            !IsLetter(static_cast<unsigned char>(text[j])) &&
            !IsDigit(static_cast<unsigned char>(text[j]))) {
            while (j < n && !IsSpace(static_cast<unsigned char>(text[j])) &&
                   !IsLetter(static_cast<unsigned char>(text[j])) &&
                   !IsDigit(static_cast<unsigned char>(text[j]))) {
                j++;
            }
            while (j < n && (text[j] == '\n' || text[j] == '\r')) j++;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Whitespace run.
        while (j < n && IsSpace(static_cast<unsigned char>(text[j]))) j++;
        if (j == i) j = i + 1;
        chunks.push_back(text.substr(i, j - i));
        i = j;
    }
    return chunks;
}

std::vector<int32_t> Tokenizer::Bpe(const std::string& piece) const {
    std::vector<int32_t> ids;
    if (piece.empty()) return ids;
    std::string mapped = BytesToMapped(piece);
    std::vector<std::string> symbols;
    size_t pos = 0;
    while (pos < mapped.size()) {
        size_t start = pos;
        uint32_t cp = 0;
        Utf8Next(mapped, &pos, &cp);
        symbols.push_back(mapped.substr(start, pos - start));
    }
    while (symbols.size() > 1) {
        int64_t best_rank = INT64_MAX;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            std::string key = symbols[i] + '\x01' + symbols[i + 1];
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT64_MAX) break;
        std::string merged = symbols[best_idx] + symbols[best_idx + 1];
        symbols[best_idx] = std::move(merged);
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }
    for (const auto& sym : symbols) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte fallback: encode each raw byte through the vocab if present.
            std::string raw = MappedToBytes(sym);
            for (unsigned char c : raw) {
                auto bit = token_to_id_.find(BytesToMapped(std::string(1, static_cast<char>(c))));
                if (bit != token_to_id_.end()) {
                    ids.push_back(bit->second);
                } else if (unk_id_ >= 0) {
                    ids.push_back(unk_id_);
                }
            }
        }
    }
    return ids;
}

core::Result<std::vector<int32_t>> Tokenizer::Encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        int32_t best_id = -1;
        for (const auto& [lit, id] : special_literals_) {
            size_t found = text.find(lit, pos);
            if (found != std::string::npos &&
                (best_pos == std::string::npos || found < best_pos ||
                 (found == best_pos && lit.size() > tokens_[best_id].size()))) {
                best_pos = found;
                best_id = id;
            }
        }
        if (best_pos == std::string::npos) {
            for (const auto& chunk : PreTokenize(text.substr(pos))) {
                auto piece_ids = Bpe(chunk);
                ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
            }
            break;
        }
        if (best_pos > pos) {
            for (const auto& chunk : PreTokenize(text.substr(pos, best_pos - pos))) {
                auto piece_ids = Bpe(chunk);
                ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
            }
        }
        ids.push_back(best_id);
        pos = best_pos + tokens_[best_id].size();
    }
    return ids;
}

std::string Tokenizer::DecodeToken(int32_t id, bool skip_special) const {
    if (id < 0 || id >= static_cast<int32_t>(tokens_.size())) return "";
    if (skip_special && IsSpecial(id)) return "";
    if (byte_level_) return MappedToBytes(tokens_[id]);
    return tokens_[id];
}

std::string Tokenizer::Decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += DecodeToken(id, skip_special);
    return out;
}

}  // namespace agserve::runtime
