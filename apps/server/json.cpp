#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace agserve::server {

namespace {

const std::string kEmptyString;
const std::vector<Json> kEmptyArray;
const std::vector<std::pair<std::string, Json>> kEmptyObject;

void AppendEscaped(std::string* out, const std::string& s) {
    out->push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out->append("\\\""); break;
            case '\\': out->append("\\\\"); break;
            case '\b': out->append("\\b"); break;
            case '\f': out->append("\\f"); break;
            case '\n': out->append("\\n"); break;
            case '\r': out->append("\\r"); break;
            case '\t': out->append("\\t"); break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out->append(buf);
                } else {
                    out->push_back(static_cast<char>(c));
                }
        }
    }
    out->push_back('"');
}

void AppendIndent(std::string* out, int indent, int depth) {
    out->push_back('\n');
    out->append(static_cast<size_t>(indent) * static_cast<size_t>(depth), ' ');
}

void AppendNumber(std::string* out, bool is_int, int64_t i, double d) {
    if (is_int) {
        out->append(std::to_string(i));
        return;
    }
    if (!std::isfinite(d)) {
        out->append("null");
        return;
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.9g", d);
    out->append(buf);
}

struct Reader {
    const char* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    std::string error;

    bool Fail(const std::string& msg) {
        if (error.empty()) error = msg + " at offset " + std::to_string(pos);
        return false;
    }

    void SkipWs() {
        while (pos < size) {
            char c = data[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
            else break;
        }
    }

    bool ParseValue(Json* out, int depth) {
        if (depth > 64) return Fail("nesting too deep");
        SkipWs();
        if (pos >= size) return Fail("unexpected end of input");
        char c = data[pos];
        if (c == '{') return ParseObject(out, depth);
        if (c == '[') return ParseArray(out, depth);
        if (c == '"') {
            std::string s;
            if (!ParseString(&s)) return false;
            *out = Json(std::move(s));
            return true;
        }
        if (c == 't') return ParseLiteral("true", Json(true), out);
        if (c == 'f') return ParseLiteral("false", Json(false), out);
        if (c == 'n') return ParseLiteral("null", Json(nullptr), out);
        if (c == '-' || (c >= '0' && c <= '9')) return ParseNumber(out);
        return Fail("unexpected character");
    }

    bool ParseLiteral(const char* lit, Json value, Json* out) {
        size_t n = std::strlen(lit);
        if (pos + n > size || std::strncmp(data + pos, lit, n) != 0) {
            return Fail("invalid literal");
        }
        pos += n;
        *out = std::move(value);
        return true;
    }

    bool ParseNumber(Json* out) {
        size_t start = pos;
        if (data[pos] == '-') ++pos;
        bool is_float = false;
        while (pos < size && data[pos] >= '0' && data[pos] <= '9') ++pos;
        if (pos < size && data[pos] == '.') {
            is_float = true;
            ++pos;
            while (pos < size && data[pos] >= '0' && data[pos] <= '9') ++pos;
        }
        if (pos < size && (data[pos] == 'e' || data[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < size && (data[pos] == '+' || data[pos] == '-')) ++pos;
            while (pos < size && data[pos] >= '0' && data[pos] <= '9') ++pos;
        }
        if (pos == start || (pos == start + 1 && data[start] == '-')) {
            return Fail("invalid number");
        }
        std::string token(data + start, pos - start);
        if (!is_float) {
            errno = 0;
            char* end = nullptr;
            long long v = std::strtoll(token.c_str(), &end, 10);
            if (errno == 0 && end && *end == '\0') {
                *out = Json(static_cast<int64_t>(v));
                return true;
            }
        }
        char* end = nullptr;
        double d = std::strtod(token.c_str(), &end);
        if (!end || *end != '\0') return Fail("invalid number");
        *out = Json(d);
        return true;
    }

    static void AppendUtf8(std::string* out, uint32_t cp) {
        if (cp <= 0x7F) {
            out->push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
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

    bool ParseHex4(uint32_t* out) {
        if (pos + 4 > size) return Fail("truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = data[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return Fail("invalid hex digit in unicode escape");
        }
        *out = v;
        return true;
    }

    bool ParseString(std::string* out) {
        if (pos >= size || data[pos] != '"') return Fail("expected string");
        ++pos;
        out->clear();
        while (pos < size) {
            unsigned char c = static_cast<unsigned char>(data[pos++]);
            if (c == '"') return true;
            if (c < 0x20) return Fail("unescaped control character in string");
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                continue;
            }
            if (pos >= size) return Fail("truncated escape");
            char esc = data[pos++];
            switch (esc) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!ParseHex4(&cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos + 2 <= size && data[pos] == '\\' && data[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t low = 0;
                            if (!ParseHex4(&low)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            } else {
                                cp = 0xFFFD;
                            }
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    AppendUtf8(out, cp);
                    break;
                }
                default: return Fail("invalid escape");
            }
        }
        return Fail("unterminated string");
    }

    bool ParseArray(Json* out, int depth) {
        ++pos;  // '['
        Json arr = Json::Array();
        SkipWs();
        if (pos < size && data[pos] == ']') {
            ++pos;
            *out = std::move(arr);
            return true;
        }
        while (true) {
            Json item;
            if (!ParseValue(&item, depth + 1)) return false;
            arr.Push(std::move(item));
            SkipWs();
            if (pos >= size) return Fail("unterminated array");
            if (data[pos] == ',') {
                ++pos;
                continue;
            }
            if (data[pos] == ']') {
                ++pos;
                *out = std::move(arr);
                return true;
            }
            return Fail("expected ',' or ']' in array");
        }
    }

    bool ParseObject(Json* out, int depth) {
        ++pos;  // '{'
        Json obj = Json::Object();
        SkipWs();
        if (pos < size && data[pos] == '}') {
            ++pos;
            *out = std::move(obj);
            return true;
        }
        while (true) {
            SkipWs();
            if (pos >= size || data[pos] != '"') return Fail("expected object key");
            std::string key;
            if (!ParseString(&key)) return false;
            SkipWs();
            if (pos >= size || data[pos] != ':') return Fail("expected ':' after key");
            ++pos;
            Json value;
            if (!ParseValue(&value, depth + 1)) return false;
            obj.Set(key, std::move(value));
            SkipWs();
            if (pos >= size) return Fail("unterminated object");
            if (data[pos] == ',') {
                ++pos;
                continue;
            }
            if (data[pos] == '}') {
                ++pos;
                *out = std::move(obj);
                return true;
            }
            return Fail("expected ',' or '}' in object");
        }
    }
};

}  // namespace

const Json& NullJson() {
    static const Json kNull;
    return kNull;
}

bool Json::Parse(const std::string& text, Json* out, std::string* error) {
    Reader reader;
    reader.data = text.data();
    reader.size = text.size();
    Json value;
    if (!reader.ParseValue(&value, 0)) {
        if (error) *error = reader.error;
        return false;
    }
    reader.SkipWs();
    if (reader.pos != reader.size) {
        if (error) *error = "trailing characters after JSON value";
        return false;
    }
    *out = std::move(value);
    return true;
}

const std::string& Json::AsString() const {
    return type_ == Type::kString ? str_ : kEmptyString;
}

size_t Json::Size() const {
    if (type_ == Type::kArray) return arr_.size();
    if (type_ == Type::kObject) return obj_.size();
    return 0;
}

bool Json::Contains(const std::string& key) const {
    if (type_ != Type::kObject) return false;
    for (const auto& kv : obj_) {
        if (kv.first == key) return true;
    }
    return false;
}

const Json& Json::Get(const std::string& key) const {
    if (type_ != Type::kObject) return NullJson();
    for (const auto& kv : obj_) {
        if (kv.first == key) return kv.second;
    }
    return NullJson();
}

Json& Json::operator[](const std::string& key) {
    if (type_ != Type::kObject) {
        type_ = Type::kObject;
        obj_.clear();
    }
    for (auto& kv : obj_) {
        if (kv.first == key) return kv.second;
    }
    obj_.emplace_back(key, Json());
    return obj_.back().second;
}

void Json::Set(const std::string& key, Json value) {
    if (type_ != Type::kObject) {
        type_ = Type::kObject;
        obj_.clear();
    }
    for (auto& kv : obj_) {
        if (kv.first == key) {
            kv.second = std::move(value);
            return;
        }
    }
    obj_.emplace_back(key, std::move(value));
}

void Json::Push(Json value) {
    if (type_ != Type::kArray) {
        type_ = Type::kArray;
        arr_.clear();
    }
    arr_.push_back(std::move(value));
}

const Json& Json::At(size_t index) const {
    if (type_ != Type::kArray || index >= arr_.size()) return NullJson();
    return arr_[index];
}

Json& Json::At(size_t index) {
    if (type_ != Type::kArray) {
        type_ = Type::kArray;
        arr_.clear();
    }
    return arr_[index];
}

const std::vector<Json>& Json::Elements() const {
    return type_ == Type::kArray ? arr_ : kEmptyArray;
}

const std::vector<std::pair<std::string, Json>>& Json::Members() const {
    return type_ == Type::kObject ? obj_ : kEmptyObject;
}

std::string Json::Dump(int indent) const {
    std::string out;
    DumpTo(&out, indent, 0);
    return out;
}

void Json::DumpTo(std::string* out, int indent, int depth) const {
    switch (type_) {
        case Type::kNull:
            out->append("null");
            break;
        case Type::kBool:
            out->append(bool_ ? "true" : "false");
            break;
        case Type::kNumber:
            AppendNumber(out, is_int_, int_, num_);
            break;
        case Type::kString:
            AppendEscaped(out, str_);
            break;
        case Type::kArray: {
            out->push_back('[');
            if (!arr_.empty()) {
                for (size_t i = 0; i < arr_.size(); ++i) {
                    if (i) out->push_back(',');
                    if (indent >= 0) AppendIndent(out, indent, depth + 1);
                    arr_[i].DumpTo(out, indent, depth + 1);
                }
                if (indent >= 0) AppendIndent(out, indent, depth);
            }
            out->push_back(']');
            break;
        }
        case Type::kObject: {
            out->push_back('{');
            if (!obj_.empty()) {
                for (size_t i = 0; i < obj_.size(); ++i) {
                    if (i) out->push_back(',');
                    if (indent >= 0) AppendIndent(out, indent, depth + 1);
                    AppendEscaped(out, obj_[i].first);
                    out->push_back(':');
                    if (indent >= 0) out->push_back(' ');
                    obj_[i].second.DumpTo(out, indent, depth + 1);
                }
                if (indent >= 0) AppendIndent(out, indent, depth);
            }
            out->push_back('}');
            break;
        }
    }
}

}  // namespace agserve::server
