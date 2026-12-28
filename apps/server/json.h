#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace agserve::server {

// Minimal dependency-free JSON value used by the HTTP service.
class Json {
public:
    enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool v) : type_(Type::kBool), bool_(v) {}
    Json(int v) : type_(Type::kNumber), int_(v), is_int_(true) {}
    Json(int64_t v) : type_(Type::kNumber), int_(v), is_int_(true) {}
    Json(uint64_t v) : type_(Type::kNumber) {
        if (v <= static_cast<uint64_t>(INT64_MAX)) {
            int_ = static_cast<int64_t>(v);
            is_int_ = true;
        } else {
            num_ = static_cast<double>(v);
        }
    }
    Json(double v) : type_(Type::kNumber), num_(v) {}
    Json(const char* s) : type_(Type::kString), str_(s ? s : "") {}
    Json(const std::string& s) : type_(Type::kString), str_(s) {}
    Json(std::string&& s) : type_(Type::kString), str_(std::move(s)) {}

    static Json Array() {
        Json j;
        j.type_ = Type::kArray;
        return j;
    }
    static Json Object() {
        Json j;
        j.type_ = Type::kObject;
        return j;
    }

    static bool Parse(const std::string& text, Json* out, std::string* error = nullptr);

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::kNull; }
    bool is_bool() const { return type_ == Type::kBool; }
    bool is_number() const { return type_ == Type::kNumber; }
    bool is_string() const { return type_ == Type::kString; }
    bool is_array() const { return type_ == Type::kArray; }
    bool is_object() const { return type_ == Type::kObject; }

    bool AsBool(bool def = false) const { return type_ == Type::kBool ? bool_ : def; }
    int64_t AsInt(int64_t def = 0) const {
        if (type_ != Type::kNumber) return def;
        return is_int_ ? int_ : static_cast<int64_t>(num_);
    }
    int32_t AsInt32(int32_t def = 0) const { return static_cast<int32_t>(AsInt(def)); }
    double AsDouble(double def = 0.0) const {
        if (type_ != Type::kNumber) return def;
        return is_int_ ? static_cast<double>(int_) : num_;
    }
    const std::string& AsString() const;
    std::string StringOr(const std::string& def) const {
        return type_ == Type::kString ? str_ : def;
    }

    size_t Size() const;
    bool Contains(const std::string& key) const;
    const Json& Get(const std::string& key) const;
    Json& operator[](const std::string& key);
    void Set(const std::string& key, Json value);
    void Push(Json value);
    const Json& At(size_t index) const;
    Json& At(size_t index);
    const std::vector<Json>& Elements() const;
    const std::vector<std::pair<std::string, Json>>& Members() const;

    std::string Dump(int indent = -1) const;

private:
    void DumpTo(std::string* out, int indent, int depth) const;

    Type type_ = Type::kNull;
    bool bool_ = false;
    int64_t int_ = 0;
    bool is_int_ = false;
    double num_ = 0.0;
    std::string str_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_;
};

const Json& NullJson();

}  // namespace agserve::server
