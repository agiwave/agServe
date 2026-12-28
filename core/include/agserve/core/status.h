#pragma once

#include <string>
#include <utility>

namespace agserve::core {

enum class StatusCode : int {
    kOk = 0,
    kInvalidArgument,
    kNotFound,
    kUnsupported,
    kOutOfMemory,
    kIOError,
    kBackendError,
    kFailedPrecondition,
    kInternal,
};

// Lightweight status object used across the core/runtime/module boundary.
class Status {
public:
    Status() : code_(StatusCode::kOk) {}
    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    bool ok() const { return code_ == StatusCode::kOk; }
    StatusCode code() const { return code_; }
    const std::string& message() const { return message_; }

    std::string ToString() const {
        if (ok()) return "OK";
        const char* name = "error";
        switch (code_) {
            case StatusCode::kOk: name = "OK"; break;
            case StatusCode::kInvalidArgument: name = "invalid_argument"; break;
            case StatusCode::kNotFound: name = "not_found"; break;
            case StatusCode::kUnsupported: name = "unsupported"; break;
            case StatusCode::kOutOfMemory: name = "out_of_memory"; break;
            case StatusCode::kIOError: name = "io_error"; break;
            case StatusCode::kBackendError: name = "backend_error"; break;
            case StatusCode::kFailedPrecondition: name = "failed_precondition"; break;
            case StatusCode::kInternal: name = "internal"; break;
        }
        if (message_.empty()) return name;
        return std::string(name) + ": " + message_;
    }

    static Status Ok() { return Status(); }
    static Status Error(StatusCode code, std::string message) {
        return Status(code, std::move(message));
    }

private:
    StatusCode code_;
    std::string message_;
};

template <typename T>
class Result {
public:
    Result(T value) : status_(Status::Ok()), value_(std::move(value)) {}
    Result(Status status) : status_(std::move(status)) {}

    bool ok() const { return status_.ok(); }
    const Status& status() const { return status_; }
    T& value() { return value_; }
    const T& value() const { return value_; }

private:
    Status status_;
    T value_{};
};

#define AGSERVE_RETURN_IF_ERROR(expr)          \
    do {                                       \
        const ::agserve::core::Status& _s = (expr); \
        if (!_s.ok()) return _s;               \
    } while (0)

}  // namespace agserve::core
