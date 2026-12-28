#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace agserve::server {

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::string version;
    // Header names are lower-cased.
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;

    std::string Header(const std::string& lower_name) const;
    bool HasHeader(const std::string& lower_name) const;
    std::string QueryParam(const std::string& name) const;
};

class HttpServer;

// One request/response exchange. Created per request by HttpServer; handlers
// either send a buffered response (SendJson/SendText/...) or start a chunked
// stream for SSE/NDJSON (StartStream/WriteStream/EndStream).
class HttpExchange {
public:
    const HttpRequest& request() const { return req_; }
    bool responded() const { return responded_; }
    bool streaming() const { return streaming_; }
    bool peer_closed() const { return peer_closed_; }
    bool server_running() const;
    int status_code() const { return status_code_; }

    void SendJson(const std::string& json, int status = 200);
    void SendText(const std::string& body, const std::string& content_type, int status = 200);
    void SendBytes(const std::string& body, const std::string& content_type, int status,
                   const std::vector<std::pair<std::string, std::string>>& extra_headers);
    void SendEmpty(int status);
    void SendError(int status, const std::string& message, const std::string& type = "server_error");

    // Chunked streaming. Returns false if the connection is unusable.
    bool StartStream(const std::string& content_type, int status = 200,
                     const std::vector<std::pair<std::string, std::string>>& extra_headers = {});
    bool WriteStream(const std::string& data);
    bool StreamAlive();
    void EndStream();

private:
    friend class HttpServer;

    HttpServer* server_ = nullptr;
    int fd_ = -1;
    HttpRequest req_;
    bool responded_ = false;
    bool streaming_ = false;
    bool stream_ended_ = false;
    bool peer_closed_ = false;
    bool keep_alive_ = false;
    bool is_head_ = false;
    int status_code_ = 0;

    void Reset(HttpServer* server, int fd, HttpRequest request, bool keep_alive);
    bool WriteAll(const char* data, size_t n);
    void SendHeaders(int status, const std::string& content_type, size_t content_length,
                     bool chunked, const std::vector<std::pair<std::string, std::string>>& extra);
};

class HttpServer {
public:
    using Handler = std::function<void(HttpExchange&)>;

    HttpServer(std::string host, int port, size_t max_body_bytes, Handler handler);
    ~HttpServer();

    bool Start(std::string* error);
    // Blocks until RequestStop() is called (safe from a signal handler).
    void Serve();
    void RequestStop();
    int port() const { return port_; }
    std::string host() const { return host_; }
    size_t ActiveConnections();

private:
    friend class HttpExchange;

    bool WriteAllFd(int fd, const char* data, size_t n);
    void HandleConnection(int fd);

    std::string host_;
    int port_ = 0;
    size_t max_body_bytes_ = 8 * 1024 * 1024;
    Handler handler_;
    int listen_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    size_t active_conns_ = 0;
};

}  // namespace agserve::server
