#include "http.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "json.h"
#include "util.h"

namespace agserve::server {

namespace {

const char* ReasonPhrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 206: return "Partial Content";
        case 301: return "Moved Permanently";
        case 302: return "Found";
        case 304: return "Not Modified";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 504: return "Gateway Timeout";
        default: return "Unknown";
    }
}

bool SendRaw(int fd, const char* data, size_t n) {
    while (n > 0) {
        ssize_t w = send(fd, data, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        data += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

void SendSimpleError(int fd, int status, const std::string& message, bool keep_alive) {
    std::string body = "{\"error\":{\"message\":\"" + message + "\",\"type\":\"invalid_request_error\"}}";
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + ReasonPhrase(status) + "\r\n";
    head += "Content-Type: application/json; charset=utf-8\r\n";
    head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    head += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    head += "\r\n";
    SendRaw(fd, head.data(), head.size());
    SendRaw(fd, body.data(), body.size());
}

}  // namespace

std::string HttpRequest::Header(const std::string& lower_name) const {
    for (const auto& kv : headers) {
        if (kv.first == lower_name) return kv.second;
    }
    return {};
}

bool HttpRequest::HasHeader(const std::string& lower_name) const {
    for (const auto& kv : headers) {
        if (kv.first == lower_name) return true;
    }
    return false;
}

std::string HttpRequest::QueryParam(const std::string& name) const {
    size_t start = 0;
    while (start <= query.size()) {
        size_t amp = query.find('&', start);
        std::string part = query.substr(start, amp == std::string::npos ? std::string::npos : amp - start);
        size_t eq = part.find('=');
        std::string key = eq == std::string::npos ? part : part.substr(0, eq);
        if (UrlDecode(key) == name) {
            return eq == std::string::npos ? std::string() : UrlDecode(part.substr(eq + 1));
        }
        if (amp == std::string::npos) break;
        start = amp + 1;
    }
    return {};
}

// ---------------------------------------------------------------------------
// HttpExchange
// ---------------------------------------------------------------------------

void HttpExchange::Reset(HttpServer* server, int fd, HttpRequest request, bool keep_alive) {
    server_ = server;
    fd_ = fd;
    req_ = std::move(request);
    responded_ = false;
    streaming_ = false;
    stream_ended_ = false;
    peer_closed_ = false;
    keep_alive_ = keep_alive;
    is_head_ = req_.method == "HEAD";
}

bool HttpExchange::server_running() const {
    return server_ && server_->running_.load(std::memory_order_relaxed);
}

bool HttpExchange::WriteAll(const char* data, size_t n) {
    if (!server_) return false;
    return server_->WriteAllFd(fd_, data, n);
}

void HttpExchange::SendHeaders(int status, const std::string& content_type, size_t content_length,
                               bool chunked,
                               const std::vector<std::pair<std::string, std::string>>& extra) {
    status_code_ = status;
    bool keep = keep_alive_ && !peer_closed_ && server_running();
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + ReasonPhrase(status) + "\r\n";
    if (!content_type.empty()) head += "Content-Type: " + content_type + "\r\n";
    if (chunked) {
        head += "Transfer-Encoding: chunked\r\n";
    } else if (status != 204 && status != 304) {
        head += "Content-Length: " + std::to_string(content_length) + "\r\n";
    }
    head += "Access-Control-Allow-Origin: *\r\n";
    head += "Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS\r\n";
    head += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, X-Requested-With, Accept\r\n";
    head += "Access-Control-Max-Age: 600\r\n";
    head += "Server: agserve\r\n";
    for (const auto& kv : extra) {
        head += kv.first + ": " + kv.second + "\r\n";
    }
    head += keep ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    head += "\r\n";
    if (!WriteAll(head.data(), head.size())) {
        peer_closed_ = true;
        keep_alive_ = false;
        return;
    }
    if (!keep) keep_alive_ = false;
}

void HttpExchange::SendJson(const std::string& json, int status) {
    SendBytes(json, "application/json; charset=utf-8", status, {});
}

void HttpExchange::SendText(const std::string& body, const std::string& content_type, int status) {
    SendBytes(body, content_type, status, {});
}

void HttpExchange::SendBytes(const std::string& body, const std::string& content_type, int status,
                             const std::vector<std::pair<std::string, std::string>>& extra_headers) {
    if (responded_) return;
    responded_ = true;
    SendHeaders(status, content_type, body.size(), false, extra_headers);
    if (!is_head_ && !body.empty() && !peer_closed_) {
        if (!WriteAll(body.data(), body.size())) peer_closed_ = true;
    }
}

void HttpExchange::SendEmpty(int status) {
    if (responded_) return;
    responded_ = true;
    SendHeaders(status, "", 0, false, {});
}

void HttpExchange::SendError(int status, const std::string& message, const std::string& type) {
    if (responded_) return;
    Json root = Json::Object();
    Json err = Json::Object();
    err.Set("message", message);
    err.Set("type", type);
    root.Set("error", std::move(err));
    SendJson(root.Dump(), status);
}

bool HttpExchange::StartStream(const std::string& content_type, int status,
                               const std::vector<std::pair<std::string, std::string>>& extra_headers) {
    if (responded_ || !server_running() || peer_closed_) return false;
    responded_ = true;
    streaming_ = true;
    keep_alive_ = false;  // close-delimited after the terminating chunk
    SendHeaders(status, content_type, 0, true, extra_headers);
    return !peer_closed_;
}

bool HttpExchange::WriteStream(const std::string& data) {
    if (!streaming_ || stream_ended_ || peer_closed_ || !server_running()) return false;
    if (is_head_ || data.empty()) return true;
    char head[32];
    int n = std::snprintf(head, sizeof(head), "%zx\r\n", data.size());
    std::string chunk;
    chunk.reserve(static_cast<size_t>(n) + data.size() + 2);
    chunk.append(head, static_cast<size_t>(n));
    chunk.append(data);
    chunk.append("\r\n");
    if (!WriteAll(chunk.data(), chunk.size())) {
        peer_closed_ = true;
        return false;
    }
    return true;
}

bool HttpExchange::StreamAlive() {
    if (!server_running() || peer_closed_) return false;
    if (streaming_ && stream_ended_) return false;
    if (streaming_ && fd_ >= 0) {
#ifdef POLLRDHUP
        struct pollfd pfd {};
        pfd.fd = fd_;
        pfd.events = POLLRDHUP;
        if (poll(&pfd, 1, 0) > 0 &&
            (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL))) {
            peer_closed_ = true;
            return false;
        }
#endif
    }
    return true;
}

void HttpExchange::EndStream() {
    if (!streaming_ || stream_ended_) return;
    stream_ended_ = true;
    if (!peer_closed_ && server_running() && !is_head_) {
        static const char kEnd[] = "0\r\n\r\n";
        if (!WriteAll(kEnd, sizeof(kEnd) - 1)) peer_closed_ = true;
    }
}

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------

HttpServer::HttpServer(std::string host, int port, size_t max_body_bytes, Handler handler)
    : host_(std::move(host)), port_(port), max_body_bytes_(max_body_bytes),
      handler_(std::move(handler)) {}

HttpServer::~HttpServer() {
    if (listen_fd_ >= 0) close(listen_fd_);
    if (wake_pipe_[0] >= 0) close(wake_pipe_[0]);
    if (wake_pipe_[1] >= 0) close(wake_pipe_[1]);
}

bool HttpServer::Start(std::string* error) {
    if (pipe(wake_pipe_) != 0) {
        if (error) *error = std::string("pipe failed: ") + std::strerror(errno);
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        int flags = fcntl(wake_pipe_[i], F_GETFL, 0);
        if (flags >= 0) fcntl(wake_pipe_[i], F_SETFL, flags | O_NONBLOCK);
    }

    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    std::string port_str = std::to_string(port_);
    struct addrinfo* res = nullptr;
    int rc = getaddrinfo(host_.empty() ? nullptr : host_.c_str(), port_str.c_str(), &hints, &res);
    if (rc != 0) {
        if (error) *error = std::string("getaddrinfo: ") + gai_strerror(rc);
        return false;
    }
    int fd = -1;
    for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, 128) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        if (error) *error = std::string("bind/listen failed on ") + host_ + ":" + port_str + ": " +
                            std::strerror(errno);
        return false;
    }
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    listen_fd_ = fd;
    if (port_ == 0) {
        struct sockaddr_storage addr {};
        socklen_t len = sizeof(addr);
        if (getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &len) == 0) {
            if (addr.ss_family == AF_INET) {
                port_ = ntohs(reinterpret_cast<struct sockaddr_in*>(&addr)->sin_port);
            } else if (addr.ss_family == AF_INET6) {
                port_ = ntohs(reinterpret_cast<struct sockaddr_in6*>(&addr)->sin6_port);
            }
        }
    }
    return true;
}

void HttpServer::RequestStop() {
    if (stop_requested_.exchange(true)) return;
    if (wake_pipe_[1] >= 0) {
        char c = 1;
        ssize_t ignored = write(wake_pipe_[1], &c, 1);
        (void)ignored;
    }
}

bool HttpServer::WriteAllFd(int fd, const char* data, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, data + sent, n - sent, MSG_NOSIGNAL);
        if (w > 0) {
            sent += static_cast<size_t>(w);
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd {fd, POLLOUT, 0};
            int pr = poll(&pfd, 1, 200);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            if (!running_.load(std::memory_order_relaxed)) return false;
            continue;
        }
        return false;
    }
    return true;
}

size_t HttpServer::ActiveConnections() {
    std::lock_guard<std::mutex> lock(conn_mu_);
    return active_conns_;
}

void HttpServer::Serve() {
    running_.store(true, std::memory_order_relaxed);
    while (true) {
        struct pollfd pfds[2];
        pfds[0].fd = listen_fd_;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = wake_pipe_[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;
        int pr = poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pfds[1].revents & POLLIN) break;
        if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP)) {
            while (true) {
                int cfd = accept(listen_fd_, nullptr, nullptr);
                if (cfd < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                int one = 1;
                setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                struct timeval tv {};
                tv.tv_sec = 20;
                setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                {
                    std::lock_guard<std::mutex> lock(conn_mu_);
                    ++active_conns_;
                }
                std::thread([this, cfd]() {
                    HandleConnection(cfd);
                    close(cfd);
                    {
                        std::lock_guard<std::mutex> lock(conn_mu_);
                        --active_conns_;
                    }
                    conn_cv_.notify_all();
                }).detach();
            }
        }
    }
    running_.store(false, std::memory_order_relaxed);
    if (listen_fd_ >= 0) {
        close(listen_fd_);
        listen_fd_ = -1;
    }
    {
        std::unique_lock<std::mutex> lock(conn_mu_);
        conn_cv_.wait(lock, [this]() { return active_conns_ == 0; });
    }
}

void HttpServer::HandleConnection(int fd) {
    std::string buf;
    auto read_more = [&]() -> bool {
        while (running_.load(std::memory_order_relaxed)) {
            struct pollfd pfd {fd, POLLIN, 0};
            int pr = poll(&pfd, 1, 200);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) continue;
            char tmp[16384];
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n > 0) {
                buf.append(tmp, static_cast<size_t>(n));
                return true;
            }
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            return false;
        }
        return false;
    };

    while (running_.load(std::memory_order_relaxed)) {
        // ---- headers ----
        size_t header_end = std::string::npos;
        while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > 64 * 1024) {
                SendSimpleError(fd, 431, "request headers too large", false);
                return;
            }
            if (!read_more()) return;
        }
        std::string head = buf.substr(0, header_end);
        buf.erase(0, header_end + 4);

        HttpRequest req;
        std::vector<std::string> lines = Split(head, '\n');
        if (lines.empty()) {
            SendSimpleError(fd, 400, "empty request", false);
            return;
        }
        if (!lines[0].empty() && lines[0].back() == '\r') lines[0].pop_back();
        {
            size_t s1 = lines[0].find(' ');
            size_t s2 = s1 == std::string::npos ? std::string::npos : lines[0].find(' ', s1 + 1);
            if (s1 == std::string::npos || s2 == std::string::npos) {
                SendSimpleError(fd, 400, "malformed request line", false);
                return;
            }
            req.method = lines[0].substr(0, s1);
            req.target = lines[0].substr(s1 + 1, s2 - s1 - 1);
            req.version = lines[0].substr(s2 + 1);
        }
        for (size_t i = 1; i < lines.size(); ++i) {
            std::string line = lines[i];
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string name = ToLowerAscii(TrimAscii(line.substr(0, colon)));
            std::string value = TrimAscii(line.substr(colon + 1));
            req.headers.emplace_back(std::move(name), std::move(value));
        }
        std::string target = req.target;
        if (StartsWith(target, "http://") || StartsWith(target, "https://")) {
            size_t slash = target.find('/', target.find("://") + 3);
            target = slash == std::string::npos ? "/" : target.substr(slash);
        }
        size_t qpos = target.find('?');
        req.path = qpos == std::string::npos ? target : target.substr(0, qpos);
        req.query = qpos == std::string::npos ? "" : target.substr(qpos + 1);
        if (req.path.empty()) req.path = "/";

        bool keep_alive = req.version != "HTTP/1.0";
        std::string conn_hdr = ToLowerAscii(req.Header("connection"));
        if (conn_hdr.find("close") != std::string::npos) keep_alive = false;
        else if (conn_hdr.find("keep-alive") != std::string::npos) keep_alive = true;

        // ---- body ----
        bool chunked = ToLowerAscii(req.Header("transfer-encoding")).find("chunked") !=
                       std::string::npos;
        bool has_length = req.HasHeader("content-length");
        long long content_length = 0;
        if (!chunked && has_length) {
            const std::string& cl = req.Header("content-length");
            char* end = nullptr;
            content_length = std::strtoll(cl.c_str(), &end, 10);
            if (content_length < 0 || !end || *end != '\0') {
                SendSimpleError(fd, 400, "invalid Content-Length", false);
                return;
            }
            if (static_cast<size_t>(content_length) > max_body_bytes_) {
                SendSimpleError(fd, 413, "request body too large", false);
                return;
            }
        }
        bool want_100 = has_length || chunked;
        if (want_100 && ToLowerAscii(req.Header("expect")).find("100-continue") != std::string::npos) {
            static const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
            SendRaw(fd, kContinue, sizeof(kContinue) - 1);
        }
        if (chunked) {
            std::string body;
            bool ok = true;
            while (ok) {
                size_t line_end = std::string::npos;
                while ((line_end = buf.find("\r\n")) == std::string::npos) {
                    if (buf.size() > 1024 || !read_more()) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                std::string size_line = buf.substr(0, line_end);
                buf.erase(0, line_end + 2);
                size_t semi = size_line.find(';');
                if (semi != std::string::npos) size_line.resize(semi);
                size_line = TrimAscii(size_line);
                char* end = nullptr;
                unsigned long long chunk_size = std::strtoull(size_line.c_str(), &end, 16);
                if (size_line.empty() || !end || *end != '\0') {
                    ok = false;
                    break;
                }
                if (chunk_size == 0) {
                    // Trailer section ends with an empty line.
                    while (true) {
                        size_t tl_end = std::string::npos;
                        while ((tl_end = buf.find("\r\n")) == std::string::npos) {
                            if (buf.size() > 8192 || !read_more()) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) break;
                        std::string trailer = buf.substr(0, tl_end);
                        buf.erase(0, tl_end + 2);
                        if (trailer.empty()) break;
                    }
                    break;
                }
                if (chunk_size > max_body_bytes_ || body.size() + chunk_size > max_body_bytes_) {
                    SendSimpleError(fd, 413, "request body too large", false);
                    return;
                }
                while (buf.size() < chunk_size + 2) {
                    if (!read_more()) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                body.append(buf, 0, static_cast<size_t>(chunk_size));
                buf.erase(0, static_cast<size_t>(chunk_size) + 2);
            }
            if (!ok && body.empty()) {
                return;
            }
            req.body = std::move(body);
        } else if (has_length && content_length > 0) {
            while (buf.size() < static_cast<size_t>(content_length)) {
                if (!read_more()) return;
            }
            req.body = buf.substr(0, static_cast<size_t>(content_length));
            buf.erase(0, static_cast<size_t>(content_length));
        }

        HttpExchange ex;
        ex.Reset(this, fd, std::move(req), keep_alive);
        if (handler_) handler_(ex);
        if (!ex.responded()) ex.SendError(500, "no response produced");
        if (!ex.keep_alive_ || ex.peer_closed_ || ex.streaming_ ||
            !running_.load(std::memory_order_relaxed)) {
            return;
        }
    }
}

}  // namespace agserve::server
