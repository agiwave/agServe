#include <string>

#include "api_common.h"
#include "util.h"

namespace agserve::server {

namespace {

const char* MimeTypeFor(const std::string& path) {
    std::string lower = ToLowerAscii(path);
    if (EndsWith(lower, ".html") || EndsWith(lower, ".htm")) return "text/html; charset=utf-8";
    if (EndsWith(lower, ".js") || EndsWith(lower, ".mjs")) return "application/javascript; charset=utf-8";
    if (EndsWith(lower, ".css")) return "text/css; charset=utf-8";
    if (EndsWith(lower, ".json") || EndsWith(lower, ".map")) return "application/json; charset=utf-8";
    if (EndsWith(lower, ".svg")) return "image/svg+xml";
    if (EndsWith(lower, ".png")) return "image/png";
    if (EndsWith(lower, ".jpg") || EndsWith(lower, ".jpeg")) return "image/jpeg";
    if (EndsWith(lower, ".gif")) return "image/gif";
    if (EndsWith(lower, ".webp")) return "image/webp";
    if (EndsWith(lower, ".ico")) return "image/x-icon";
    if (EndsWith(lower, ".woff2")) return "font/woff2";
    if (EndsWith(lower, ".woff")) return "font/woff";
    if (EndsWith(lower, ".ttf")) return "font/ttf";
    if (EndsWith(lower, ".wasm")) return "application/wasm";
    if (EndsWith(lower, ".txt")) return "text/plain; charset=utf-8";
    return "application/octet-stream";
}

bool ReadRegularFile(const std::string& path, std::string* out) {
    if (!FileExists(path)) return false;
    bool ok = false;
    std::string data = ReadFileBinary(path, &ok);
    if (!ok) return false;
    *out = std::move(data);
    return true;
}

std::string PlaceholderPage(const ApiContext& ctx) {
    std::string html;
    html += "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">";
    html += "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">";
    html += "<title>agServe Console</title><style>";
    html += "body{font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;background:#0b1020;color:#e6ecff;margin:0;display:flex;min-height:100vh;align-items:center;justify-content:center}";
    html += ".card{max-width:720px;padding:40px 44px;background:#131a31;border:1px solid #26304f;border-radius:16px;box-shadow:0 20px 60px rgba(0,0,0,.35)}";
    html += "h1{margin:0 0 12px;font-size:24px}p{line-height:1.7;color:#aebbe0}code{background:#0b1020;border:1px solid #26304f;border-radius:6px;padding:2px 6px;color:#8fe3c0}";
    html += "a{color:#7fb2ff}ul{line-height:1.9;color:#aebbe0}</style></head><body><div class=\"card\">";
    html += "<h1>agServe 服务已启动</h1>";
    html += "<p>管理监控控制台（Vue 3 + Vite）尚未构建。请在项目根目录执行：</p>";
    html += "<p><code>cd apps/console &amp;&amp; npm install &amp;&amp; npm run build</code><br>";
    html += "随后重新加载本页面（或通过 <code>--web-root</code> 指定构建产物目录）。</p>";
    html += "<p>以下行业兼容接口已可用：</p><ul>";
    html += "<li>OpenAI 兼容：<code>/v1/models</code>、<code>/v1/chat/completions</code>、<code>/v1/completions</code></li>";
    html += "<li>Anthropic 兼容：<code>/v1/messages</code>、<code>/v1/messages/count_tokens</code></li>";
    html += "<li>Ollama 兼容：<code>/api/tags</code>、<code>/api/chat</code>、<code>/api/generate</code>、<code>/api/show</code></li>";
    html += "<li>管理监控：<code>/api/admin/overview</code>、<code>/api/admin/metrics</code>、<code>/metrics</code></li>";
    html += "</ul><p>版本 " + ctx.config.version + " · <a href=\"/health\">/health</a></p>";
    html += "</div></body></html>";
    return html;
}

}  // namespace

bool ServeStaticSite(ApiContext& ctx, HttpExchange& ex) {
    const HttpRequest& req = ex.request();
    std::string rel = UrlDecode(req.path);
    if (rel.find("..") != std::string::npos || rel.find('\\') != std::string::npos ||
        rel.find('\0') != std::string::npos) {
        return false;
    }
    if (rel.empty() || rel == "/") rel = "/index.html";

    if (ctx.console_root.empty()) {
        if (rel == "/index.html") {
            ex.SendText(PlaceholderPage(ctx), "text/html; charset=utf-8", 200);
            return true;
        }
        if (rel == "/favicon.ico") {
            ex.SendEmpty(204);
            return true;
        }
        return false;
    }

    const std::string root = ctx.console_root;
    std::string file = JoinPath(root, rel.substr(1));
    std::string body;
    if (ReadRegularFile(file, &body)) {
        std::vector<std::pair<std::string, std::string>> headers;
        if (StartsWith(rel, "/assets/")) {
            headers.emplace_back("Cache-Control", "public, max-age=31536000, immutable");
        } else {
            headers.emplace_back("Cache-Control", "no-cache");
        }
        headers.emplace_back("X-Content-Type-Options", "nosniff");
        ex.SendBytes(body, MimeTypeFor(file), 200, headers);
        return true;
    }
    if (rel == "/favicon.ico") {
        ex.SendEmpty(204);
        return true;
    }
    // SPA fallback: extension-less paths render index.html.
    if (rel.find('.') == std::string::npos) {
        std::string index = JoinPath(root, "index.html");
        if (ReadRegularFile(index, &body)) {
            ex.SendBytes(body, "text/html; charset=utf-8", 200,
                         {{"Cache-Control", "no-cache"}});
            return true;
        }
    }
    return false;
}

}  // namespace agserve::server
