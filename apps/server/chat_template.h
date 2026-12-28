#pragma once

#include <string>
#include <vector>

namespace agserve::server {

struct ChatMessage {
    std::string role;  // normalized: system | user | assistant
    std::string content;
};

std::string NormalizeRole(const std::string& role);

// Resolves "auto" to a concrete template name ("chatml" | "llama" | "raw").
// Returns an empty string for unknown explicit templates.
std::string ResolveChatTemplate(const std::string& arch, const std::string& requested);

// Formats chat messages into the model prompt. `template_name` may be "auto".
bool FormatChatPrompt(const std::string& arch, const std::vector<ChatMessage>& messages,
                      const std::string& template_name, std::string* out, std::string* error);

}  // namespace agserve::server
