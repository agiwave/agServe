#include "chat_template.h"

#include <algorithm>

#include "util.h"

namespace agserve::server {

std::string NormalizeRole(const std::string& role) {
    std::string r = ToLowerAscii(TrimAscii(role));
    if (r == "human") return "user";
    if (r == "ai" || r == "bot" || r == "model") return "assistant";
    if (r == "developer") return "system";
    if (r == "tool" || r == "function") return "user";
    if (r.empty()) return "user";
    return r;
}

std::string ResolveChatTemplate(const std::string& arch, const std::string& requested) {
    std::string req = ToLowerAscii(TrimAscii(requested));
    if (req.empty() || req == "auto") {
        std::string a = ToLowerAscii(arch);
        if (a == "llama" || a == "mistral") return "llama";
        return "chatml";
    }
    if (req == "chatml" || req == "llama" || req == "raw") return req;
    return {};
}

bool FormatChatPrompt(const std::string& arch, const std::vector<ChatMessage>& messages,
                      const std::string& template_name, std::string* out, std::string* error) {
    std::string tmpl = ResolveChatTemplate(arch, template_name);
    if (tmpl.empty()) {
        if (error) *error = "unknown chat template: " + template_name;
        return false;
    }
    if (messages.empty()) {
        if (error) *error = "messages must not be empty";
        return false;
    }
    std::string prompt;
    if (tmpl == "raw") {
        for (size_t i = 0; i < messages.size(); ++i) {
            if (i) prompt += "\n";
            prompt += messages[i].content;
        }
        *out = std::move(prompt);
        return true;
    }
    if (tmpl == "chatml") {
        for (const auto& m : messages) {
            std::string role = NormalizeRole(m.role);
            if (role != "system" && role != "user" && role != "assistant") role = "user";
            prompt += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
        prompt += "<|im_start|>assistant\n";
        *out = std::move(prompt);
        return true;
    }
    // llama / mistral instruction format.
    std::string system;
    std::vector<ChatMessage> turns;
    bool seen_non_system = false;
    for (const auto& m : messages) {
        std::string role = NormalizeRole(m.role);
        if (role == "system" && !seen_non_system) {
            if (!system.empty()) system += "\n";
            system += m.content;
            continue;
        }
        seen_non_system = true;
        if (role != "system" && role != "user" && role != "assistant") role = "user";
        turns.push_back({role, m.content});
    }
    if (turns.empty()) {
        // Only a system message was provided; treat it as the user turn.
        turns.push_back({"user", system});
        system.clear();
    }
    bool first_user = true;
    for (const auto& m : turns) {
        if (m.role == "system") {
            prompt += "<s>[INST] ";
            if (!system.empty()) {
                prompt += "<<SYS>>\n" + system + "\n<</SYS>>\n\n";
                system.clear();
            }
            prompt += m.content + " [/INST]";
            first_user = false;
        } else if (m.role == "user") {
            prompt += "<s>[INST] ";
            if (first_user && !system.empty()) {
                prompt += "<<SYS>>\n" + system + "\n<</SYS>>\n\n";
                system.clear();
            }
            prompt += m.content + " [/INST]";
            first_user = false;
        } else {
            prompt += " " + m.content + "</s>";
        }
    }
    if (!turns.empty() && turns.back().role != "user") {
        // Continue after a pre-filled assistant turn.
        prompt += "<s>[INST] ";
    }
    *out = std::move(prompt);
    return true;
}

}  // namespace agserve::server
