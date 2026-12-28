#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace agserve::server {

double NowSeconds();
int64_t NowMillis();

// Cryptographically-seeded random hex string (2*bytes characters).
std::string RandomHex(size_t bytes);
std::string NewId(const std::string& prefix);

std::string FormatUtcRfc3339(int64_t epoch_ms);
std::string FormatDurationHuman(double seconds);

std::string ToLowerAscii(std::string s);
std::string TrimAscii(const std::string& s);
bool StartsWith(const std::string& s, const std::string& prefix);
bool EndsWith(const std::string& s, const std::string& suffix);
std::vector<std::string> Split(const std::string& s, char sep);

// Truncates to at most max_bytes without cutting a UTF-8 sequence in half.
std::string TruncateUtf8(const std::string& s, size_t max_bytes);
std::string UrlDecode(const std::string& s);
std::string Fnv1aHex64(const std::string& s);

bool FileExists(const std::string& path);
bool DirExists(const std::string& path);
int64_t FileSize(const std::string& path);
int64_t FileMtimeSeconds(const std::string& path);
std::string ReadFileBinary(const std::string& path, bool* ok = nullptr);
std::string ExecutablePath();
std::string DirName(const std::string& path);
std::string BaseName(const std::string& path);
std::string JoinPath(const std::string& a, const std::string& b);
std::string StemNoExt(const std::string& filename);

}  // namespace agserve::server
