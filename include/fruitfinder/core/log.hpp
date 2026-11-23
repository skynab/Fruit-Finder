#pragma once

#include <cstdio>
#include <string>

namespace fruitfinder {

/// Minimal logging to stderr. Kept tiny on purpose; swap for a real logger if needed.
enum class LogLevel { Debug, Info, Warn, Error };

void setLogLevel(LogLevel level);
[[nodiscard]] LogLevel logLevel();
void logMessage(LogLevel level, const std::string& msg);

inline void logDebug(const std::string& m) { logMessage(LogLevel::Debug, m); }
inline void logInfo(const std::string& m) { logMessage(LogLevel::Info, m); }
inline void logWarn(const std::string& m) { logMessage(LogLevel::Warn, m); }
inline void logError(const std::string& m) { logMessage(LogLevel::Error, m); }

}  // namespace fruitfinder
