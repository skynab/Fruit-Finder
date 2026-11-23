#include "fruitfinder/core/log.hpp"

#include <atomic>
#include <mutex>

namespace fruitfinder {

namespace {
std::atomic<LogLevel> g_level{LogLevel::Info};
std::mutex g_mutex;

const char* prefix(LogLevel level) {
    switch (level) {
        case LogLevel::Debug:
            return "[debug] ";
        case LogLevel::Info:
            return "";
        case LogLevel::Warn:
            return "[warn] ";
        case LogLevel::Error:
            return "[error] ";
    }
    return "";
}
}  // namespace

void setLogLevel(LogLevel level) { g_level = level; }

LogLevel logLevel() { return g_level; }

void logMessage(LogLevel level, const std::string& msg) {
    if (level < g_level.load()) {
        return;
    }
    const std::lock_guard<std::mutex> lock(g_mutex);
    std::FILE* out = level >= LogLevel::Warn ? stderr : stdout;
    std::fprintf(out, "%s%s\n", prefix(level), msg.c_str());
    std::fflush(out);
}

}  // namespace fruitfinder
