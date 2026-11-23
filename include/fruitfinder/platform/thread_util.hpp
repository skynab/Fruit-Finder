#pragma once

#include <string>

namespace fruitfinder::platform {

enum class ThreadPriority {
    Normal,
    High,      ///< above normal: capture and tracking threads
    Highest,   ///< time-critical where the OS allows it without special rights
};

/// Best effort: raise or lower the calling thread's scheduling priority.
/// Windows: SetThreadPriority. Linux: niceness (real-time policies need root, not used).
/// macOS: QoS class. Returns false if the OS refused; the thread keeps running normally.
bool setCurrentThreadPriority(ThreadPriority priority);

/// Name the calling thread for debuggers and profilers (best effort, may be truncated).
void setCurrentThreadName(const std::string& name);

}  // namespace fruitfinder::platform
