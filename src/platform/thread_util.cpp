#include "fruitfinder/platform/thread_util.hpp"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#else
#include <pthread.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace fruitfinder::platform {

bool setCurrentThreadPriority(ThreadPriority priority) {
#if defined(_WIN32)
    int p = THREAD_PRIORITY_NORMAL;
    if (priority == ThreadPriority::High) {
        p = THREAD_PRIORITY_ABOVE_NORMAL;
    } else if (priority == ThreadPriority::Highest) {
        p = THREAD_PRIORITY_HIGHEST;
    }
    return SetThreadPriority(GetCurrentThread(), p) != 0;
#elif defined(__APPLE__)
    qos_class_t q = QOS_CLASS_DEFAULT;
    if (priority == ThreadPriority::High) {
        q = QOS_CLASS_USER_INITIATED;
    } else if (priority == ThreadPriority::Highest) {
        q = QOS_CLASS_USER_INTERACTIVE;
    }
    return pthread_set_qos_class_self_np(q, 0) == 0;
#else
    // Per-thread niceness on Linux. Lowering niceness below 0 needs CAP_SYS_NICE; when
    // refused the thread simply keeps its normal priority.
    int nice_value = 0;
    if (priority == ThreadPriority::High) {
        nice_value = -5;
    } else if (priority == ThreadPriority::Highest) {
        nice_value = -10;
    }
    const auto tid = static_cast<id_t>(syscall(SYS_gettid));
    return setpriority(PRIO_PROCESS, tid, nice_value) == 0;
#endif
}

void setCurrentThreadName(const std::string& name) {
#if defined(_WIN32)
    // SetThreadDescription exists on Windows 10 1607+; look it up so older systems still run.
    using SetDesc = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    static const auto fn = reinterpret_cast<SetDesc>(reinterpret_cast<void*>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription")));
    if (fn) {
        const std::wstring wide(name.begin(), name.end());
        fn(GetCurrentThread(), wide.c_str());
    }
#elif defined(__APPLE__)
    pthread_setname_np(name.substr(0, 63).c_str());
#else
    pthread_setname_np(pthread_self(), name.substr(0, 15).c_str());
#endif
}

}  // namespace fruitfinder::platform
