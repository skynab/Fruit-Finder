#pragma once

#include <condition_variable>
#include <mutex>
#include <optional>
#include <utility>

namespace fruitfinder {

/// A one-item mailbox that always holds the newest value: put() overwrites anything not
/// yet taken. Used to hand the latest frame to the (slower) detector thread, so the
/// detector never works through a backlog of stale frames.
template <typename T>
class LatestSlot {
public:
    /// Store @p value, replacing an untaken one. Returns true if a value was replaced.
    bool put(T value) {
        bool replaced = false;
        {
            const std::lock_guard<std::mutex> lock(m_);
            replaced = value_.has_value();
            value_ = std::move(value);
        }
        cv_.notify_one();
        return replaced;
    }

    /// Block until a value is available (returns true) or close() is called (false).
    bool take(T& out) {
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait(lock, [&] { return value_.has_value() || closed_; });
        if (!value_) {
            return false;
        }
        out = std::move(*value_);
        value_.reset();
        return true;
    }

    /// Non-blocking take.
    bool tryTake(T& out) {
        const std::lock_guard<std::mutex> lock(m_);
        if (!value_) {
            return false;
        }
        out = std::move(*value_);
        value_.reset();
        return true;
    }

    [[nodiscard]] bool empty() const {
        const std::lock_guard<std::mutex> lock(m_);
        return !value_.has_value();
    }

    void close() {
        {
            const std::lock_guard<std::mutex> lock(m_);
            closed_ = true;
        }
        cv_.notify_all();
    }

private:
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::optional<T> value_;
    bool closed_ = false;
};

}  // namespace fruitfinder
