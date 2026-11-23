#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace fruitfinder {

/// Bounded, lock-free single-producer / single-consumer queue.
///
/// Exactly one thread may call the producer functions (tryPush) and exactly one other
/// thread the consumer functions (tryPop, popWait). The consumer can block in popWait()
/// without spinning: it sleeps on an atomic counter that the producer bumps after every
/// push (C++20 atomic wait/notify, which maps to WaitOnAddress / futex / ulock).
template <typename T>
class SpscRing {
public:
    /// @param capacity  rounded up to a power of two (minimum 2).
    explicit SpscRing(size_t capacity) {
        size_t cap = 2;
        while (cap < capacity) {
            cap <<= 1;
        }
        mask_ = cap - 1;
        slots_ = std::make_unique<std::optional<T>[]>(cap);
    }

    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;

    [[nodiscard]] size_t capacity() const { return mask_ + 1; }

    /// Producer: add an item. Returns false (and leaves @p item untouched) when full.
    bool tryPush(T&& item) {
        const uint64_t w = write_.load(std::memory_order_relaxed);
        if (w - read_.load(std::memory_order_acquire) > mask_) {
            return false;
        }
        slots_[w & mask_].emplace(std::move(item));
        write_.store(w + 1, std::memory_order_release);
        signal_.fetch_add(1, std::memory_order_release);
        signal_.notify_one();
        return true;
    }

    /// Consumer: take the oldest item if there is one.
    bool tryPop(T& out) {
        const uint64_t r = read_.load(std::memory_order_relaxed);
        if (r == write_.load(std::memory_order_acquire)) {
            return false;
        }
        auto& slot = slots_[r & mask_];
        out = std::move(*slot);
        slot.reset();
        read_.store(r + 1, std::memory_order_release);
        return true;
    }

    /// Consumer: block until an item arrives or close() is called. Returns false only
    /// when the ring is closed and empty.
    bool popWait(T& out) {
        for (;;) {
            const uint32_t s = signal_.load(std::memory_order_acquire);
            if (tryPop(out)) {
                return true;
            }
            if (closed_.load(std::memory_order_acquire)) {
                return tryPop(out);
            }
            signal_.wait(s, std::memory_order_acquire);
        }
    }

    /// Either side: wake a blocked consumer and make further popWait() calls return once
    /// the ring is drained.
    void close() {
        closed_.store(true, std::memory_order_release);
        signal_.fetch_add(1, std::memory_order_release);
        signal_.notify_all();
    }

    [[nodiscard]] bool closed() const { return closed_.load(std::memory_order_acquire); }

    /// Approximate number of queued items (exact when called from either end while the
    /// other end is idle).
    [[nodiscard]] size_t size() const {
        return static_cast<size_t>(write_.load(std::memory_order_acquire) -
                                   read_.load(std::memory_order_acquire));
    }

private:
    // Typical cache line size. (std::hardware_destructive_interference_size triggers a
    // GCC warning when used in headers, and CI builds with warnings as errors.)
    static constexpr size_t kLine = 64;
    // The producer- and consumer-owned indices are kept a cache line apart with explicit
    // padding (alignas would also work, but MSVC warns about the resulting padding).
    std::unique_ptr<std::optional<T>[]> slots_;
    size_t mask_ = 0;
    [[maybe_unused]] char pad0_[kLine] = {};
    std::atomic<uint64_t> write_{0};
    [[maybe_unused]] char pad1_[kLine] = {};
    std::atomic<uint64_t> read_{0};
    [[maybe_unused]] char pad2_[kLine] = {};
    std::atomic<uint32_t> signal_{0};
    std::atomic<bool> closed_{false};
};

}  // namespace fruitfinder
