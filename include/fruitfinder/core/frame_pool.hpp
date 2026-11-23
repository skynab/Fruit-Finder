#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"

namespace fruitfinder {

using FramePtr = std::shared_ptr<Frame>;

/// Fixed set of preallocated frames shared between pipeline threads.
///
/// acquire() hands out a frame whose image buffer is already allocated; when the last
/// FramePtr to it is released, the frame returns to the pool instead of being freed.
/// This bounds memory and avoids allocating (and page-faulting) a multi-megabyte buffer
/// for every frame at high frame rates. Sources that write into the provided buffer
/// (via cv::Mat::create / copyTo) reuse it; others simply replace it.
class FramePool : public std::enable_shared_from_this<FramePool> {
public:
    /// Create a pool of @p count frames of @p size and @p format.
    static std::shared_ptr<FramePool> create(size_t count, cv::Size size, PixelFormat format);

    /// A free frame, or nullptr if all are in use.
    [[nodiscard]] FramePtr acquire();

    [[nodiscard]] size_t capacity() const { return capacity_; }
    [[nodiscard]] size_t available() const;

private:
    FramePool() = default;
    void release(Frame* f);

    mutable std::mutex m_;
    std::vector<std::unique_ptr<Frame>> storage_;
    std::vector<Frame*> free_;
    size_t capacity_ = 0;
};

}  // namespace fruitfinder
