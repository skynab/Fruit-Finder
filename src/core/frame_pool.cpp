#include "fruitfinder/core/frame_pool.hpp"

namespace fruitfinder {

std::shared_ptr<FramePool> FramePool::create(size_t count, cv::Size size, PixelFormat format) {
    std::shared_ptr<FramePool> pool(new FramePool());
    pool->capacity_ = count;
    pool->storage_.reserve(count);
    pool->free_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto f = std::make_unique<Frame>();
        f->format = format;
        if (size.width > 0 && size.height > 0) {
            f->image.create(size, matType(format));
        }
        pool->free_.push_back(f.get());
        pool->storage_.push_back(std::move(f));
    }
    return pool;
}

FramePtr FramePool::acquire() {
    Frame* f = nullptr;
    {
        const std::lock_guard<std::mutex> lock(m_);
        if (free_.empty()) {
            return nullptr;
        }
        f = free_.back();
        free_.pop_back();
    }
    // The deleter keeps the pool alive while any of its frames is in use.
    std::weak_ptr<FramePool> weak = weak_from_this();
    std::shared_ptr<FramePool> self = weak.lock();
    return FramePtr(f, [self](Frame* p) { self->release(p); });
}

void FramePool::release(Frame* f) {
    const std::lock_guard<std::mutex> lock(m_);
    free_.push_back(f);
}

size_t FramePool::available() const {
    const std::lock_guard<std::mutex> lock(m_);
    return free_.size();
}

}  // namespace fruitfinder
