#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "fruitfinder/core/frame_pool.hpp"
#include "fruitfinder/core/latest_slot.hpp"
#include "fruitfinder/core/spsc_ring.hpp"
#include "fruitfinder/platform/thread_util.hpp"

using namespace fruitfinder;

TEST(SpscRing, FifoAndCapacity) {
    SpscRing<int> ring(3);  // rounds up to 4
    EXPECT_EQ(ring.capacity(), 4u);
    for (int i = 0; i < 4; ++i) {
        int v = i;
        EXPECT_TRUE(ring.tryPush(std::move(v)));
    }
    int extra = 99;
    EXPECT_FALSE(ring.tryPush(std::move(extra)));
    EXPECT_EQ(extra, 99);  // untouched when full
    int out = -1;
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(ring.tryPop(out));
        EXPECT_EQ(out, i);
    }
    EXPECT_FALSE(ring.tryPop(out));
}

TEST(SpscRing, MoveOnlyItems) {
    SpscRing<std::unique_ptr<int>> ring(2);
    auto p = std::make_unique<int>(7);
    ASSERT_TRUE(ring.tryPush(std::move(p)));
    std::unique_ptr<int> out;
    ASSERT_TRUE(ring.tryPop(out));
    EXPECT_EQ(*out, 7);
}

TEST(SpscRing, TwoThreadsDeliverEverythingInOrder) {
    SpscRing<uint32_t> ring(64);
    constexpr uint32_t kN = 200000;
    std::thread producer([&] {
        for (uint32_t i = 0; i < kN;) {
            uint32_t v = i;
            if (ring.tryPush(std::move(v))) {
                ++i;
            } else {
                std::this_thread::yield();
            }
        }
        ring.close();
    });
    uint32_t expected = 0;
    uint32_t v = 0;
    bool in_order = true;
    while (ring.popWait(v)) {
        in_order = in_order && v == expected;
        ++expected;
    }
    producer.join();
    EXPECT_TRUE(in_order);
    EXPECT_EQ(expected, kN);
}

TEST(SpscRing, CloseWakesBlockedConsumer) {
    SpscRing<int> ring(4);
    std::atomic<bool> returned{false};
    std::thread consumer([&] {
        int v = 0;
        EXPECT_FALSE(ring.popWait(v));
        returned = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(returned.load());
    ring.close();
    consumer.join();
    EXPECT_TRUE(returned.load());
}

TEST(LatestSlot, KeepsOnlyNewest) {
    LatestSlot<int> slot;
    EXPECT_FALSE(slot.put(1));
    EXPECT_TRUE(slot.put(2));  // replaced 1
    int v = 0;
    ASSERT_TRUE(slot.tryTake(v));
    EXPECT_EQ(v, 2);
    EXPECT_FALSE(slot.tryTake(v));
}

TEST(LatestSlot, TakeBlocksUntilPutOrClose) {
    LatestSlot<int> slot;
    std::thread t([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        slot.put(5);
    });
    int v = 0;
    ASSERT_TRUE(slot.take(v));
    EXPECT_EQ(v, 5);
    t.join();
    slot.close();
    EXPECT_FALSE(slot.take(v));
}

TEST(FramePool, RecyclesFrames) {
    auto pool = FramePool::create(2, {64, 48}, PixelFormat::Mono8);
    EXPECT_EQ(pool->available(), 2u);
    FramePtr a = pool->acquire();
    FramePtr b = pool->acquire();
    ASSERT_TRUE(a && b);
    EXPECT_EQ(a->image.size(), cv::Size(64, 48));
    EXPECT_EQ(a->image.type(), CV_8UC1);
    EXPECT_EQ(pool->acquire(), nullptr);  // exhausted
    const uint8_t* buf = a->image.data;
    a.reset();
    EXPECT_EQ(pool->available(), 1u);
    FramePtr c = pool->acquire();
    ASSERT_TRUE(c);
    EXPECT_EQ(c->image.data, buf);  // same buffer, no reallocation
}

TEST(FramePool, OutlivesPoolHandle) {
    FramePtr f;
    {
        auto pool = FramePool::create(1, {8, 8}, PixelFormat::BGR8);
        f = pool->acquire();
    }
    ASSERT_TRUE(f);
    f->image.setTo(cv::Scalar::all(1));  // pool kept alive by the frame
    f.reset();
}

TEST(ThreadUtil, CallsDoNotCrash) {
    platform::setCurrentThreadName("ff-test");
    // Priority changes may be refused without special rights; either result is fine.
    (void)platform::setCurrentThreadPriority(platform::ThreadPriority::High);
    (void)platform::setCurrentThreadPriority(platform::ThreadPriority::Normal);
}
