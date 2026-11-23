#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace fruitfinder {

/// Appends little-endian values to a byte buffer (wire formats are little-endian on every
/// platform, independent of the host's byte order).
class ByteWriter {
public:
    explicit ByteWriter(std::vector<std::byte>& buf) : buf_(buf) {}
    void bytes(std::span<const std::byte> b) { buf_.insert(buf_.end(), b.begin(), b.end()); }
    void u8(uint8_t v) { buf_.push_back(static_cast<std::byte>(v)); }
    void u16(uint16_t v) { put(v, 2); }
    void u32(uint32_t v) { put(v, 4); }
    void u64(uint64_t v) { put(v, 8); }
    void i64(int64_t v) { put(static_cast<uint64_t>(v), 8); }
    void f32(float v) { u32(std::bit_cast<uint32_t>(v)); }
    void f64(double v) { u64(std::bit_cast<uint64_t>(v)); }

private:
    void put(uint64_t v, int n) {
        for (int i = 0; i < n; ++i) {
            buf_.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFFu));
        }
    }
    std::vector<std::byte>& buf_;
};

/// Reads little-endian values. The caller checks the size first; reads past the end
/// return 0.
class ByteReader {
public:
    explicit ByteReader(std::span<const std::byte> data) : data_(data) {}
    uint8_t u8() { return static_cast<uint8_t>(get(1)); }
    uint16_t u16() { return static_cast<uint16_t>(get(2)); }
    uint32_t u32() { return static_cast<uint32_t>(get(4)); }
    uint64_t u64() { return get(8); }
    int64_t i64() { return static_cast<int64_t>(get(8)); }
    float f32() { return std::bit_cast<float>(u32()); }
    double f64() { return std::bit_cast<double>(u64()); }
    [[nodiscard]] size_t position() const { return pos_; }

private:
    uint64_t get(int n) {
        uint64_t v = 0;
        for (int i = 0; i < n; ++i) {
            const size_t at = pos_ + static_cast<size_t>(i);
            if (at < data_.size()) {
                v |= static_cast<uint64_t>(data_[at]) << (8 * i);
            }
        }
        pos_ += static_cast<size_t>(n);
        return v;
    }
    std::span<const std::byte> data_;
    size_t pos_ = 0;
};

}  // namespace fruitfinder
