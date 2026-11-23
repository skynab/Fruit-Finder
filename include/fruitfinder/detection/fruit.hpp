#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

namespace fruitfinder {

enum class FruitClass : uint8_t {
    Banana,
    Apple,
    Orange,
    Lemon,
    Grape,
    Blueberry,
    Strawberry,
    Pineapple,
    Watermelon,
    Pear,
    Unknown,
};

inline constexpr int kFruitClassCount = static_cast<int>(FruitClass::Unknown);

[[nodiscard]] const char* toString(FruitClass c);

/// Case-insensitive; accepts simple plurals ("grapes", "blueberries").
[[nodiscard]] std::optional<FruitClass> parseFruitClass(std::string_view name);

/// Drawing colour for a class (BGR).
[[nodiscard]] cv::Scalar fruitColor(FruitClass c);

/// Hue interval in OpenCV units (0–180). lo > hi wraps around red (e.g. 170..10).
struct HueRange {
    int lo = 0;
    int hi = 180;
};

/// Colour and shape rules for the classical (non-learned) detector.
struct ClassicalRule {
    bool enabled = false;
    std::vector<HueRange> hue;
    int s_min = 60;
    int s_max = 255;
    int v_min = 40;
    int v_max = 255;
    float aspect_min = 1.0f;       ///< long side / short side of the min-area rectangle
    float aspect_max = 100.0f;
    float circularity_min = 0.0f;  ///< 4·π·area / perimeter²  (1 = perfect circle)
    float circularity_max = 1.5f;
    float solidity_min = 0.0f;     ///< area / convex hull area
    float solidity_max = 1.0f;
    float min_area_px = 0.0f;
};

struct FruitInfo {
    FruitClass cls = FruitClass::Unknown;
    cv::Size2f size_mm;   ///< typical size, for later physical-size checks
    ClassicalRule classical;
};

/// Per-class knowledge: physical size and classical-detector rules.
struct FruitCatalog {
    std::vector<FruitInfo> fruits;
    [[nodiscard]] const FruitInfo* find(FruitClass c) const;
};

/// Built-in catalog (same content as config/fruit_catalog.yaml).
[[nodiscard]] FruitCatalog defaultFruitCatalog();

/// Load a catalog from YAML/JSON. Returns nullopt (and logs) on error.
[[nodiscard]] std::optional<FruitCatalog> loadFruitCatalog(const std::filesystem::path& path);

}  // namespace fruitfinder
