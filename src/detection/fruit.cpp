#include "fruitfinder/detection/fruit.hpp"

#include <algorithm>
#include <cctype>

#include "fruitfinder/core/config_file.hpp"
#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

namespace {

struct ClassName {
    FruitClass cls;
    const char* name;
    const char* plural;
};

constexpr ClassName kNames[] = {
    {FruitClass::Banana, "banana", "bananas"},
    {FruitClass::Apple, "apple", "apples"},
    {FruitClass::Orange, "orange", "oranges"},
    {FruitClass::Lemon, "lemon", "lemons"},
    {FruitClass::Grape, "grape", "grapes"},
    {FruitClass::Blueberry, "blueberry", "blueberries"},
    {FruitClass::Strawberry, "strawberry", "strawberries"},
    {FruitClass::Pineapple, "pineapple", "pineapples"},
    {FruitClass::Watermelon, "watermelon", "watermelons"},
    {FruitClass::Pear, "pear", "pears"},
};

std::string lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

}  // namespace

const char* toString(FruitClass c) {
    for (const auto& n : kNames) {
        if (n.cls == c) {
            return n.name;
        }
    }
    return "unknown";
}

std::optional<FruitClass> parseFruitClass(std::string_view name) {
    const std::string l = lower(name);
    for (const auto& n : kNames) {
        if (l == n.name || l == n.plural) {
            return n.cls;
        }
    }
    if (l == "unknown") {
        return FruitClass::Unknown;
    }
    return std::nullopt;
}

cv::Scalar fruitColor(FruitClass c) {
    switch (c) {
        case FruitClass::Banana: return {0, 230, 255};
        case FruitClass::Apple: return {40, 40, 255};
        case FruitClass::Orange: return {0, 150, 255};
        case FruitClass::Lemon: return {80, 255, 230};
        case FruitClass::Grape: return {200, 60, 170};
        case FruitClass::Blueberry: return {255, 120, 60};
        case FruitClass::Strawberry: return {120, 60, 240};
        case FruitClass::Pineapple: return {40, 190, 220};
        case FruitClass::Watermelon: return {60, 220, 60};
        case FruitClass::Pear: return {90, 230, 160};
        case FruitClass::Unknown: return {200, 200, 200};
    }
    return {200, 200, 200};
}

const FruitInfo* FruitCatalog::find(FruitClass c) const {
    for (const auto& f : fruits) {
        if (f.cls == c) {
            return &f;
        }
    }
    return nullptr;
}

FruitCatalog defaultFruitCatalog() {
    // Rough colour/shape rules. They are a development stand-in: they work on plain
    // backgrounds and synthetic scenes, not in clutter, and never on grayscale input.
    const auto rule = [](std::vector<HueRange> hue, int s_min, int v_min, float a_min,
                         float a_max, float circ_min, float circ_max, float sol_min,
                         float sol_max) {
        ClassicalRule r;
        r.enabled = true;
        r.hue = std::move(hue);
        r.s_min = s_min;
        r.v_min = v_min;
        r.aspect_min = a_min;
        r.aspect_max = a_max;
        r.circularity_min = circ_min;
        r.circularity_max = circ_max;
        r.solidity_min = sol_min;
        r.solidity_max = sol_max;
        return r;
    };

    FruitCatalog cat;
    //                    class                  size mm      hue        S    V   aspect      circ        solidity
    cat.fruits.push_back({FruitClass::Apple, {80, 80}, rule({{170, 10}}, 90, 35, 1.0f, 1.4f, 0.70f, 1.5f, 0.88f, 1.0f)});
    cat.fruits.push_back({FruitClass::Orange, {75, 75}, rule({{8, 21}}, 120, 70, 1.0f, 1.3f, 0.75f, 1.5f, 0.90f, 1.0f)});
    cat.fruits.push_back({FruitClass::Lemon, {70, 55}, rule({{21, 36}}, 90, 35, 1.15f, 1.6f, 0.65f, 1.5f, 0.90f, 1.0f)});
    cat.fruits.push_back({FruitClass::Banana, {190, 38}, rule({{18, 36}}, 90, 35, 1.9f, 100.f, 0.0f, 0.65f, 0.40f, 0.95f)});
    cat.fruits.push_back({FruitClass::Grape, {18, 18}, rule({{125, 165}}, 60, 40, 1.0f, 3.0f, 0.0f, 1.5f, 0.50f, 1.0f)});
    cat.fruits.push_back({FruitClass::Blueberry, {12, 12}, rule({{100, 125}}, 60, 30, 1.0f, 1.5f, 0.65f, 1.5f, 0.85f, 1.0f)});
    cat.fruits.push_back({FruitClass::Watermelon, {300, 230}, rule({{35, 85}}, 60, 40, 1.0f, 1.8f, 0.50f, 1.5f, 0.80f, 1.0f)});
    // No reliable colour rule (would be confused with apple / orange): learned detector only.
    cat.fruits.push_back({FruitClass::Strawberry, {35, 45}, {}});
    cat.fruits.push_back({FruitClass::Pineapple, {130, 250}, {}});
    cat.fruits.push_back({FruitClass::Pear, {70, 100}, {}});
    return cat;
}

std::optional<FruitCatalog> loadFruitCatalog(const std::filesystem::path& path) {
    cv::FileStorage fs;
    try {
        if (!openConfigFile(fs, path)) {
            logError("Could not open fruit catalog " + path.string());
            return std::nullopt;
        }
    } catch (const cv::Exception& e) {
        logError("Could not parse fruit catalog " + path.string() + ": " + e.what());
        return std::nullopt;
    }
    const cv::FileNode list = fs["fruits"];
    if (list.empty() || !list.isSeq()) {
        logError("Fruit catalog needs a 'fruits' list: " + path.string());
        return std::nullopt;
    }
    const auto num = [](const cv::FileNode& n, const char* key, double def) {
        const cv::FileNode v = n[key];
        return v.empty() ? def : static_cast<double>(v);
    };

    FruitCatalog cat;
    for (const auto& n : list) {
        FruitInfo info;
        const std::string name = static_cast<std::string>(n["class"]);
        const auto cls = parseFruitClass(name);
        if (!cls || *cls == FruitClass::Unknown) {
            logError("Unknown fruit class '" + name + "' in " + path.string());
            return std::nullopt;
        }
        info.cls = *cls;
        const cv::FileNode size = n["size_mm"];
        if (size.isSeq() && size.size() >= 2) {
            info.size_mm = {static_cast<float>(size[0]), static_cast<float>(size[1])};
        }
        const cv::FileNode c = n["classical"];
        if (!c.empty()) {
            ClassicalRule& r = info.classical;
            r.enabled = num(c, "enabled", 1) != 0;
            const cv::FileNode hue = c["hue"];
            // Either one range [lo, hi] or a list of ranges [[lo, hi], [lo, hi]].
            if (hue.isSeq() && hue.size() >= 2 && !hue[0].isSeq()) {
                r.hue.push_back({static_cast<int>(hue[0]), static_cast<int>(hue[1])});
            } else if (hue.isSeq()) {
                for (const auto& h : hue) {
                    if (h.isSeq() && h.size() >= 2) {
                        r.hue.push_back({static_cast<int>(h[0]), static_cast<int>(h[1])});
                    }
                }
            }
            r.s_min = static_cast<int>(num(c, "s_min", r.s_min));
            r.s_max = static_cast<int>(num(c, "s_max", r.s_max));
            r.v_min = static_cast<int>(num(c, "v_min", r.v_min));
            r.v_max = static_cast<int>(num(c, "v_max", r.v_max));
            r.aspect_min = static_cast<float>(num(c, "aspect_min", r.aspect_min));
            r.aspect_max = static_cast<float>(num(c, "aspect_max", r.aspect_max));
            r.circularity_min = static_cast<float>(num(c, "circularity_min", r.circularity_min));
            r.circularity_max = static_cast<float>(num(c, "circularity_max", r.circularity_max));
            r.solidity_min = static_cast<float>(num(c, "solidity_min", r.solidity_min));
            r.solidity_max = static_cast<float>(num(c, "solidity_max", r.solidity_max));
            r.min_area_px = static_cast<float>(num(c, "min_area_px", r.min_area_px));
            if (r.enabled && r.hue.empty()) {
                logError("Classical rule for " + name + " is enabled but has no hue range");
                return std::nullopt;
            }
        }
        cat.fruits.push_back(info);
    }
    return cat;
}

}  // namespace fruitfinder
