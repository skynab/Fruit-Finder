#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace fruitfinder {

struct SynthScene;

/// A folder of real fruit cut out of photos (training/make_cutouts.py):
///
///   <dir>/<label>/*.png     BGRA (alpha = the fruit's outline), cropped to the fruit
///
/// Only file names are kept; images are read when used.
class CutoutLibrary {
public:
    /// Scan @p dir. Returns nullopt (and logs) when it is missing or holds no cutouts.
    [[nodiscard]] static std::optional<CutoutLibrary> load(const std::filesystem::path& dir);

    [[nodiscard]] bool has(const std::string& label) const { return files_.count(label) != 0; }
    /// Cutout files for @p label (empty when there are none).
    [[nodiscard]] const std::vector<std::filesystem::path>& files(const std::string& label) const;
    [[nodiscard]] std::vector<std::string> labels() const;
    [[nodiscard]] size_t size() const;
    [[nodiscard]] const std::filesystem::path& dir() const { return dir_; }

private:
    std::filesystem::path dir_;
    std::map<std::string, std::vector<std::filesystem::path>> files_;
};

/// Read a cutout as BGRA (CV_8UC4). Images without alpha get an opaque one; grey ones are
/// turned into BGR. Empty on error.
[[nodiscard]] cv::Mat loadCutout(const std::filesystem::path& file);

/// Draw every object of @p scene whose label has cutouts in @p lib as a real fruit:
/// shape becomes SynthShape::Sprite with a cutout picked by the scene seed and object
/// index, scaled so its longest side matches the object's length (an ellipse's longer
/// axis, a banana's length, a cluster's larger extent). Returns how many objects changed.
int applyCutouts(SynthScene& scene, const CutoutLibrary& lib);

}  // namespace fruitfinder
