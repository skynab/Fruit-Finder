#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/fruit.hpp"
#include "fruitfinder/sources/cutouts.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fruitfinder {

/// Settings for generating a domain-randomised synthetic training set.
struct DatasetOptions {
    int count = 2000;              ///< total images
    double val_fraction = 0.1;     ///< share of images in the validation split
    cv::Size size{640, 640};       ///< image size
    double mono_fraction = 0.5;    ///< share of grayscale images (OptiTrack-like)
    int min_fruit = 1;             ///< fruit per image
    int max_fruit = 12;
    double clutter = 0.7;          ///< probability of background clutter (non-fruit shapes)
    double blur = 0.3;             ///< probability of motion blur
    int jpeg_quality = 95;
    uint64_t seed = 1;
    int preview = 0;               ///< also save the first N images with boxes drawn
                                   ///< (<out>/preview/) to check the labels by eye

    // Real-photo material (empty = drawn fruit on drawn backgrounds only).
    std::filesystem::path cutouts;     ///< photo cutouts, <dir>/<class>/*.png
                                       ///< (training/make_cutouts.py)
    double cutout_prob = 1.0;          ///< share of fruit pasted from a cutout when their
                                       ///< class has cutouts (others are drawn)
    std::filesystem::path backgrounds; ///< background photos (*.jpg, *.png), e.g. frames of
                                       ///< the empty scene from the real camera
    double background_prob = 1.0;      ///< share of images on a background photo
};

/// Real-photo material for a dataset, loaded once from DatasetOptions.
struct DatasetAssets {
    std::optional<CutoutLibrary> cutouts;
    std::vector<std::filesystem::path> backgrounds;
};

/// Load the cutouts and background list named in @p opts. Returns nullopt (and logs) when a
/// folder that was named is missing or empty.
[[nodiscard]] std::optional<DatasetAssets> loadDatasetAssets(const DatasetOptions& opts);

struct DatasetStats {
    int train_images = 0;
    int val_images = 0;
    int objects = 0;
    std::array<int, kFruitClassCount> per_class{};
};

/// A random scene for one training image (deterministic for a given @p rng state).
/// Fruit are placed so that no fruit is more than ~35% covered by another, and each is
/// mostly inside the image, so every visible fruit can be labelled. With @p assets, fruit
/// of classes that have cutouts are pasted from photos (randomly flipped, colour-jittered)
/// and backgrounds are random crops of the background photos.
[[nodiscard]] SynthScene randomTrainingScene(cv::RNG& rng, const DatasetOptions& opts, bool mono,
                                             const DatasetAssets* assets = nullptr);

/// Render one image + its labels from a scene: applies lighting/colour jitter, optional
/// motion blur and the grayscale conversion. Boxes are clipped to the image.
struct TrainingSample {
    cv::Mat image;  ///< BGR8 or Mono8
    std::vector<std::pair<FruitClass, cv::Rect2f>> boxes;
};
[[nodiscard]] TrainingSample renderTrainingSample(const SynthScene& scene, cv::RNG& rng,
                                                  const DatasetOptions& opts);

/// Write a dataset in COCO 2017 layout, which YOLOX (and most detection frameworks) read
/// directly:
///
///   <out>/train2017/000001.jpg …        <out>/val2017/…
///   <out>/annotations/instances_train2017.json, instances_val2017.json
///   <out>/dataset.yaml                   options, counts and the class list
///
/// Category ids 1..10 follow FruitClass order (banana, apple, orange, lemon, grape,
/// blueberry, strawberry, pineapple, watermelon, pear).
[[nodiscard]] std::optional<DatasetStats> generateSyntheticDataset(
    const std::filesystem::path& out_dir, const DatasetOptions& opts);

}  // namespace fruitfinder
