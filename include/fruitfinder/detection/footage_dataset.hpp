#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "fruitfinder/detection/fruit.hpp"
#include "fruitfinder/io/label_truth.hpp"
#include "fruitfinder/sources/frame_source.hpp"

namespace fruitfinder {

/// Settings for turning hand-labelled footage into training images.
struct FootageDatasetOptions {
    int every = 1;              ///< keep every Nth labelled frame: neighbouring frames of a
                                ///< fast camera are near copies and add little
    double val_fraction = 0.0;  ///< share of the kept frames, taken from the end of the
                                ///< labelled stretch as one block, that goes to val2017 (a
                                ///< random split would put near copies on both sides)
    bool mono = false;          ///< convert colour frames to 8-bit grey (like `--mono`); grey
                                ///< frames (OptiTrack) are written as they are
    bool keep_empty = true;     ///< keep labelled frames without fruit: the real scene as
                                ///< negative examples
    int preview = 0;            ///< also save the first N images with boxes drawn
    std::string name_prefix;    ///< prepended to every file name, e.g. the clip name
};

struct FootageDatasetStats {
    int train_images = 0;
    int val_images = 0;
    int empty_images = 0;       ///< images (of the above) without fruit
    int objects = 0;
    int skipped_boxes = 0;      ///< labels that are not fruit (a hand), or boxes off the image
    std::array<int, kFruitClassCount> per_class{};
};

/// Writes the labelled frames of @p source as a COCO 2017 dataset (CocoWriter layout, PNG
/// images, lossless), plus <out>/dataset.yaml with what was done. The result merges with
/// other sets through training/merge_coco.py.
///
/// Only frames inside the labelled range of @p labels are used (see LabelTruth), so a
/// partly labelled clip is fine. Every labelled box of a fruit class becomes a box,
/// occluded ones included: the fruit is there, and a missing box would teach the model
/// that it is background. Labels that are not fruit names are dropped.
///
/// @param source        opened, not live (a recording, video file or image folder)
/// @param position_ids  frame id at each position of the source, as for LabelTruth::load
///                      (ReplaySource::frameIds(); empty = a frame's id is its position)
[[nodiscard]] std::optional<FootageDatasetStats> writeFootageDataset(
    IFrameSource& source, const LabelTruth& labels, const std::vector<uint64_t>& position_ids,
    const std::filesystem::path& out_dir, const FootageDatasetOptions& opts);

}  // namespace fruitfinder
