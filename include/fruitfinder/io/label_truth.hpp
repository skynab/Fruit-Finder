#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fruitfinder {

/// Ground truth for one frame, or nullopt when the frame is not labelled (not scored).
using FrameTruth = std::function<std::optional<std::vector<GroundTruth>>(const Frame&)>;

/// Hand-made labels for recorded footage, for --eval on real video.
///
/// Formats (chosen from the file):
///  - MOT, as CVAT exports it ("MOT 1.1"): gt.txt with rows
///      frame, track_id, x, y, w, h, not_ignored, class_id, visibility
///    frame numbers start at 1 and count frames in the order they were labelled; class ids
///    index labels.txt (one class name per line, beside gt.txt). A folder holding
///    gt/gt.txt (CVAT's unzipped export) works too. Rows with not_ignored = 0 or
///    visibility < 0.5 (CVAT's "occluded") are ignored: neither a hit nor a miss.
///  - Fruit-Finder's ground-truth CSV (--ground_truth, or written by hand): a header with
///    at least frame, label, x, y, w, h; optional object_id and visible. `frame` is the
///    frame id (frames.csv of a recording).
///
/// Every frame from the first to the last labelled one is scored; a frame in that range
/// without rows has no fruit. Frames outside it are not scored, so a part of a clip can be
/// labelled. Labels that are not fruit names are skipped by the evaluators.
class LabelTruth {
public:
    /// @param position_ids  frame id at each position of the source (a recording's
    ///                      frames.csv order, ReplaySource::frameIds()); empty = a frame's
    ///                      id is its position (video files, image folders).
    [[nodiscard]] static std::optional<LabelTruth> load(
        const std::filesystem::path& path, const std::vector<uint64_t>& position_ids = {});

    /// Truth for the frame with this id; nullopt outside the labelled range.
    [[nodiscard]] std::optional<std::vector<GroundTruth>> at(uint64_t frame_id) const;

    [[nodiscard]] size_t boxes() const { return boxes_; }
    [[nodiscard]] uint64_t firstId() const { return lo_; }
    [[nodiscard]] uint64_t lastId() const { return hi_; }
    [[nodiscard]] std::string describe() const;

private:
    std::map<uint64_t, std::vector<GroundTruth>> by_id_;
    uint64_t lo_ = 0;
    uint64_t hi_ = 0;
    size_t boxes_ = 0;
    std::string what_;
};

}  // namespace fruitfinder
