#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/detection.hpp"

namespace fruitfinder {

/// Small fruit (blueberries, single grapes, fruit far from the camera) for a network with a
/// fixed input: a full-frame pass shrinks a 1280-px frame to 640 px, so a 7-px blueberry
/// becomes 3.5 px, too small to find. This runs the inner detector on overlapping tiles of
/// the frame at full resolution (or enlarged, `zoom`), plus one full-frame pass for fruit too
/// big for the tiles, and merges the results.
///
///   tiles:   a grid of square tiles, net_px / zoom frame pixels each, spread evenly so that
///            neighbours share at least `overlap` of a tile. A DnnDetector runs each tile at
///            net_px (one loaded copy of the net per size, see DnnDetector::detect).
///   edges:   a fruit cut by a tile's inner edge appears whole in a neighbouring tile when it
///            fits in the overlap, or in the full-frame pass when it is bigger; so with the
///            full-frame pass on, tile detections touching an inner tile edge are dropped
///            instead of being reported as half fruit.
///            Near an inner edge (near_edge), a box mostly inside a bigger box of the same
///            class from the full-frame pass is also dropped: the model's box of a cut piece
///            often stops short of the cut.
///   merge:   per-class non-maximum suppression, then boxes that are nearly the same
///            (same_fruit_iou) keep only the best class.
///
/// Cost: about (tiled area x zoom^2) / net area passes, plus the full-frame one; e.g. 7
/// passes for 1280x1024 at net 640, zoom 1, and 21 at zoom 2. A frame that fits in one tile
/// (and no `roi`) gets one pass.
/// Grayscale frames, MonoSwitchDetector and non-DNN inner detectors work too (a non-DNN
/// detector sees each tile at its own size).
class TiledDetector final : public IDetector {
public:
    struct Options {
        int net_px = 0;               ///< network input side per tile; 0 = the model's own
                                      ///< (non-DNN inner detectors: 640)
        float zoom = 1.0f;            ///< network pixels per frame pixel in the tiles (> 1
                                      ///< enlarges tiny fruit; costs zoom^2 more)
        float overlap = 0.25f;        ///< least share of a tile its neighbour also covers;
                                      ///< fruit up to about this x tile side are whole in a tile
        bool full_frame = true;       ///< also one pass over the whole frame (big fruit)
        float edge_margin = 0.02f;    ///< a box within this x tile side of an inner tile edge
                                      ///< is cut by it (the model's box of a cut fruit often
                                      ///< stops a few pixels short of the cut)
        float near_edge = 0.15f;      ///< within this x tile side of an inner edge, a box
                                      ///< mostly inside a bigger same-class box of the
                                      ///< full-frame pass is a cut piece of that fruit
        float nms_iou = 0.5f;         ///< merging duplicates of a class from overlapping tiles
        float same_fruit_iou = 0.7f;  ///< boxes overlapping this much are one fruit whatever
                                      ///< their classes: the best-scoring one is kept
        cv::Rect roi;                 ///< tile only this part of the frame (frame pixels;
                                      ///< empty = all): where small fruit can be, to save
                                      ///< passes. The full-frame pass still sees everything.
    };

    /// What the last frame cost.
    struct Stats {
        int tiles = 0;          ///< tile passes (0: the frame fitted one pass)
        int cut = 0;            ///< tile detections dropped as cut by a tile edge
        float cost = 0.f;       ///< network area used, as a share of one full-frame pass
    };

    explicit TiledDetector(DetectorPtr inner);
    TiledDetector(DetectorPtr inner, Options options);

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat format) const override { return inner_->supports(format); }
    [[nodiscard]] std::string name() const override;

    [[nodiscard]] IDetector& inner() { return *inner_; }
    [[nodiscard]] const Options& options() const { return opts_; }
    /// Change the options; call between frames (not while detect() runs).
    void setOptions(const Options& options) { opts_ = options; }
    /// Safe to call from another thread while detect() runs.
    [[nodiscard]] Stats lastStats() const;

    /// Start positions of tiles of side @p tile along a side of length @p length: evenly
    /// spread from 0 to length - tile, as few as give each neighbour pair at least @p overlap
    /// pixels in common. One tile at 0 when it covers the side. Exposed for tests.
    [[nodiscard]] static std::vector<int> tileStarts(int length, int tile, int overlap);

    /// The tiles (frame pixels) covering @p area. Exposed for tests.
    [[nodiscard]] static std::vector<cv::Rect> tiles(const cv::Rect& area, int tile, int overlap);

    /// Whether @p box (frame pixels) touches an edge of @p tile that is not on the frame's
    /// border, within @p margin. Exposed for tests.
    [[nodiscard]] static bool cutByTile(const cv::Rect2f& box, const cv::Rect& tile, cv::Size frame,
                                        float margin);

private:
    [[nodiscard]] IDetector& innerFor(PixelFormat format);

    DetectorPtr inner_;
    Options opts_;
    mutable std::mutex stats_mutex_;
    Stats last_;
};

}  // namespace fruitfinder
