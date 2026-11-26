#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/fruit.hpp"

namespace fruitfinder {

/// One ground-truth object in one frame.
struct TruthObject {
    int id = 0;
    cv::Rect2f box;
    bool ignore = false;  ///< mostly hidden or off-image: matches to it are neither hits
                          ///< nor errors
    FruitClass cls = FruitClass::Unknown;  ///< for the class check (Unknown: not checked)
};

/// One tracker output in one frame.
struct TrackOutput {
    uint32_t id = 0;
    cv::Rect2f box;
    FruitClass cls = FruitClass::Unknown;  ///< the track's (voted) class
};

struct GroundTruth;  // synthetic_source.hpp

/// Tracking truth from synthetic ground truth: fruit labels only, whole-object boxes
/// clipped to the image, objects with less than @p min_visible of their shape visible
/// (behind other objects or off-image) marked ignore.
[[nodiscard]] std::vector<TruthObject> trackingTruthFromSynthetic(
    const std::vector<GroundTruth>& gt, cv::Size image, float min_visible = 0.5f);

struct TrackingSummary {
    int frames = 0;
    int truth = 0;           ///< ground-truth objects summed over frames (excl. ignored)
    int tp = 0, fp = 0, fn = 0;
    int id_switches = 0;
    int fragmentations = 0;  ///< a tracked object becomes untracked, then tracked again
    double mota = 0.0;       ///< 1 - (FN + FP + IDSW) / truth
    double motp_iou = 0.0;   ///< mean IoU of matches
    double idf1 = 0.0, idp = 0.0, idr = 0.0;
    double center_rmse_px = 0.0;
    int truth_ids = 0, track_ids = 0;
    int mostly_tracked = 0;  ///< objects matched in >= 80% of their frames
    int mostly_lost = 0;     ///< objects matched in <= 20% of their frames
    /// Class of the matching track, over matches whose truth has a class.
    int class_right = 0, class_wrong = 0, class_unknown = 0;
};

/// CLEAR-MOT (MOTA, ID switches) and identity (IDF1) metrics, accumulated frame by frame.
class TrackingEvaluator {
public:
    explicit TrackingEvaluator(float iou_threshold = 0.5f) : thr_(iou_threshold) {}

    /// @param image  if given, track boxes are clipped to it (like the truth boxes).
    void add(const std::vector<TruthObject>& truth, const std::vector<TrackOutput>& tracks,
             cv::Size image = {});

    [[nodiscard]] TrackingSummary summary() const;
    [[nodiscard]] std::string report() const;

private:
    float thr_;
    TrackingSummary s_;
    double iou_sum_ = 0.0;
    double sq_err_sum_ = 0.0;
    std::map<int, uint32_t> last_match_;    // truth id -> track id of the latest match
    std::map<int, bool> was_tracked_;       // truth id -> matched in the previous frame it was visible
    std::map<int, int> truth_frames_;       // truth id -> visible frames
    std::map<int, int> matched_frames_;     // truth id -> matched frames
    std::map<uint32_t, int> track_frames_;  // track id -> counted frames
    std::map<std::pair<int, uint32_t>, int> cooccur_;  // (truth, track) -> frames with IoU >= thr
};

}  // namespace fruitfinder
