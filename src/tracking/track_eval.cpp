#include "fruitfinder/tracking/track_eval.hpp"

#include <algorithm>
#include <cmath>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/tracking/assignment.hpp"

namespace fruitfinder {

std::vector<TruthObject> trackingTruthFromSynthetic(const std::vector<GroundTruth>& gt,
                                                    cv::Size image, float min_visible) {
    std::vector<TruthObject> out;
    const std::vector<TruthBox> boxes = truthFromSynthetic(gt, image, min_visible);
    // truthFromSynthetic skips non-fruit labels; walk both lists in step.
    size_t k = 0;
    for (const auto& g : gt) {
        const auto cls = parseFruitClass(g.label);
        if (!cls || *cls == FruitClass::Unknown) {
            continue;
        }
        // Trackers are scored on the whole object (where it really is), not just the
        // visible part; fruit that is mostly hidden is ignored.
        const cv::Rect2f frame(0.f, 0.f, static_cast<float>(image.width),
                               static_cast<float>(image.height));
        out.push_back({g.object_id, g.box & frame, boxes[k].ignore, *cls});
        ++k;
    }
    return out;
}

namespace {
cv::Point2f centerOf(const cv::Rect2f& r) { return {r.x + r.width / 2.f, r.y + r.height / 2.f}; }
}  // namespace

void TrackingEvaluator::add(const std::vector<TruthObject>& truth,
                            const std::vector<TrackOutput>& tracks_in, cv::Size image) {
    // Truth boxes are clipped to the image, so clip the tracks too: a tracker may (rightly)
    // report the whole box of a fruit that is partly off-image.
    std::vector<TrackOutput> clipped;
    if (image.area() > 0) {
        const cv::Rect2f frame(0.f, 0.f, static_cast<float>(image.width),
                               static_cast<float>(image.height));
        clipped = tracks_in;
        for (auto& o : clipped) {
            o.box &= frame;
        }
    }
    const std::vector<TrackOutput>& tracks = image.area() > 0 ? clipped : tracks_in;
    ++s_.frames;
    std::vector<int> truth_match(truth.size(), -1);   // truth index -> track index
    std::vector<bool> track_used(tracks.size(), false);

    // 1. Keep last frame's pairings when they still overlap (CLEAR-MOT convention).
    for (size_t g = 0; g < truth.size(); ++g) {
        if (truth[g].ignore) {
            continue;
        }
        const auto it = last_match_.find(truth[g].id);
        if (it == last_match_.end()) {
            continue;
        }
        for (size_t h = 0; h < tracks.size(); ++h) {
            if (!track_used[h] && tracks[h].id == it->second &&
                iou(truth[g].box, tracks[h].box) >= thr_) {
                truth_match[g] = static_cast<int>(h);
                track_used[h] = true;
                break;
            }
        }
    }

    // 2. Hungarian on the rest.
    std::vector<size_t> rows, cols;
    for (size_t g = 0; g < truth.size(); ++g) {
        if (!truth[g].ignore && truth_match[g] < 0) {
            rows.push_back(g);
        }
    }
    for (size_t h = 0; h < tracks.size(); ++h) {
        if (!track_used[h]) {
            cols.push_back(h);
        }
    }
    if (!rows.empty() && !cols.empty()) {
        std::vector<std::vector<double>> cost(rows.size(), std::vector<double>(cols.size()));
        for (size_t r = 0; r < rows.size(); ++r) {
            for (size_t c = 0; c < cols.size(); ++c) {
                const float v = iou(truth[rows[r]].box, tracks[cols[c]].box);
                cost[r][c] = v >= thr_ ? 1.0 - v : kForbiddenCost;
            }
        }
        const auto a = solveAssignment(cost);
        for (size_t r = 0; r < a.size(); ++r) {
            if (a[r] >= 0) {
                truth_match[rows[r]] = static_cast<int>(cols[static_cast<size_t>(a[r])]);
                track_used[cols[static_cast<size_t>(a[r])]] = true;
            }
        }
    }

    // 3. Count.
    for (size_t g = 0; g < truth.size(); ++g) {
        const TruthObject& t = truth[g];
        if (t.ignore) {
            continue;
        }
        ++s_.truth;
        ++truth_frames_[t.id];
        const int h = truth_match[g];
        const bool tracked = h >= 0;
        if (!tracked) {
            ++s_.fn;
        } else {
            const TrackOutput& o = tracks[static_cast<size_t>(h)];
            ++s_.tp;
            ++matched_frames_[t.id];
            if (t.cls != FruitClass::Unknown) {
                if (o.cls == FruitClass::Unknown) {
                    ++s_.class_unknown;
                } else if (o.cls == t.cls) {
                    ++s_.class_right;
                } else {
                    ++s_.class_wrong;
                }
            }
            iou_sum_ += iou(t.box, o.box);
            const cv::Point2f d = centerOf(t.box) - centerOf(o.box);
            sq_err_sum_ += d.dot(d);
            const auto prev = last_match_.find(t.id);
            if (prev != last_match_.end() && prev->second != o.id) {
                ++s_.id_switches;
            }
            last_match_[t.id] = o.id;
        }
        const auto was = was_tracked_.find(t.id);
        if (tracked && was != was_tracked_.end() && !was->second && matched_frames_[t.id] > 1) {
            ++s_.fragmentations;
        }
        was_tracked_[t.id] = tracked;
    }
    for (size_t h = 0; h < tracks.size(); ++h) {
        if (track_used[h]) {
            ++track_frames_[tracks[h].id];
            continue;
        }
        bool on_ignored = false;
        for (const auto& t : truth) {
            on_ignored = on_ignored || (t.ignore && iou(t.box, tracks[h].box) >= thr_);
        }
        if (!on_ignored) {
            ++s_.fp;
            ++track_frames_[tracks[h].id];
        }
    }

    // 4. Identity co-occurrence for IDF1.
    for (const auto& t : truth) {
        if (t.ignore) {
            continue;
        }
        for (const auto& o : tracks) {
            if (iou(t.box, o.box) >= thr_) {
                ++cooccur_[{t.id, o.id}];
            }
        }
    }
}

TrackingSummary TrackingEvaluator::summary() const {
    TrackingSummary s = s_;
    s.mota = s.truth > 0 ? 1.0 - static_cast<double>(s.fn + s.fp + s.id_switches) / s.truth : 0.0;
    s.motp_iou = s.tp > 0 ? iou_sum_ / s.tp : 0.0;
    s.center_rmse_px = s.tp > 0 ? std::sqrt(sq_err_sum_ / s.tp) : 0.0;
    s.truth_ids = static_cast<int>(truth_frames_.size());
    s.track_ids = static_cast<int>(track_frames_.size());
    for (const auto& [id, frames] : truth_frames_) {
        const auto m = matched_frames_.find(id);
        const double ratio = m == matched_frames_.end() ? 0.0 : double(m->second) / frames;
        s.mostly_tracked += ratio >= 0.8 ? 1 : 0;
        s.mostly_lost += ratio <= 0.2 ? 1 : 0;
    }

    // IDF1: best one-to-one mapping between truth ids and track ids.
    std::vector<int> gids;
    std::vector<uint32_t> hids;
    for (const auto& [id, n] : truth_frames_) gids.push_back(id);
    for (const auto& [id, n] : track_frames_) hids.push_back(id);
    int idtp = 0;
    if (!gids.empty() && !hids.empty()) {
        int max_c = 0;
        for (const auto& [k, n] : cooccur_) max_c = std::max(max_c, n);
        std::vector<std::vector<double>> cost(gids.size(),
                                              std::vector<double>(hids.size(), kForbiddenCost));
        for (size_t r = 0; r < gids.size(); ++r) {
            for (size_t c = 0; c < hids.size(); ++c) {
                const auto it = cooccur_.find({gids[r], hids[c]});
                if (it != cooccur_.end()) {
                    cost[r][c] = static_cast<double>(max_c - it->second);
                }
            }
        }
        const auto a = solveAssignment(cost);
        for (size_t r = 0; r < a.size(); ++r) {
            if (a[r] >= 0) {
                idtp += cooccur_.at({gids[r], hids[static_cast<size_t>(a[r])]});
            }
        }
    }
    int total_tracks = 0;
    for (const auto& [id, n] : track_frames_) total_tracks += n;
    s.idp = total_tracks > 0 ? double(idtp) / total_tracks : 0.0;
    s.idr = s.truth > 0 ? double(idtp) / s.truth : 0.0;
    s.idf1 = (s.truth + total_tracks) > 0 ? 2.0 * idtp / (s.truth + total_tracks) : 0.0;
    return s;
}

std::string TrackingEvaluator::report() const {
    const TrackingSummary s = summary();
    std::string r = cv::format("Tracking evaluation over %d frames (IoU >= %.2f)\n", s.frames, thr_);
    r += cv::format("  MOTA %.3f   IDF1 %.3f (IDP %.3f, IDR %.3f)   MOTP(IoU) %.3f\n", s.mota,
                    s.idf1, s.idp, s.idr, s.motp_iou);
    r += cv::format("  TP %d  FP %d  FN %d  ID switches %d  fragmentations %d\n", s.tp, s.fp,
                    s.fn, s.id_switches, s.fragmentations);
    r += cv::format("  objects %d (mostly tracked %d, mostly lost %d), track ids %d\n",
                    s.truth_ids, s.mostly_tracked, s.mostly_lost, s.track_ids);
    r += cv::format("  centre RMSE %.2f px\n", s.center_rmse_px);
    const int checked = s.class_right + s.class_wrong + s.class_unknown;
    if (checked > 0) {
        r += cv::format("  class of matched tracks: right %.1f%%, wrong %.1f%%, unknown %.1f%%\n",
                        100.0 * s.class_right / checked, 100.0 * s.class_wrong / checked,
                        100.0 * s.class_unknown / checked);
    }
    return r;
}

}  // namespace fruitfinder
