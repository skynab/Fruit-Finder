#include "fruitfinder/tracking/tracker.hpp"

#include <algorithm>
#include <cmath>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/tracking/assignment.hpp"

namespace fruitfinder {

const char* toString(TrackState s) {
    switch (s) {
        case TrackState::Tentative:
            return "tentative";
        case TrackState::Confirmed:
            return "confirmed";
        case TrackState::Lost:
            return "lost";
    }
    return "?";
}

void Tracker::reset() {
    tracks_.clear();
    next_id_ = 1;
    started_ = false;
    last_t_ns_ = 0;
}

std::vector<const Track*> Tracker::activeTracks() const {
    std::vector<const Track*> out;
    for (const auto& t : tracks_) {
        if (t.state == TrackState::Confirmed && t.last_detected_ns == last_t_ns_) {
            out.push_back(&t);
        }
    }
    return out;
}

double Tracker::matchCost(const Track& t, const Detection& d) const {
    const cv::Rect2f predicted = t.kalman.box();
    const float overlap = iou(predicted, d.box);
    double cost = 1.0 - overlap;
    if (overlap < cfg_.min_iou) {
        // Small or fast objects may not overlap their prediction; accept them only if the
        // centre is statistically close, and make such matches cost more.
        const cv::Point2f c(d.box.x + d.box.width / 2.f, d.box.y + d.box.height / 2.f);
        const double m2 = t.kalman.mahalanobis2(c);
        const cv::Point2f off = c - t.kalman.center();
        const double dist = std::hypot(off.x, off.y);
        const double min_gate =
            cfg_.min_gate_size_frac * std::max(predicted.width, predicted.height);
        if (m2 > cfg_.gate_mahalanobis2 && dist > min_gate) {
            return kForbiddenCost;
        }
        cost += 0.5 * std::min(1.0, m2 / cfg_.gate_mahalanobis2);
    }
    if (d.cls != t.cls && d.cls != FruitClass::Unknown && t.cls != FruitClass::Unknown) {
        if (cfg_.class_mismatch_cost < 0.f) {
            return kForbiddenCost;
        }
        cost += cfg_.class_mismatch_cost;
    }
    return cost;
}

void Tracker::applyDetection(Track& t, const Detection& d, int64_t t_ns) {
    t.kalman.update(d.box);
    t.box = t.kalman.box();
    t.velocity = t.kalman.velocity();
    t.class_votes[static_cast<size_t>(d.cls)] += std::max(d.score, 0.01f);
    // Majority vote, preferring real classes over Unknown.
    size_t best = static_cast<size_t>(FruitClass::Unknown);
    float best_votes = 0.f;
    for (size_t c = 0; c < static_cast<size_t>(kFruitClassCount); ++c) {
        if (t.class_votes[c] > best_votes) {
            best_votes = t.class_votes[c];
            best = c;
        }
    }
    t.cls = static_cast<FruitClass>(best);
    t.confidence = t.hits == 0 ? d.score : 0.8f * t.confidence + 0.2f * d.score;
    ++t.hits;
    t.last_detected_ns = t_ns;
    if (t.state == TrackState::Lost ||
        (t.state == TrackState::Tentative && t.hits >= cfg_.confirm_hits)) {
        t.state = TrackState::Confirmed;
    }
}

void Tracker::associate(const std::vector<size_t>& track_idx, const std::vector<size_t>& det_idx,
                        const std::vector<Detection>& dets, std::vector<bool>& track_matched,
                        std::vector<bool>& det_used, int64_t t_ns) {
    if (track_idx.empty() || det_idx.empty()) {
        return;
    }
    std::vector<std::vector<double>> cost(track_idx.size(),
                                          std::vector<double>(det_idx.size(), kForbiddenCost));
    for (size_t r = 0; r < track_idx.size(); ++r) {
        for (size_t c = 0; c < det_idx.size(); ++c) {
            cost[r][c] = matchCost(tracks_[track_idx[r]], dets[det_idx[c]]);
        }
    }
    const std::vector<int> assignment = solveAssignment(cost);
    for (size_t r = 0; r < assignment.size(); ++r) {
        if (assignment[r] < 0) {
            continue;
        }
        const size_t ti = track_idx[r];
        const size_t di = det_idx[static_cast<size_t>(assignment[r])];
        applyDetection(tracks_[ti], dets[di], t_ns);
        track_matched[ti] = true;
        det_used[di] = true;
    }
}

const std::vector<Track>& Tracker::update(const std::vector<Detection>& dets, int64_t t_ns) {
    if (started_ && t_ns < last_t_ns_) {
        reset();
    }
    started_ = true;
    last_t_ns_ = t_ns;

    // 1. Predict every track to the current time.
    for (auto& t : tracks_) {
        t.kalman.predict(nsToSeconds(t_ns - t.last_updated_ns));
        t.last_updated_ns = t_ns;
        t.box = t.kalman.box();
    }

    // 2. Split detections by confidence.
    std::vector<size_t> high, low;
    for (size_t i = 0; i < dets.size(); ++i) {
        if (dets[i].score >= cfg_.high_score) {
            high.push_back(i);
        } else if (dets[i].score >= cfg_.low_score) {
            low.push_back(i);
        }
    }

    std::vector<bool> matched(tracks_.size(), false);
    std::vector<bool> used(dets.size(), false);
    const auto pick = [&](auto pred) {
        std::vector<size_t> idx;
        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (!matched[i] && pred(tracks_[i])) {
                idx.push_back(i);
            }
        }
        return idx;
    };
    const auto unused = [&](const std::vector<size_t>& from) {
        std::vector<size_t> idx;
        for (size_t i : from) {
            if (!used[i]) {
                idx.push_back(i);
            }
        }
        return idx;
    };
    const auto established = [](const Track& t) { return t.state != TrackState::Tentative; };

    // 3a. Established tracks take the confident detections first.
    associate(pick(established), high, dets, matched, used, t_ns);
    // 3b. Remaining established tracks may continue on weak detections (partly hidden fruit).
    associate(pick(established), low, dets, matched, used, t_ns);
    // 3c. New (tentative) tracks get the confident detections that are left.
    associate(pick([](const Track& t) { return t.state == TrackState::Tentative; }), unused(high),
              dets, matched, used, t_ns);

    // 4. Lifecycle of unmatched tracks.
    for (size_t i = 0; i < tracks_.size(); ++i) {
        if (matched[i]) {
            continue;
        }
        Track& t = tracks_[i];
        if (t.state == TrackState::Confirmed) {
            t.state = TrackState::Lost;
        }
    }
    const int64_t tentative_ns = secondsToNs(cfg_.tentative_timeout_s);
    const int64_t coast_ns = secondsToNs(cfg_.max_coast_s);
    std::erase_if(tracks_, [&](const Track& t) {
        const int64_t unseen = t_ns - t.last_detected_ns;
        return (t.state == TrackState::Tentative && unseen > tentative_ns) ||
               (t.state == TrackState::Lost && unseen > coast_ns);
    });

    // 5. Unclaimed confident detections start new tracks.
    for (size_t i : high) {
        if (used[i] || dets[i].score < cfg_.new_track_score) {
            continue;
        }
        Track t;
        t.id = next_id_++;
        t.kalman.init(dets[i].box, cfg_.kalman);
        t.first_seen_ns = t_ns;
        t.last_updated_ns = t_ns;
        t.box = dets[i].box;
        t.class_votes[static_cast<size_t>(dets[i].cls)] += std::max(dets[i].score, 0.01f);
        t.cls = dets[i].cls;
        t.confidence = dets[i].score;
        t.hits = 1;
        t.last_detected_ns = t_ns;
        t.state = cfg_.confirm_hits <= 1 ? TrackState::Confirmed : TrackState::Tentative;
        tracks_.push_back(t);
    }
    return tracks_;
}

}  // namespace fruitfinder
