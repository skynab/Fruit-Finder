#include "fruitfinder/tracking/tracker.hpp"

#include <algorithm>
#include <cmath>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/tracking/assignment.hpp"

namespace fruitfinder {

namespace {
constexpr int64_t kHistoryKeepNs = 3'000'000'000;  // 3 s of per-frame positions per track
constexpr size_t kHistoryMaxEntries = 8192;

cv::Point2f centerOf(const cv::Rect2f& r) { return {r.x + r.width / 2.f, r.y + r.height / 2.f}; }
}  // namespace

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
    history_.clear();
    next_id_ = 1;
    started_ = false;
    last_t_ns_ = 0;
    last_merge_t_ns_ = -1;
    det_period_s_ = 0.0;
    frame_dt_s_ = 0.0;
}

std::vector<const Track*> Tracker::activeTracks() const {
    std::vector<const Track*> out;
    for (const auto& t : tracks_) {
        if (t.state == TrackState::Confirmed) {
            out.push_back(&t);
        }
    }
    return out;
}

double Tracker::gatedCost(const Track& t, const Detection& d, const cv::Rect2f& ref,
                          bool use_mahalanobis, int64_t t_ns, const Signature* det_look) const {
    const bool class_mismatch =
        d.cls != t.cls && d.cls != FruitClass::Unknown && t.cls != FruitClass::Unknown;
    // Lost for a while: the Kalman uncertainty (tuned for abrupt bounces) has grown so much
    // that its gate would let the track match anything in the image, so re-identification
    // rules take over. Short gaps (missed detections, bounces) keep the normal gate.
    const double unseen_s = std::max(0.0, nsToSeconds(t_ns - t.last_seen_ns));
    const bool long_lost = t.state == TrackState::Lost && unseen_s > cfg_.reid_after_s;
    const float overlap = iou(ref, d.box);
    if (long_lost && class_mismatch && cfg_.reid_same_class && overlap < cfg_.min_iou) {
        // A fruit that reappears somewhere else is still the same kind of fruit; without
        // this, a lost track drifting on its prediction grabs whatever shows up near it.
        // (Where it overlaps, a different label is more likely detector class flicker.)
        return kForbiddenCost;
    }
    double cost = 1.0 - overlap;
    if (overlap < cfg_.min_iou) {
        // Small or fast objects may not overlap their reference box; accept them only if
        // the centre is close, and make such matches cost more.
        const cv::Point2f off = centerOf(d.box) - centerOf(ref);
        const double dist = std::hypot(off.x, off.y);
        const double size = std::max(ref.width, ref.height);
        const double size_gate = cfg_.min_gate_size_frac * size;
        double m2 = 0.0;
        if (long_lost) {
            // Re-identification gate around the coasted prediction: grows with the time
            // unseen, in units of the fruit's own size, plus a multiple of the distance it
            // was predicted to travel (it may have stopped or turned back meanwhile).
            const cv::Point2f v = t.kalman.velocity();
            const double radius = std::max(
                size_gate, size * (1.0 + cfg_.reid_drift_sizes_per_s * unseen_s) +
                               cfg_.reid_speed_factor * std::hypot(v.x, v.y) * unseen_s);
            if (dist > radius) {
                return kForbiddenCost;
            }
            cost += 0.5 * dist / std::max(1.0, radius);
        } else if (use_mahalanobis) {
            m2 = t.kalman.mahalanobis2(centerOf(d.box));
            if (m2 > cfg_.gate_mahalanobis2 && dist > size_gate) {
                return kForbiddenCost;
            }
            cost += 0.5 * std::min(1.0, m2 / cfg_.gate_mahalanobis2);
        } else {
            double d_eff = dist;
            if (dist > size_gate && t.last_fix_ns < t_ns) {
                // Coasting at the detection's time (no template match or detection since):
                // usually the template search lost a fruit that changed course (a quick
                // shake) and the prediction went on along the old one, so it can be far
                // off in the wrong direction. Then measure from where the fruit was last
                // really seen, within the distance it can have moved since, any way; with
                // the plain gate the next detection starts a second track, and the two
                // then take turns.
                const double since_fix_s = nsToSeconds(t_ns - t.last_fix_ns);
                const cv::Point2f v = t.kalman.velocity();
                const double reach =
                    size * (1.0 + cfg_.reid_drift_sizes_per_s * since_fix_s) +
                    cfg_.reid_speed_factor * std::hypot(v.x, v.y) * since_fix_s;
                const cv::Point2f off_fix = centerOf(d.box) - t.last_fix;
                d_eff = std::min(dist, static_cast<double>(std::hypot(off_fix.x, off_fix.y)));
                if (d_eff > reach) {
                    return kForbiddenCost;
                }
            } else if (dist > size_gate) {
                return kForbiddenCost;
            }
            // Distance is charged per fruit size: the wider reach only allows the match, it
            // must not make a far one as cheap as a near one (a coasting track would then
            // take the detection of another fruit crossing nearby).
            cost += 0.5 * d_eff / std::max(1.0, size_gate);
        }
    }
    if (class_mismatch) {
        if (cfg_.class_mismatch_cost < 0.f || classLocked(t)) {
            return kForbiddenCost;
        }
        cost += cfg_.class_mismatch_cost;
    }
    if (det_look != nullptr && cfg_.appearance.enabled) {
        const float a = signatureDistance(t.look, *det_look);  // < 0: not comparable
        if (a >= 0.f) {
            const bool settled = t.look_updates >= cfg_.appearance.settle_detections;
            if ((long_lost || settled) && a > cfg_.appearance.max_distance) {
                // Clearly another fruit, even of the same class: e.g. when two cross and
                // this one's own detection was missed, or a fruit reappears.
                return kForbiddenCost;
            }
            cost += cfg_.appearance.weight * a;
        }
    }
    return cost;
}

std::vector<Signature> Tracker::looksOf(const std::vector<Detection>& dets,
                                        const cv::Mat* image) const {
    std::vector<Signature> out;
    if (!cfg_.appearance.enabled || image == nullptr || image->empty()) {
        return out;
    }
    out.resize(dets.size());
    for (size_t i = 0; i < dets.size(); ++i) {
        // A box overlapping another detection mixes the colours of two fruit (the visible
        // part of a fruit behind another can be mostly the one in front): no signature,
        // so it is neither compared nor learned from.
        const cv::Rect2f& b = dets[i].box;
        bool mixed = false;
        for (size_t j = 0; j < dets.size() && !mixed; ++j) {
            mixed = j != i && (dets[j].box & b).area() > 0.1f * b.area();
        }
        if (!mixed) {
            out[i] = computeSignature(*image, b, cfg_.appearance);
        }
    }
    return out;
}

void Tracker::noteLook(Track& t, const Detection& d, const std::vector<Detection>& dets,
                       const std::vector<Signature>& looks, bool partly_hidden) const {
    if (looks.empty() || partly_hidden) {
        return;
    }
    const size_t i = static_cast<size_t>(&d - dets.data());
    if (i >= looks.size() || !looks[i].valid) {
        return;  // none, or mixed with another fruit (see looksOf)
    }
    blendSignature(t.look, looks[i], cfg_.appearance.update_rate);
    ++t.look_updates;
}

bool Tracker::classLocked(const Track& t) const {
    if (cfg_.class_lock_hits <= 0 || t.hits < cfg_.class_lock_hits ||
        t.cls == FruitClass::Unknown) {
        return false;
    }
    float total = 0.f;
    for (float v : t.class_votes) {
        total += v;
    }
    return total > 0.f &&
           t.class_votes[static_cast<size_t>(t.cls)] >= cfg_.class_lock_share * total;
}

cv::Rect2f Tracker::visibleToFull(const Detection& d, const cv::Rect2f& ref,
                                  const std::vector<Detection>& dets) const {
    const cv::Rect2f& det = d.box;
    if (!cfg_.complete_occluded) {
        return det;
    }
    // Per axis: if the detection is shorter than the track, one of its edges is
    // where the track predicted that edge, and the other one is well inside and lies on
    // another detected object (the one in front), the fruit is partly hidden. Symmetric
    // shrinking (spin, moving away) moves both edges and is left alone, and without a
    // detected occluder nothing is assumed.
    const auto occluderAt = [&](float edge, bool horizontal, bool hidden_after) {
        for (const Detection& o : dets) {
            if (&o == &d) {
                continue;
            }
            const cv::Rect2f& b = o.box;
            const float o0 = horizontal ? b.x : b.y;
            const float o1 = o0 + (horizontal ? b.width : b.height);
            const bool across = horizontal ? (b.y < det.y + det.height && b.y + b.height > det.y)
                                           : (b.x < det.x + det.width && b.x + b.width > det.x);
            const float m = 0.1f * (horizontal ? det.width : det.height) + 2.f;
            // The edge lies on the occluder, which extends over the hidden side.
            if (across && edge >= o0 - m && edge <= o1 + m && (hidden_after ? o1 > edge : o0 < edge)) {
                return true;
            }
        }
        return false;
    };
    const auto complete = [&](bool horizontal, float& o0, float& olen) {
        const float d0 = horizontal ? det.x : det.y;
        const float dlen = horizontal ? det.width : det.height;
        const float r0 = horizontal ? ref.x : ref.y;
        const float rlen = horizontal ? ref.width : ref.height;
        if (rlen <= 0.f || dlen > rlen - std::max(2.f, cfg_.occluded_shrink * rlen)) {
            return;
        }
        const float e0 = std::abs(d0 - r0);                    // near edge error
        const float e1 = std::abs((d0 + dlen) - (r0 + rlen));  // far edge error
        const float ok = 0.25f * rlen;
        if (e0 < ok && e0 < 0.5f * e1 && occluderAt(d0 + dlen, horizontal, true)) {
            o0 = d0;  // near edge visible, far side hidden
            olen = rlen;
        } else if (e1 < ok && e1 < 0.5f * e0 && occluderAt(d0, horizontal, false)) {
            o0 = d0 + dlen - rlen;  // far edge visible, near side hidden
            olen = rlen;
        }
    };
    cv::Rect2f out = det;
    complete(true, out.x, out.width);
    complete(false, out.y, out.height);
    return out;
}

void Tracker::noteDetection(Track& t, const Detection& d, int64_t det_t_ns, int confirm_needed) {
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
    t.last_detected_ns = std::max(t.last_detected_ns, det_t_ns);
    t.last_merged_ns = std::max({t.last_merged_ns, det_t_ns, last_t_ns_});
    if (t.state == TrackState::Lost ||
        (t.state == TrackState::Tentative && t.hits >= confirm_needed)) {
        t.state = TrackState::Confirmed;
    }
}

Track Tracker::makeTrack(const Detection& d, int64_t t_ns, int confirm_needed) {
    Track t;
    t.id = next_id_++;
    t.kalman.init(d.box, cfg_.kalman);
    t.first_seen_ns = t_ns;
    t.last_updated_ns = t_ns;
    t.last_seen_ns = t_ns;
    t.last_fix = centerOf(d.box);
    t.last_fix_ns = t_ns;
    t.box = d.box;
    t.cls = d.cls;
    noteDetection(t, d, t_ns, confirm_needed);
    if (confirm_needed <= 1) {
        t.state = TrackState::Confirmed;
    }
    return t;
}

void Tracker::associate(const std::vector<size_t>& track_idx, const std::vector<size_t>& det_idx,
                        const std::vector<Detection>& dets, std::vector<bool>& track_matched,
                        std::vector<bool>& det_used, const CostFn& cost, const ApplyFn& apply) {
    if (track_idx.empty() || det_idx.empty()) {
        return;
    }
    std::vector<std::vector<double>> c(track_idx.size(),
                                       std::vector<double>(det_idx.size(), kForbiddenCost));
    for (size_t r = 0; r < track_idx.size(); ++r) {
        for (size_t k = 0; k < det_idx.size(); ++k) {
            c[r][k] = cost(tracks_[track_idx[r]], dets[det_idx[k]]);
        }
    }
    const std::vector<int> assignment = solveAssignment(c);
    for (size_t r = 0; r < assignment.size(); ++r) {
        if (assignment[r] < 0) {
            continue;
        }
        const size_t ti = track_idx[r];
        const size_t di = det_idx[static_cast<size_t>(assignment[r])];
        apply(tracks_[ti], dets[di]);
        track_matched[ti] = true;
        det_used[di] = true;
    }
}

// ============================================================================ synchronous

const std::vector<Track>& Tracker::update(const std::vector<Detection>& dets, int64_t t_ns) {
    return updateImpl(dets, t_ns, nullptr);
}

const std::vector<Track>& Tracker::update(const std::vector<Detection>& dets, const Frame& frame) {
    return updateImpl(dets, frame.t_ns, &frame.image);
}

const std::vector<Track>& Tracker::updateImpl(const std::vector<Detection>& dets, int64_t t_ns,
                                              const cv::Mat* image) {
    const std::vector<Signature> looks = looksOf(dets, image);
    const auto lookOf = [&](const Detection& d) -> const Signature* {
        return looks.empty() ? nullptr : &looks[static_cast<size_t>(&d - dets.data())];
    };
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
    const auto tentative = [](const Track& t) { return t.state == TrackState::Tentative; };
    const CostFn cost = [&](const Track& t, const Detection& d) {
        return gatedCost(t, d, t.kalman.box(), /*use_mahalanobis=*/true, t_ns, lookOf(d));
    };
    const ApplyFn apply = [&](Track& t, const Detection& d) {
        const cv::Rect2f full = visibleToFull(d, t.kalman.box(), dets);
        noteLook(t, d, dets, looks, full != d.box);
        t.kalman.update(full);
        t.box = t.kalman.box();
        t.velocity = t.kalman.velocity();
        t.last_seen_ns = t_ns;
        t.last_fix = centerOf(full);
        t.last_fix_ns = t_ns;
        noteDetection(t, d, t_ns, cfg_.confirm_hits);
    };

    // 3a. Established tracks take the confident detections first.
    associate(pick(established), high, dets, matched, used, cost, apply);
    // 3b. Remaining established tracks may continue on weak detections (partly hidden fruit).
    associate(pick(established), low, dets, matched, used, cost, apply);
    // 3c. New (tentative) tracks get the confident detections that are left.
    associate(pick(tentative), unused(high), dets, matched, used, cost, apply);

    // 4. Lifecycle of unmatched tracks.
    for (size_t i = 0; i < tracks_.size(); ++i) {
        if (!matched[i] && tracks_[i].state == TrackState::Confirmed) {
            tracks_[i].state = TrackState::Lost;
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
        if (!used[i] && dets[i].score >= cfg_.new_track_score) {
            tracks_.push_back(makeTrack(dets[i], t_ns, cfg_.confirm_hits));
            noteLook(tracks_.back(), dets[i], dets, looks, false);
        }
    }
    return tracks_;
}

bool Tracker::refineOn(Track& t, const Frame& frame) {
    const RefineConfig& rc = cfg_.refine;
    const int64_t t_ns = frame.t_ns;
    t.kalman.predict(nsToSeconds(t_ns - t.last_updated_ns));
    t.last_updated_ns = t_ns;

    bool found = false;
    // Lost tracks only coast; a detection brings them back. Searching for them with the
    // ever wider window their growing uncertainty asks for finds other, similar-looking
    // fruit (e.g. the next one coming out from behind the same occluder).
    if (rc.enabled && t.appearance.valid() && t.state != TrackState::Lost) {
        ++refine_attempts_;
        const int radius =
            rc.min_radius_px + static_cast<int>(std::ceil(3.0 * t.kalman.positionStd()));
        TemplateMatch m = findTemplate(frame.image, t.appearance, t.kalman.center(), radius, rc);
        t.match_score = m.score;
        if (m.found && cfg_.appearance.check_template_matches && t.look.colour &&
            t.look_updates >= cfg_.appearance.settle_detections) {
            // The grayscale template can slide onto another fruit while two cross; a match
            // whose colours clearly differ from this fruit's is not it. (Colour frames only:
            // a brightness histogram changes too much with shading, spin and blur to veto
            // single frames.)
            const cv::Size2f sz = t.kalman.box().size();
            const Signature here = computeSignature(
                frame.image, {m.center.x - sz.width / 2.f, m.center.y - sz.height / 2.f, sz.width, sz.height},
                cfg_.appearance);
            if (signatureDistance(t.look, here) > cfg_.appearance.max_distance) {
                m.found = false;
            }
        }
        if (m.found) {
            found = true;
            cv::Point2f center = m.center;
            // Drift correction: the live template slowly slides as it is blended; re-align on
            // the anchor (from the last detection) while it still resembles the fruit.
            if (t.anchor.valid()) {
                const TemplateMatch a = findTemplate(frame.image, t.anchor, center, 0, rc);
                if (a.found && a.score >= rc.anchor_min_score) {
                    center = a.center;
                }
            }
            t.kalman.updateCenter(center, rc.meas_noise_px * t.appearance.scale);
            t.last_seen_ns = t_ns;
            t.last_fix = center;
            t.last_fix_ns = t_ns;
            if (m.score >= rc.blend_above) {
                blendTemplate(t.appearance, frame.image, center, rc.template_blend);
            }
        }
    }
    t.box = t.kalman.box();
    t.velocity = t.kalman.velocity();
    if (rc.enabled) {
        const double max_miss_s =
            std::max(rc.max_miss_s, rc.min_miss_frames * (frame_dt_s_ - 1e-4));
        if (!found && t.state == TrackState::Confirmed &&
            t_ns - t.last_seen_ns > secondsToNs(max_miss_s)) {
            // Short misses (spin, blur) coast on the prediction; longer ones are lost.
            t.state = TrackState::Lost;
        }
    }
    auto& hist = history_[t.id];
    hist.push_back({t_ns, t.box});
    while (!hist.empty() &&
           (hist.size() > kHistoryMaxEntries || t_ns - hist.front().t_ns > kHistoryKeepNs)) {
        hist.pop_front();
    }
    return found;
}

// ============================================================================ high-rate

const std::vector<Track>& Tracker::step(const Frame& frame) {
    const int64_t t_ns = frame.t_ns;
    if (started_ && t_ns < last_t_ns_) {
        reset();
    }
    if (started_ && t_ns > last_t_ns_) {
        const double dt = nsToSeconds(t_ns - last_t_ns_);
        frame_dt_s_ = frame_dt_s_ == 0.0 ? dt : 0.9 * frame_dt_s_ + 0.1 * dt;
    }
    started_ = true;
    last_t_ns_ = t_ns;
    refine_attempts_ = 0;
    refine_hits_ = 0;

    for (auto& t : tracks_) {
        if (refineOn(t, frame)) {
            ++refine_hits_;
        }
    }

    // Lifecycle. A confirmed track not re-detected in time is lost (no longer reported),
    // but kept for a while so a detection can give the fruit its old id back. Timeouts
    // stretch with the detector's actual rate, so a slow detector (e.g. 5 Hz) does not
    // lose tracks between its results.
    const double period = det_period_s_;
    const int64_t redetect_ns = secondsToNs(std::max(cfg_.redetect_timeout_s, 3.0 * period));
    const int64_t tentative_ns =
        secondsToNs(std::max(cfg_.tentative_timeout_s, 2.5 * period));
    const int64_t coast_ns = secondsToNs(cfg_.max_coast_s);
    const int64_t lost_ns = std::max(coast_ns, redetect_ns);
    for (auto& t : tracks_) {
        if (t.state == TrackState::Confirmed && t_ns - t.last_merged_ns > redetect_ns) {
            t.state = TrackState::Lost;
        }
    }
    std::erase_if(tracks_, [&](const Track& t) {
        const int64_t since_det = t_ns - t.last_merged_ns;
        const bool dead = (t.state == TrackState::Tentative && since_det > tentative_ns) ||
                          since_det > lost_ns || t_ns - t.last_seen_ns > coast_ns;
        if (dead) {
            history_.erase(t.id);
        }
        return dead;
    });

    // A tentative track sitting on top of a confirmed one is a duplicate (e.g. born from a
    // late detection that failed to associate).
    std::vector<uint32_t> duplicates;
    for (const auto& t : tracks_) {
        if (t.state != TrackState::Tentative) {
            continue;
        }
        for (const auto& o : tracks_) {
            if (o.state == TrackState::Confirmed && iou(o.box, t.box) > 0.6f) {
                duplicates.push_back(t.id);
                break;
            }
        }
    }
    for (uint32_t id : duplicates) {
        history_.erase(id);
        std::erase_if(tracks_, [id](const Track& t) { return t.id == id; });
    }
    return tracks_;
}

std::optional<cv::Rect2f> Tracker::boxAt(const Track& t, int64_t t_ns) const {
    const auto it = history_.find(t.id);
    if (it == history_.end() || it->second.empty()) {
        return std::nullopt;
    }
    const auto& h = it->second;
    // Nearest entry in time. Normally there is an exact one (every step() records one);
    // a track born from a late detection has a gap before its first refinement.
    auto pos = std::lower_bound(h.begin(), h.end(), t_ns,
                                [](const HistoryEntry& e, int64_t v) { return e.t_ns < v; });
    const HistoryEntry* best = nullptr;
    if (pos != h.end()) {
        best = &*pos;
    }
    if (pos != h.begin()) {
        const HistoryEntry* before = &*(pos - 1);
        if (!best || t_ns - before->t_ns <= best->t_ns - t_ns) {
            best = before;
        }
    }
    cv::Rect2f box = best->box;
    if (best->t_ns != t_ns) {
        // Extrapolate along the current velocity estimate.
        const double dt = nsToSeconds(t_ns - best->t_ns);
        box.x += static_cast<float>(t.velocity.x * dt);
        box.y += static_cast<float>(t.velocity.y * dt);
    }
    return box;
}

void Tracker::mergeDetections(const std::vector<Detection>& dets, const Frame& det_frame,
                              const std::vector<const Frame*>& newer_frames) {
    const int64_t t_k = det_frame.t_ns;
    const Frame& latest = newer_frames.empty() ? det_frame : *newer_frames.back();
    const std::vector<Signature> looks = looksOf(dets, &det_frame.image);
    const auto lookOf = [&](const Detection& d) -> const Signature* {
        return looks.empty() ? nullptr : &looks[static_cast<size_t>(&d - dets.data())];
    };
    if (last_merge_t_ns_ >= 0 && t_k > last_merge_t_ns_) {
        const double dt = nsToSeconds(t_k - last_merge_t_ns_);
        det_period_s_ = det_period_s_ == 0.0 ? dt : 0.8 * det_period_s_ + 0.2 * dt;
    }
    last_merge_t_ns_ = t_k;
    if (!started_) {
        started_ = true;
        last_t_ns_ = t_k;
    }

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

    // Where each track was at the detection frame's time.
    std::vector<std::optional<cv::Rect2f>> ref(tracks_.size());
    for (size_t i = 0; i < tracks_.size(); ++i) {
        ref[i] = boxAt(tracks_[i], t_k);
    }
    const auto pick = [&](auto pred) {
        std::vector<size_t> idx;
        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (!matched[i] && ref[i].has_value() && pred(tracks_[i])) {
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
    const auto indexOf = [&](const Track& t) { return static_cast<size_t>(&t - tracks_.data()); };
    const CostFn cost = [&](const Track& t, const Detection& d) {
        return gatedCost(t, d, *ref[indexOf(t)], /*use_mahalanobis=*/false, t_k, lookOf(d));
    };
    const ApplyFn apply = [&](Track& t, const Detection& d) {
        const cv::Rect2f& ref_box = *ref[indexOf(t)];
        const cv::Rect2f det_box = visibleToFull(d, ref_box, dets);
        const bool partly_hidden = det_box != d.box;
        // The track was off by `drift` at t_k.
        const cv::Point2f drift = centerOf(det_box) - centerOf(ref_box);
        if (t_k >= t.last_fix_ns) {
            t.last_fix = centerOf(det_box);
            t.last_fix_ns = t_k;
        }

        // Far off: the fruit changed course (a quick shake, a bounce) and the per-frame
        // template search, centred on the old course, lost it (often the track is Lost by
        // now, coasting the old way). Its velocity is then wrong, so carrying the detection
        // forward by the track's own motion (below) would put it on the wrong side, and the
        // small search window after that keeps it there. Instead take the velocity error
        // from the miss (it built up since the previous detection: the result is the mean
        // velocity over the gap), restart at the detection and replay the frames since, as
        // for a new track.
        const double gap_s = nsToSeconds(t_k - t.last_detected_ns);
        const bool turned =
            cfg_.turn_drift_frac > 0.f && !partly_hidden && t.hits > 0 && gap_s > 0.0 &&
            std::hypot(drift.x, drift.y) >
                cfg_.turn_drift_frac * std::min(ref_box.width, ref_box.height);
        if (turned) {
            const cv::Point2f v_err(static_cast<float>(drift.x / gap_s),
                                    static_cast<float>(drift.y / gap_s));
            t.kalman.reanchor(det_box, cfg_.kalman.meas_pos_noise, cfg_.kalman.meas_size_noise);
            t.kalman.setVelocity(t.kalman.velocity() + v_err,
                                 std::max(cfg_.kalman.init_vel_std,
                                          0.3 * std::hypot(v_err.x, v_err.y)));
            t.last_updated_ns = t_k;
            Template fresh = makeTemplate(det_frame.image, d.box, cfg_.refine);
            if (fresh.valid()) {
                t.anchor = fresh;
                t.appearance = std::move(fresh);
                t.appearance.patch = t.appearance.patch.clone();
                t.appearance.patch8 = t.appearance.patch8.clone();
            }
            auto& hist = history_[t.id];
            std::erase_if(hist, [t_k](const HistoryEntry& e) { return e.t_ns >= t_k; });
            hist.push_back({t_k, det_box});
            t.last_seen_ns = std::max(t.last_seen_ns, last_t_ns_);
            noteLook(t, d, dets, looks, false);
            noteDetection(t, d, t_k, cfg_.confirm_detections);  // a lost track searches again
            const bool found_now = catchUp(t, t_k, newer_frames);
            t.box = t.kalman.box();
            t.velocity = t.kalman.velocity();
            if (found_now && latest.t_ns == last_t_ns_) {
                Template current = makeTemplate(latest.image, t.box, cfg_.refine);
                if (current.valid()) {
                    t.anchor = current;
                    t.appearance = std::move(current);
                    t.appearance.patch = t.appearance.patch.clone();
                    t.appearance.patch8 = t.appearance.patch8.clone();
                }
            }
            return;
        }

        // Carry the detection forward by how far the track has moved since t_k.
        const cv::Point2f moved = t.kalman.center() - centerOf(ref_box);
        cv::Rect2f now = det_box;
        now.x += moved.x;
        now.y += moved.y;
        // Assuming the error persisted since t_k, fix the recorded history from t_k on as
        // well, so a later detection whose window overlaps this one does not apply the same
        // correction twice.
        if (auto h = history_.find(t.id); h != history_.end()) {
            for (auto& e : h->second) {
                if (e.t_ns >= t_k) {
                    e.box.x += drift.x;
                    e.box.y += drift.y;
                }
            }
        }
        // A late detection corrects position/size drift; velocity stays with the per-frame
        // tracking (a full Kalman update with a stale measurement destabilises it).
        t.kalman.reanchor(now, cfg_.kalman.meas_pos_noise, cfg_.kalman.meas_size_noise);
        t.box = t.kalman.box();
        t.velocity = t.kalman.velocity();
        t.last_seen_ns = std::max(t.last_seen_ns, last_t_ns_);
        // Re-anchor the appearance. The detection frame is old (detector latency), so for
        // spinning fruit its appearance is stale; the newest frame at the corrected position
        // gives a current, drift-free template. A partly hidden fruit keeps its old
        // templates: a new one would include whatever is in front of it.
        Template fresh;
        if (partly_hidden) {
            // keep the current templates
        } else if (latest.t_ns == last_t_ns_) {
            // The detector's box, carried forward to the newest frame: precise geometry,
            // current appearance.
            fresh = makeTemplate(latest.image, now, cfg_.refine);
        }
        if (!fresh.valid() && !partly_hidden) {
            fresh = makeTemplate(det_frame.image, d.box, cfg_.refine);
        }
        if (fresh.valid()) {
            t.anchor = fresh;
            t.appearance = std::move(fresh);
            t.appearance.patch = t.appearance.patch.clone();  // live copy diverges from anchor
            t.appearance.patch8 = t.appearance.patch8.clone();
        }
        noteLook(t, d, dets, looks, partly_hidden);
        noteDetection(t, d, t_k, cfg_.confirm_detections);
    };
    const auto established = [](const Track& t) { return t.state != TrackState::Tentative; };
    const auto tentative = [](const Track& t) { return t.state == TrackState::Tentative; };

    associate(pick(established), high, dets, matched, used, cost, apply);
    associate(pick(established), low, dets, matched, used, cost, apply);
    associate(pick(tentative), unused(high), dets, matched, used, cost, apply);

    // A confirmed track that got no detection while one of another class, or one that
    // clearly looks different, sits right on it has been following the wrong fruit (its
    // template slid over while two fruit crossed): stop reporting it, and let a detection
    // of its own fruit bring it back.
    for (size_t i = 0; i < matched.size(); ++i) {
        Track& t = tracks_[i];
        if (matched[i] || t.state != TrackState::Confirmed || !ref[i]) {
            continue;
        }
        const bool locked = classLocked(t);
        const bool look_settled = t.look_updates >= cfg_.appearance.settle_detections;
        for (const Detection& d : dets) {
            if (iou(*ref[i], d.box) < 0.5f) {
                continue;
            }
            const bool other_class = locked && d.cls != t.cls && d.cls != FruitClass::Unknown;
            const Signature* dl = lookOf(d);
            const bool other_look = look_settled && dl != nullptr &&
                                    signatureDistance(t.look, *dl) > cfg_.appearance.max_distance;
            if (other_class || other_look) {
                t.state = TrackState::Lost;
                break;
            }
        }
    }

    // New tracks start at the detection's time and position; the next step() predicts
    // them forward and the template search (with a wide window, since the position is
    // uncertain) finds them in the current frame.
    // A slow detector (known from its period, or on its first results from their delay)
    // confirms a confident new track at once rather than a whole period later.
    const bool slow_detector =
        cfg_.confirm_single_slow_s > 0.0 &&
        std::max(det_period_s_, nsToSeconds(latest.t_ns - t_k)) >= cfg_.confirm_single_slow_s;
    for (size_t i : high) {
        if (used[i] || dets[i].score < cfg_.new_track_score) {
            continue;
        }
        const int confirm_needed =
            slow_detector && dets[i].score >= cfg_.confirm_single_score ? 1 : cfg_.confirm_detections;
        Track t = makeTrack(dets[i], t_k, confirm_needed);
        noteLook(t, dets[i], dets, looks, false);
        t.appearance = makeTemplate(det_frame.image, dets[i].box, cfg_.refine);
        t.anchor = t.appearance;
        t.appearance.patch = t.appearance.patch.clone();
        t.appearance.patch8 = t.appearance.patch8.clone();
        history_[t.id].push_back({t_k, t.box});
        // Catch up through the frames since the detection, so the track starts where the
        // fruit is now and with a measured velocity.
        catchUp(t, t_k, newer_frames);
        tracks_.push_back(std::move(t));
    }
}

bool Tracker::catchUp(Track& t, int64_t t_k, const std::vector<const Frame*>& newer_frames) {
    std::vector<const Frame*> steps;
    for (const Frame* f : newer_frames) {
        if (f->t_ns > t_k) {
            steps.push_back(f);
        }
    }
    const size_t n = steps.size();
    const size_t max_steps = static_cast<size_t>(std::max(1, cfg_.max_catchup_steps));
    const size_t stride = n > max_steps ? (n + max_steps - 1) / max_steps : 1;
    bool found = false;
    for (size_t k = 0; k < n; ++k) {
        // Evenly spaced, always ending on the newest frame.
        if ((n - 1 - k) % stride == 0) {
            found = refineOn(t, *steps[k]);
        }
    }
    return found;
}

}  // namespace fruitfinder
