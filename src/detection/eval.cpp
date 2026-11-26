#include "fruitfinder/detection/eval.hpp"

#include <algorithm>
#include <numeric>

namespace fruitfinder {

std::vector<TruthBox> truthFromSynthetic(const std::vector<GroundTruth>& gt, cv::Size image,
                                         float min_visible) {
    std::vector<TruthBox> out;
    const cv::Rect2f frame(0.f, 0.f, static_cast<float>(image.width),
                           static_cast<float>(image.height));
    for (const auto& g : gt) {
        const auto cls = parseFruitClass(g.label);
        if (!cls || *cls == FruitClass::Unknown) {
            continue;
        }
        TruthBox t;
        t.cls = *cls;
        // What a detector can see: the visible part (not behind other objects, on-image).
        // Without visibility information (empty visible_box), the whole box.
        const float full = g.box.area();
        const float on_image = full > 0.f ? (g.box & frame).area() / full : 0.f;
        t.box = (g.visible_box.area() > 0.f ? g.visible_box : g.box) & frame;
        t.ignore = full <= 0.f || std::min(g.visible, on_image) < min_visible ||
                   t.box.area() <= 0.f;
        out.push_back(t);
    }
    return out;
}

void DetectionEvaluator::add(const std::vector<Detection>& dets,
                             const std::vector<TruthBox>& truth) {
    ++frames_;
    std::vector<size_t> order(dets.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return dets[a].score > dets[b].score; });

    std::vector<bool> used(truth.size(), false);
    for (size_t i : order) {
        const Detection& d = dets[i];
        int best = -1;
        float best_iou = iou_threshold_;
        bool hits_ignored = false;
        // An Unknown detection ("some fruit here", e.g. from the background detector) may
        // match fruit of any class; it counts as a hit for that fruit's class.
        const bool any_class = d.cls == FruitClass::Unknown;
        for (size_t j = 0; j < truth.size(); ++j) {
            if (truth[j].cls != d.cls && !any_class) {
                continue;
            }
            const float v = iou(d.box, truth[j].box);
            if (truth[j].ignore) {
                hits_ignored = hits_ignored || v >= iou_threshold_;
                continue;
            }
            if (!used[j] && v >= best_iou) {
                best_iou = v;
                best = static_cast<int>(j);
            }
        }
        MatchCounts& c = per_class_[static_cast<size_t>(
            best >= 0 ? truth[static_cast<size_t>(best)].cls : d.cls)];
        if (best >= 0) {
            used[static_cast<size_t>(best)] = true;
            ++c.tp;
            unnamed_hits_ += any_class ? 1 : 0;
            iou_sum_ += best_iou;
            ++matched_;
        } else if (!hits_ignored) {
            ++c.fp;
        }
    }
    for (size_t j = 0; j < truth.size(); ++j) {
        if (!used[j] && !truth[j].ignore) {
            ++per_class_[static_cast<size_t>(truth[j].cls)].fn;
        }
    }
}

MatchCounts DetectionEvaluator::total() const {
    MatchCounts t;
    for (const auto& c : per_class_) {
        t.tp += c.tp;
        t.fp += c.fp;
        t.fn += c.fn;
    }
    return t;
}

std::string DetectionEvaluator::report() const {
    std::string s = cv::format("Detection evaluation over %d frames (IoU >= %.2f)\n", frames_,
                               iou_threshold_);
    s += cv::format("  %-12s %7s %7s %7s %10s %8s\n", "class", "TP", "FP", "FN", "precision",
                    "recall");
    for (int i = 0; i <= kFruitClassCount; ++i) {
        const MatchCounts& c = per_class_[static_cast<size_t>(i)];
        if (c.tp + c.fp + c.fn == 0) {
            continue;
        }
        s += cv::format("  %-12s %7d %7d %7d %10.3f %8.3f\n",
                        toString(static_cast<FruitClass>(i)), c.tp, c.fp, c.fn, c.precision(),
                        c.recall());
    }
    const MatchCounts t = total();
    s += cv::format("  %-12s %7d %7d %7d %10.3f %8.3f\n", "all", t.tp, t.fp, t.fn,
                    t.precision(), t.recall());
    s += cv::format("  mean IoU of matches: %.3f\n", meanMatchedIou());
    if (unnamed_hits_ > 0) {
        s += cv::format("  found but not named (class unknown): %d of %d TP\n", unnamed_hits_, t.tp);
    }
    return s;
}

}  // namespace fruitfinder
