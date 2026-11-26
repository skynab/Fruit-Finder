#include "fruitfinder/detection/motion_gated_detector.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "fruitfinder/detection/dnn_detector.hpp"
#include "fruitfinder/detection/mono_switch_detector.hpp"

namespace fruitfinder {

MotionGatedDetector::MotionGatedDetector(DetectorPtr inner, Options options)
    : inner_(std::move(inner)), opts_(options), bg_(opts_.background) {}

std::string MotionGatedDetector::name() const {
    return "motion + " + inner_->name();
}

MotionGatedDetector::Stats MotionGatedDetector::lastStats() const {
    std::lock_guard lock(stats_mutex_);
    return last_;
}

MotionGatedDetector::Totals MotionGatedDetector::totals() const {
    std::lock_guard lock(stats_mutex_);
    return totals_;
}

void MotionGatedDetector::record(const Stats& s) {
    std::lock_guard lock(stats_mutex_);
    last_ = s;
    ++totals_.frames;
    if (s.full_frame) {
        ++totals_.full;
    } else if (s.crops > 0) {
        ++totals_.cropped;
    } else {
        ++totals_.idle;
    }
    totals_.dropped += s.dropped;
    totals_.cost += s.cost;
}

std::vector<cv::Rect> MotionGatedDetector::cropWindows(const std::vector<cv::Rect2f>& blobs,
                                                       cv::Size frame, float crop_scale,
                                                       int min_crop_px) {
    std::vector<cv::Rect> out;
    const cv::Rect frame_rect({0, 0}, frame);
    for (const auto& b : blobs) {
        const float side_f =
            std::max(static_cast<float>(min_crop_px), crop_scale * std::max(b.width, b.height));
        const int side = static_cast<int>(std::lround(side_f));
        const auto place = [&](float centre, int extent) {
            if (side >= extent) {
                return std::pair{0, extent};
            }
            const int start = static_cast<int>(std::lround(centre - side_f / 2.f));
            return std::pair{std::clamp(start, 0, extent - side), side};
        };
        const auto [x, w] = place(b.x + b.width / 2.f, frame.width);
        const auto [y, h] = place(b.y + b.height / 2.f, frame.height);
        const cv::Rect r = cv::Rect(x, y, w, h) & frame_rect;
        if (r.area() > 0) {
            out.push_back(r);
        }
    }
    // Merge overlapping windows when one window covering both is no bigger than the two
    // apart (repeated: a union can reach a third). Windows that only clip each other stay
    // separate, so a chain of fruit does not grow into one frame-sized window; a fruit
    // seen in two windows is merged by the final non-maximum suppression.
    for (bool merged = true; merged;) {
        merged = false;
        for (size_t i = 0; i < out.size() && !merged; ++i) {
            for (size_t j = i + 1; j < out.size(); ++j) {
                if ((out[i] & out[j]).area() > 0 &&
                    (out[i] | out[j]).area() <= out[i].area() + out[j].area()) {
                    out[i] |= out[j];
                    out.erase(out.begin() + static_cast<std::ptrdiff_t>(j));
                    merged = true;
                    break;
                }
            }
        }
    }
    return out;
}

cv::Size MotionGatedDetector::netSize(cv::Size window, cv::Size frame, cv::Size model,
                                      int min_net_px) {
    const double full = std::min(static_cast<double>(model.width) / frame.width,
                                 static_cast<double>(model.height) / frame.height);
    const double longer = std::max(window.width, window.height);
    const double s = std::max(full, std::min(1.0, min_net_px / longer));
    const double need = longer * s;
    // A few fixed sizes: OpenCV re-plans a network whenever its input shape changes, which
    // costs more than a small inference (DnnDetector keeps one copy per size).
    for (int side : {128, 192, 256, 384}) {
        if (need <= side && side < model.width && side < model.height) {
            return {side, side};
        }
    }
    return model;
}

IDetector& MotionGatedDetector::innerFor(PixelFormat format) {
    if (auto* sw = dynamic_cast<MonoSwitchDetector*>(inner_.get())) {
        return sw->pick(format);
    }
    return *inner_;
}

std::vector<Detection> MotionGatedDetector::runInner(const Frame& frame, const cv::Rect& roi,
                                                     bool whole) {
    IDetector& det = innerFor(frame.format);
    if (whole) {
        return det.detect(frame);
    }
    Frame sub = frame;
    sub.image = frame.image(roi);  // a view: the DNN letterboxes it into its own buffer
    std::vector<Detection> dets;
    if (auto* dnn = dynamic_cast<DnnDetector*>(&det)) {
        dets = dnn->detect(sub, netSize(roi.size(), frame.image.size(), dnn->config().input_size,
                                        opts_.min_net_px));
    } else {
        dets = det.detect(sub);
    }
    const auto dx = static_cast<float>(roi.x);
    const auto dy = static_cast<float>(roi.y);
    for (auto& d : dets) {
        d.box.x += dx;
        d.box.y += dy;
    }
    return dets;
}

float MotionGatedDetector::motionFraction(const cv::Rect2f& box, cv::Size frame) const {
    const cv::Mat& mask = bg_.foreground();
    if (mask.empty() || frame.width <= 0 || frame.height <= 0) {
        return 0.f;
    }
    const float sx = static_cast<float>(mask.cols) / static_cast<float>(frame.width);
    const float sy = static_cast<float>(mask.rows) / static_cast<float>(frame.height);
    const cv::Rect r = cv::Rect(static_cast<int>(std::floor(box.x * sx)),
                                static_cast<int>(std::floor(box.y * sy)),
                                std::max(1, static_cast<int>(std::lround(box.width * sx))),
                                std::max(1, static_cast<int>(std::lround(box.height * sy)))) &
                       cv::Rect(0, 0, mask.cols, mask.rows);
    if (r.area() <= 0) {
        return 0.f;
    }
    return static_cast<float>(cv::countNonZero(mask(r))) / static_cast<float>(r.area());
}

std::vector<Detection> MotionGatedDetector::detect(const Frame& frame) {
    const std::vector<Detection> blobs = bg_.detect(frame);
    const cv::Rect whole_rect({0, 0}, frame.image.size());
    Stats st;
    st.blobs = static_cast<int>(blobs.size());

    if (!bg_.foregroundValid()) {  // no background yet: look at everything, keep everything
        st.full_frame = true;
        st.cost = 1.f;
        record(st);
        return runInner(frame, whole_rect, true);
    }
    if (blobs.empty()) {
        record(st);
        return {};
    }

    std::vector<cv::Rect2f> boxes;
    boxes.reserve(blobs.size());
    for (const auto& b : blobs) {
        boxes.push_back(b.box);
    }
    const std::vector<cv::Rect> windows =
        cropWindows(boxes, frame.image.size(), opts_.crop_scale, opts_.min_crop_px);

    // Cost of the windows relative to one full-frame pass (DNN: network pixels).
    double cost = 0.0;
    if (auto* dnn = dynamic_cast<DnnDetector*>(&innerFor(frame.format))) {
        const cv::Size model = dnn->config().input_size;
        for (const auto& w : windows) {
            cost += static_cast<double>(
                        netSize(w.size(), frame.image.size(), model, opts_.min_net_px).area()) /
                    model.area();
        }
    } else {
        for (const auto& w : windows) {
            cost += static_cast<double>(w.area()) / std::max(1, whole_rect.area());
        }
    }

    std::vector<Detection> raw;
    if (cost > opts_.max_crop_cost) {
        st.full_frame = true;
        st.cost = 1.f;
        raw = runInner(frame, whole_rect, true);
    } else {
        st.crops = static_cast<int>(windows.size());
        st.cost = static_cast<float>(cost);
        for (const auto& w : windows) {
            auto d = runInner(frame, w, false);
            raw.insert(raw.end(), d.begin(), d.end());
        }
    }

    std::vector<Detection> out;
    out.reserve(raw.size());
    for (auto& d : raw) {
        if (motionFraction(d.box, frame.image.size()) >= opts_.min_motion_frac) {
            out.push_back(d);
        } else {
            ++st.dropped;
        }
    }
    record(st);
    return nonMaxSuppression(std::move(out), 0.6f, /*class_agnostic=*/false);
}

}  // namespace fruitfinder
