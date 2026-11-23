#include "fruitfinder/detection/classical_detector.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <opencv2/imgproc.hpp>

namespace fruitfinder {

ClassicalDetector::ClassicalDetector(FruitCatalog catalog)
    : ClassicalDetector(std::move(catalog), Options{}) {}

ClassicalDetector::ClassicalDetector(FruitCatalog catalog, Options options)
    : catalog_(std::move(catalog)), opts_(options) {}

cv::Mat ClassicalDetector::colorMask(const cv::Mat& hsv, const ClassicalRule& rule) {
    cv::Mat mask = cv::Mat::zeros(hsv.size(), CV_8UC1);
    cv::Mat part;
    const auto add = [&](int lo, int hi) {
        cv::inRange(hsv, cv::Scalar(lo, rule.s_min, rule.v_min),
                    cv::Scalar(hi, rule.s_max, rule.v_max), part);
        cv::bitwise_or(mask, part, mask);
    };
    for (const HueRange& h : rule.hue) {
        if (h.lo <= h.hi) {
            add(h.lo, h.hi);
        } else {  // wraps around red
            add(h.lo, 180);
            add(0, h.hi);
        }
    }
    return mask;
}

std::vector<Detection> ClassicalDetector::detect(const Frame& frame) {
    std::vector<Detection> out;
    if (frame.format != PixelFormat::BGR8 || frame.image.empty()) {
        return out;
    }

    const cv::Mat* src = &frame.image;
    if (opts_.blur_ksize > 1) {
        const int k = opts_.blur_ksize | 1;
        cv::GaussianBlur(frame.image, blurred_, {k, k}, 0);
        src = &blurred_;
    }
    cv::cvtColor(*src, hsv_, cv::COLOR_BGR2HSV);

    cv::Mat kernel;
    if (opts_.morph_ksize > 1) {
        kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                           {opts_.morph_ksize, opts_.morph_ksize});
    }

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Point> hull;
    for (const FruitInfo& fruit : catalog_.fruits) {
        const ClassicalRule& rule = fruit.classical;
        if (!rule.enabled || rule.hue.empty()) {
            continue;
        }
        mask_ = colorMask(hsv_, rule);
        if (!kernel.empty()) {
            cv::morphologyEx(mask_, mask_, cv::MORPH_OPEN, kernel);
            cv::morphologyEx(mask_, mask_, cv::MORPH_CLOSE, kernel);
        }
        contours.clear();
        cv::findContours(mask_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        const double min_area = std::max(opts_.min_area_px, rule.min_area_px);
        for (const auto& c : contours) {
            const double area = cv::contourArea(c);
            if (area < min_area) {
                continue;
            }
            const double perimeter = cv::arcLength(c, true);
            const double circularity =
                perimeter > 0 ? 4.0 * std::numbers::pi * area / (perimeter * perimeter) : 0.0;
            cv::convexHull(c, hull);
            const double hull_area = cv::contourArea(hull);
            const double solidity = hull_area > 0 ? area / hull_area : 0.0;
            const cv::RotatedRect rr = cv::minAreaRect(c);
            const double short_side = std::max(1.0f, std::min(rr.size.width, rr.size.height));
            const double aspect = std::max(rr.size.width, rr.size.height) / short_side;

            if (aspect < rule.aspect_min || aspect > rule.aspect_max ||
                circularity < rule.circularity_min || circularity > rule.circularity_max ||
                solidity < rule.solidity_min || solidity > rule.solidity_max) {
                continue;
            }

            Detection d;
            d.box = cv::Rect2f(cv::boundingRect(c));
            d.cls = fruit.cls;
            // Heuristic confidence: compact, convex blobs score higher. Only used to rank
            // overlapping candidates.
            d.score = static_cast<float>(
                std::clamp(0.5 * solidity + 0.5 * std::min(1.0, circularity), 0.0, 1.0));
            d.t_ns = frame.t_ns;
            d.camera = frame.camera;
            out.push_back(d);
        }
    }
    return nonMaxSuppression(std::move(out), opts_.nms_iou, /*class_agnostic=*/true);
}

}  // namespace fruitfinder
