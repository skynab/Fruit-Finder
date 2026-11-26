#include "fruitfinder/detection/background_detector.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace fruitfinder {

namespace {

/// Median of |difference| over a sparse grid, as a robust noise sigma (most pixels are
/// background, so the median is set by sensor noise, not by the fruit).
float noiseSigma(const cv::Mat& diff, std::vector<float>& scratch) {
    scratch.clear();
    constexpr int kStep = 4;
    for (int y = 0; y < diff.rows; y += kStep) {
        const float* row = diff.ptr<float>(y);
        for (int x = 0; x < diff.cols; x += kStep) {
            scratch.push_back(row[x]);
        }
    }
    if (scratch.empty()) {
        return 0.f;
    }
    auto mid = scratch.begin() + static_cast<std::ptrdiff_t>(scratch.size() / 2);
    std::nth_element(scratch.begin(), mid, scratch.end());
    return 1.4826f * *mid;  // median absolute deviation -> Gaussian sigma
}

bool matchesShape(const std::vector<cv::Point>& contour, double area, const ClassicalRule& r) {
    const cv::RotatedRect rr = cv::minAreaRect(contour);
    const float lo = std::min(rr.size.width, rr.size.height);
    const float hi = std::max(rr.size.width, rr.size.height);
    if (lo <= 0.f) {
        return false;
    }
    const float aspect = hi / lo;
    const double perim = cv::arcLength(contour, true);
    const float circularity =
        perim > 0.0 ? static_cast<float>(4.0 * CV_PI * area / (perim * perim)) : 0.f;
    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    const double hull_area = cv::contourArea(hull);
    const float solidity = hull_area > 0.0 ? static_cast<float>(area / hull_area) : 0.f;
    return aspect >= r.aspect_min && aspect <= r.aspect_max &&
           circularity >= r.circularity_min && circularity <= r.circularity_max &&
           solidity >= r.solidity_min && solidity <= r.solidity_max;
}

}  // namespace

BackgroundDetector::BackgroundDetector() : BackgroundDetector(Options{}) {}

BackgroundDetector::BackgroundDetector(Options options, const FruitCatalog& catalog)
    : opts_(options) {
    if (const FruitInfo* b = catalog.find(FruitClass::Banana); b && b->classical.enabled) {
        banana_ = b->classical;
    } else {
        opts_.guess_banana = false;
    }
    kernel_open_ = cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3});
    kernel_close_ = cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7});
}

void BackgroundDetector::reset() {
    ready_ = false;
    samples_.clear();
    background_.release();
}

void BackgroundDetector::startWarmup(const cv::Mat& smallf, int64_t t_ns) {
    reset();
    samples_.push_back(smallf.clone());
    warmup_start_ns_ = t_ns;
    medianOfSamples();  // provisional: the first frame
    if (opts_.warmup_samples <= 1 || opts_.warmup_s <= 0.0) {
        samples_.clear();
        ready_ = true;
    }
}

void BackgroundDetector::medianOfSamples() {
    const size_t n = samples_.size();
    background_.create(samples_[0].size(), samples_[0].type());
    std::vector<const float*> rows(n);
    std::vector<float> v(n);
    const int width = samples_[0].cols * samples_[0].channels();
    for (int y = 0; y < background_.rows; ++y) {
        for (size_t i = 0; i < n; ++i) {
            rows[i] = samples_[i].ptr<float>(y);
        }
        float* out = background_.ptr<float>(y);
        for (int x = 0; x < width; ++x) {
            for (size_t i = 0; i < n; ++i) {
                v[i] = rows[i][x];
            }
            auto mid = v.begin() + static_cast<std::ptrdiff_t>(n / 2);
            std::nth_element(v.begin(), mid, v.end());
            out[x] = *mid;
        }
    }
}

void BackgroundDetector::learn(const cv::Mat& smallf, double dt_s) {
    if (dt_s <= 0.0) {
        return;
    }
    // Keep a margin around foreground so fruit edges do not bleed into the background.
    cv::dilate(mask_, learn_mask_, kernel_close_);
    const double fg_rate = opts_.absorb_s > 0.0 ? 1.0 - std::exp(-dt_s / opts_.absorb_s) : 0.0;
    const double bg_rate = opts_.learn_s > 0.0 ? 1.0 - std::exp(-dt_s / opts_.learn_s) : 0.0;
    if (fg_rate > 0.0) {
        cv::accumulateWeighted(smallf, background_, fg_rate, learn_mask_);
    }
    if (bg_rate > 0.0) {
        cv::bitwise_not(learn_mask_, learn_mask_);
        cv::accumulateWeighted(smallf, background_, bg_rate, learn_mask_);
    }
}

std::vector<Detection> BackgroundDetector::detect(const Frame& frame) {
    std::vector<Detection> out;
    mask_valid_ = false;
    const cv::Mat& image = frame.image;
    if (image.empty() || image.depth() != CV_8U ||
        (image.channels() != 1 && image.channels() != 3)) {
        return out;
    }
    if (image.size() != full_size_ || image.type() != full_type_) {
        full_size_ = image.size();
        full_type_ = image.type();
        reset();  // new geometry or colour <-> mono switch: the old background does not apply
    }
    double dt_s = 0.0;
    if (have_last_ && frame.t_ns > last_t_ns_) {
        dt_s = std::min(1.0, static_cast<double>(frame.t_ns - last_t_ns_) * 1e-9);
    }
    last_t_ns_ = frame.t_ns;
    have_last_ = true;

    scale_ = (opts_.max_width > 0 && image.cols > opts_.max_width)
                 ? static_cast<double>(opts_.max_width) / image.cols
                 : 1.0;
    if (scale_ < 1.0) {
        cv::resize(image, small_, {}, scale_, scale_, cv::INTER_AREA);
    } else {
        small_ = image;
    }
    small_.convertTo(smallf_, CV_32F);

    // ---- start-up median. Detection runs from the second frame on, against the median of
    // the samples so far (odd counts only: an even-count median would keep half of each
    // fruit's old positions as ghosts), so short clips and fast cameras lose little.
    if (background_.empty() || (!ready_ && frame.t_ns < warmup_start_ns_)) {
        startWarmup(smallf_, frame.t_ns);
        return out;
    }
    if (!ready_) {
        const double spacing = opts_.warmup_s / std::max(1, opts_.warmup_samples - 1);
        const double since = static_cast<double>(frame.t_ns - warmup_start_ns_) * 1e-9;
        if (since >= spacing * static_cast<double>(samples_.size()) - 1e-9) {
            samples_.push_back(smallf_.clone());
            if (samples_.size() % 2 == 1) {
                medianOfSamples();
            }
        }
        if (static_cast<int>(samples_.size()) >= opts_.warmup_samples) {
            if (samples_.size() % 2 == 0) {
                medianOfSamples();
            }
            samples_.clear();
            ready_ = true;
        }
    }

    // ---- difference and threshold
    cv::absdiff(smallf_, background_, diff_);
    if (diff_.channels() == 3) {
        cv::Mat ch[3];
        cv::split(diff_, ch);
        cv::max(ch[0], ch[1], diff1_);
        cv::max(diff1_, ch[2], diff1_);
    } else {
        diff1_ = diff_;
    }
    threshold_ = std::max(opts_.min_diff, opts_.noise_k * noiseSigma(diff1_, noise_scratch_));
    cv::compare(diff1_, threshold_, mask_, cv::CMP_GT);

    const double frac = static_cast<double>(cv::countNonZero(mask_)) / static_cast<double>(mask_.total());
    if (frac > opts_.reset_frac) {
        startWarmup(smallf_, frame.t_ns);  // lights changed or camera moved
        return out;
    }
    cv::morphologyEx(mask_, mask_, cv::MORPH_OPEN, kernel_open_);
    cv::morphologyEx(mask_, mask_, cv::MORPH_CLOSE, kernel_close_);
    mask_valid_ = true;

    // ---- blobs
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double area_scale = 1.0 / (scale_ * scale_);
    const double max_area =
        static_cast<double>(opts_.max_area_frac) * full_size_.area();
    for (const auto& c : contours) {
        const double area = cv::contourArea(c);
        const double area_full = area * area_scale;
        if (area_full < opts_.min_area_px || area_full > max_area) {
            continue;
        }
        const cv::Rect r = cv::boundingRect(c);
        const double contrast = cv::mean(diff1_(r), mask_(r))[0];
        Detection d;
        d.box = cv::Rect2f(static_cast<float>(r.x / scale_), static_cast<float>(r.y / scale_),
                           static_cast<float>(r.width / scale_),
                           static_cast<float>(r.height / scale_));
        // Just over the threshold -> 0.5; twice -> 0.75; four times -> 0.875.
        d.score = contrast > 0.0 ? static_cast<float>(std::clamp(
                                       1.0 - 0.5 * threshold_ / contrast, 0.05, 0.99))
                                 : 0.05f;
        d.cls = (opts_.guess_banana && matchesShape(c, area, banana_)) ? FruitClass::Banana
                                                                       : FruitClass::Unknown;
        d.t_ns = frame.t_ns;
        d.camera = frame.camera;
        out.push_back(d);
    }

    if (ready_) {
        learn(smallf_, dt_s);  // during warm-up the samples are the model
    }
    return out;
}

}  // namespace fruitfinder
