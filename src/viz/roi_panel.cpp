#include "fruitfinder/viz/roi_panel.hpp"

#include <algorithm>
#include <string>

#include <opencv2/imgproc.hpp>

namespace fruitfinder {

namespace {

constexpr float kMargin = 0.3f;        // context on each side, as a share of the box's longer side
constexpr float kCentreSmooth = 0.5f;  // share of the new window centre taken each frame
constexpr float kSizeSmooth = 0.25f;   // size changes more slowly (box size jitters most)
const cv::Scalar kBackground(40, 40, 40);

void drawCentredText(cv::Mat& bgr, const std::string& text) {
    constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double kScale = 0.6;
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(text, kFont, kScale, 1, &baseline);
    cv::putText(bgr, text, {(bgr.cols - ts.width) / 2, (bgr.rows + ts.height) / 2}, kFont, kScale,
                cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
}

/// @p image cropped to @p window (parts outside the image filled with kBackground), as BGR.
cv::Mat cropPadded(const cv::Mat& image, const cv::Rect& window) {
    cv::Mat crop(window.size(), CV_8UC3, kBackground);
    const cv::Rect inside = window & cv::Rect(0, 0, image.cols, image.rows);
    if (inside.area() > 0) {
        cv::Mat dst = crop(inside - window.tl());
        if (image.channels() == 1) {
            cv::cvtColor(image(inside), dst, cv::COLOR_GRAY2BGR);
        } else {
            image(inside).copyTo(dst);
        }
    }
    return crop;
}

}  // namespace

cv::Rect2f roiWindow(const cv::Rect2f& box, float min_side) {
    const float side = std::max(min_side, std::max(box.width, box.height) * (1.f + 2.f * kMargin));
    const float cx = box.x + box.width / 2.f;
    const float cy = box.y + box.height / 2.f;
    return {cx - side / 2.f, cy - side / 2.f, side, side};
}

const Track* RoiPanel::pickPrimary(const std::vector<Track>& tracks, const TrackFilter& filter) {
    const std::vector<const Track*> shown = shownTracks(tracks, filter);
    const auto same = std::find_if(shown.begin(), shown.end(),
                                   [this](const Track* t) { return t->id == id_; });
    const Track* primary = same != shown.end() ? *same : (shown.empty() ? nullptr : shown.front());
    if (!primary) {
        id_ = 0;
        window_ = {};
        return nullptr;
    }
    const cv::Rect2f target = roiWindow(primary->box);
    if (primary->id != id_ || window_.empty()) {
        window_ = target;  // a new fruit: jump straight to it
    } else {
        const cv::Point2f c_old(window_.x + window_.width / 2.f, window_.y + window_.height / 2.f);
        const cv::Point2f c_new(target.x + target.width / 2.f, target.y + target.height / 2.f);
        const cv::Point2f c = c_old + (c_new - c_old) * kCentreSmooth;
        const float side = window_.width + (target.width - window_.width) * kSizeSmooth;
        window_ = {c.x - side / 2.f, c.y - side / 2.f, side, side};
    }
    id_ = primary->id;
    return primary;
}

cv::Mat RoiPanel::compose(const cv::Mat& view, const cv::Mat& image,
                          const std::vector<Track>& tracks, const TrackFilter& filter) {
    const int side = view.rows;
    cv::Mat panel(side, side, CV_8UC3, kBackground);
    const Track* primary = pickPrimary(tracks, filter);
    if (primary && !image.empty()) {
        const cv::Rect window(cvRound(window_.x), cvRound(window_.y),
                              std::max(1, cvRound(window_.width)),
                              std::max(1, cvRound(window_.height)));
        const cv::Mat crop = cropPadded(image, window);
        const bool enlarge = side > window.width;
        cv::resize(crop, panel, panel.size(), 0, 0, enlarge ? cv::INTER_CUBIC : cv::INTER_AREA);
        const cv::Scalar c = idColor(static_cast<int>(primary->id));
        cv::rectangle(panel, cv::Rect(0, 0, side, side), c, 3);
        drawStatusBar(panel, cv::format("#%u %s %.0f%%   %.1fx", primary->id, toString(primary->cls),
                                        100.f * primary->confidence,
                                        static_cast<double>(side) / window.width));
    } else {
        drawCentredText(panel, "no fruit tracked");
    }
    cv::Mat out;
    cv::hconcat(view, panel, out);
    return out;
}

}  // namespace fruitfinder
