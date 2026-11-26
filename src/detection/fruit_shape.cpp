#include "fruitfinder/detection/fruit_shape.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <opencv2/imgproc.hpp>

namespace fruitfinder {

namespace {

constexpr float kExpand = 0.15f;       // box enlarged by this fraction per side
constexpr double kMinFill = 0.10;      // hue mask must cover this share of the box
constexpr int kMinPixels = 30;
constexpr float kMinElongation = 1.5f; // sqrt(major / minor eigenvalue)
constexpr float kSliceHalf = 0.06f;    // slice half-width, fraction of tip-to-tip length

/// Share of the patch's outermost pixels (the margin added around the box, which is
/// background) that are set in @p mask.
double borderFill(const cv::Mat& mask) {
    const int w = mask.cols, h = mask.rows;
    double on = cv::countNonZero(mask.row(0)) + cv::countNonZero(mask.row(h - 1)) +
                cv::countNonZero(mask.col(0)) + cv::countNonZero(mask.col(w - 1));
    return on / (2.0 * (w + h));
}

/// Otsu threshold with the polarity that leaves the border (background) mostly empty. Not
/// "the box centre is fruit": a curved banana's box centre is in the hollow of the curve.
cv::Mat greyMask(const cv::Mat& gray) {
    cv::Mat blurred, mask;
    cv::GaussianBlur(gray, blurred, {3, 3}, 0);
    cv::threshold(blurred, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::Mat inverted;
    cv::bitwise_not(mask, inverted);
    return borderFill(inverted) < borderFill(mask) ? inverted : mask;
}

/// Pixels (image coordinates, patch offset @p tl) of the fruit's blob in @p mask: the
/// largest blob, discounting pixels on the patch border (a blob spread along the border is
/// background that passed the threshold; the fruit sits inside the added margin). Empty when
/// the best blob still covers much of the border, i.e. the mask did not separate the fruit.
std::vector<cv::Point2f> fruitBlob(cv::Mat mask, cv::Point tl) {
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3});
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::Mat labels;
    const int n = cv::connectedComponents(mask, labels, 8, CV_32S);
    if (n < 2) {
        return {};
    }
    std::vector<double> score(static_cast<size_t>(n), 0.0);
    std::vector<int> on_border(static_cast<size_t>(n), 0);
    for (int y = 0; y < labels.rows; ++y) {
        const int* row = labels.ptr<int>(y);
        const bool edge_row = y == 0 || y == labels.rows - 1;
        for (int x = 0; x < labels.cols; ++x) {
            const auto l = static_cast<size_t>(row[x]);
            if (edge_row || x == 0 || x == labels.cols - 1) {
                score[l] -= 20.0;
                ++on_border[l];
            } else {
                score[l] += 1.0;
            }
        }
    }
    score[0] = -1e18;
    const auto best = static_cast<size_t>(std::max_element(score.begin(), score.end()) - score.begin());
    const int border_len = 2 * (labels.cols + labels.rows);
    if (score[best] <= 0.0 || on_border[best] > border_len / 10) {
        return {};
    }
    std::vector<cv::Point2f> pts;
    for (int y = 0; y < labels.rows; ++y) {
        const int* row = labels.ptr<int>(y);
        for (int x = 0; x < labels.cols; ++x) {
            if (static_cast<size_t>(row[x]) == best) {
                pts.emplace_back(static_cast<float>(x + tl.x), static_cast<float>(y + tl.y));
            }
        }
    }
    return pts;
}

float dist(cv::Point2f a, cv::Point2f b) { return static_cast<float>(cv::norm(a - b)); }

}  // namespace

bool hasAxis(FruitClass cls) { return cls == FruitClass::Banana; }

std::optional<FruitAxis> estimateAxis(const cv::Mat& image, const cv::Rect2f& box, FruitClass cls,
                                      int num_points) {
    if (image.empty() || num_points < 2 || box.width < 4 || box.height < 4) {
        return std::nullopt;
    }
    const cv::Rect2f grown(box.x - kExpand * box.width, box.y - kExpand * box.height,
                           box.width * (1 + 2 * kExpand), box.height * (1 + 2 * kExpand));
    const cv::Rect roi = cv::Rect(grown) & cv::Rect(0, 0, image.cols, image.rows);
    if (roi.width < 4 || roi.height < 4) {
        return std::nullopt;
    }
    const cv::Mat patch = image(roi);

    // Fruit pixels: the colour mask first (banana in colour), the brightness mask otherwise
    // or when the colour mask does not give a clean blob.
    std::vector<cv::Point2f> pts;
    if (patch.channels() == 3 && cls == FruitClass::Banana) {
        cv::Mat hsv, mask;
        cv::cvtColor(patch, hsv, cv::COLOR_BGR2HSV);
        // Yellow to green, clearly saturated: greys and browns (wooden tables) have hues in
        // this band too, but low saturation.
        cv::inRange(hsv, cv::Scalar(15, 90, 40), cv::Scalar(50, 255, 255), mask);
        if (cv::countNonZero(mask) >= kMinFill * box.area()) {
            pts = fruitBlob(mask, roi.tl());
        }
    }
    if (pts.empty()) {
        cv::Mat gray;
        if (patch.channels() == 3) {
            cv::cvtColor(patch, gray, cv::COLOR_BGR2GRAY);
        } else {
            gray = patch;
        }
        pts = fruitBlob(greyMask(gray), roi.tl());
    }
    if (static_cast<int>(pts.size()) < kMinPixels) {
        return std::nullopt;
    }

    // Main axis.
    const cv::Mat data(static_cast<int>(pts.size()), 2, CV_32F, pts.data());
    const cv::PCA pca(data, cv::noArray(), cv::PCA::DATA_AS_ROW);
    const float l1 = pca.eigenvalues.at<float>(0);
    const float l2 = std::max(pca.eigenvalues.at<float>(1), 1e-3f);
    if (std::sqrt(l1 / l2) < kMinElongation) {
        return std::nullopt;
    }
    const cv::Point2f mean(pca.mean.at<float>(0), pca.mean.at<float>(1));
    const cv::Point2f u(pca.eigenvectors.at<float>(0, 0), pca.eigenvectors.at<float>(0, 1));

    // Tip-to-tip extent along the axis (robust to a few stray pixels).
    std::vector<float> t(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
        t[i] = (pts[i] - mean).dot(u);
    }
    std::vector<float> sorted = t;
    const auto at = [&](double q) {
        auto it = sorted.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(sorted.size() - 1));
        std::nth_element(sorted.begin(), it, sorted.end());
        return *it;
    };
    const float tmin = at(0.01);
    const float tmax = at(0.99);
    const float span = tmax - tmin;
    if (span < 4.f) {
        return std::nullopt;
    }

    FruitAxis axis;
    const float half = std::max(1.f, kSliceHalf * span);
    for (int k = 0; k < num_points; ++k) {
        const float c = tmin + span * static_cast<float>(k) / static_cast<float>(num_points - 1);
        const float lo = std::max(tmin, c - half);
        const float hi = std::min(tmax, c + half);
        cv::Point2f sum(0, 0);
        int count = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (t[i] >= lo && t[i] <= hi) {
                sum += pts[i];
                ++count;
            }
        }
        if (count == 0) {
            return std::nullopt;
        }
        cv::Point2f p = sum / static_cast<float>(count);
        if (k == 0 || k == num_points - 1) {
            p += u * (c - (p - mean).dot(u));  // slide the end slice's centroid out to the tip
        }
        axis.points.push_back(p);
    }
    // Fixed order: start at the tip with the smaller x (then smaller y).
    const cv::Point2f& a = axis.points.front();
    const cv::Point2f& b = axis.points.back();
    if (a.x > b.x || (a.x == b.x && a.y > b.y)) {
        std::reverse(axis.points.begin(), axis.points.end());
    }
    for (size_t i = 1; i < axis.points.size(); ++i) {
        axis.length += dist(axis.points[i - 1], axis.points[i]);
    }
    const cv::Point2f d = axis.points.back() - axis.points.front();
    axis.angle_deg = static_cast<float>(std::atan2(d.y, d.x) * 180.0 / std::numbers::pi);
    return axis;
}

void orientLike(FruitAxis& axis, const FruitAxis& previous) {
    if (axis.points.size() < 2 || previous.points.size() < 2) {
        return;
    }
    const cv::Point2f a = axis.points.front(), b = axis.points.back();
    const cv::Point2f pa = previous.points.front(), pb = previous.points.back();
    if (dist(a, pb) + dist(b, pa) < dist(a, pa) + dist(b, pb)) {
        std::reverse(axis.points.begin(), axis.points.end());
        axis.angle_deg = axis.angle_deg > 0.f ? axis.angle_deg - 180.f : axis.angle_deg + 180.f;
    }
}

}  // namespace fruitfinder
