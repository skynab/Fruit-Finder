#pragma once

#include <opencv2/core.hpp>

namespace fruitfinder {

/// Noise settings for BoxKalman. All in pixels and seconds, so the same values work at
/// 30 fps and 1000 fps.
struct BoxKalmanParams {
    double accel_noise = 8000.0;    ///< std of random acceleration, px/s² (high: thrown,
                                    ///< bouncing and caught fruit change velocity abruptly)
    double size_noise = 400.0;      ///< random-walk std of width/height, px/√s (high: spinning
                                    ///< elongated fruit change their box shape very fast)
    double meas_pos_noise = 2.0;    ///< std of a detection's centre, px
    double meas_size_noise = 4.0;   ///< std of a detection's width/height, px
    double init_vel_std = 400.0;    ///< initial velocity uncertainty, px/s
    /// Manoeuvre detection: when a measurement's normalised innovation (position, 2 dof)
    /// exceeds this, the covariance is inflated so the filter snaps to the new motion
    /// (bounces, catches). Matters most at high frame rates, where the filter is otherwise
    /// very smooth. 0 disables.
    double maneuver_nis = 9.0;
};

/// Constant-velocity Kalman filter for a bounding box.
/// State [cx, cy, vx, vy, w, h]; measurement [cx, cy, w, h]. Supports any time step.
class BoxKalman {
public:
    using Vec6 = cv::Vec<double, 6>;
    using Mat6 = cv::Matx<double, 6, 6>;

    BoxKalman() = default;
    BoxKalman(const cv::Rect2f& box, const BoxKalmanParams& params) { init(box, params); }

    void init(const cv::Rect2f& box, const BoxKalmanParams& params);

    /// Advance the state by @p dt seconds (no-op for dt <= 0).
    void predict(double dt);

    /// Correct the state with a measured box.
    void update(const cv::Rect2f& box);

    /// Move the box to @p box (centre and size) without touching the velocity, and set the
    /// position/size uncertainty to @p pos_noise_px / @p size_noise_px. Used to fold in late
    /// detections: they fix accumulated drift, while velocity comes from per-frame tracking.
    void reanchor(const cv::Rect2f& box, double pos_noise_px, double size_noise_px);

    /// Replace the velocity with @p velocity (px/s) and set its uncertainty to @p std_px_s,
    /// decoupled from the other components. Used when a late detection shows the fruit
    /// changed course and per-frame tracking missed it.
    void setVelocity(const cv::Point2f& velocity, double std_px_s);

    /// Correct only the centre (e.g. from template matching), with its own noise.
    void updateCenter(const cv::Point2f& center, double noise_px);

    /// Position standard deviation (largest axis), px.
    [[nodiscard]] double positionStd() const;

    [[nodiscard]] cv::Rect2f box() const;
    [[nodiscard]] cv::Point2f center() const {
        return {static_cast<float>(x_[0]), static_cast<float>(x_[1])};
    }
    [[nodiscard]] cv::Point2f velocity() const {
        return {static_cast<float>(x_[2]), static_cast<float>(x_[3])};
    }

    /// Squared Mahalanobis distance between @p point and the predicted centre, using the
    /// position part of the innovation covariance (2 degrees of freedom).
    [[nodiscard]] double mahalanobis2(const cv::Point2f& point) const;

    [[nodiscard]] const Vec6& state() const { return x_; }
    [[nodiscard]] const Mat6& covariance() const { return P_; }

private:
    Vec6 x_{};
    Mat6 P_ = Mat6::eye();
    BoxKalmanParams p_;
};

}  // namespace fruitfinder
