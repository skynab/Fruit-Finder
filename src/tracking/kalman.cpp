#include "fruitfinder/tracking/kalman.hpp"

#include <algorithm>
#include <cmath>

namespace fruitfinder {

namespace {
using Mat46 = cv::Matx<double, 4, 6>;
using Mat64 = cv::Matx<double, 6, 4>;
using Mat44 = cv::Matx<double, 4, 4>;
using Vec4 = cv::Vec<double, 4>;

Mat46 measurementMatrix() {
    Mat46 h = Mat46::zeros();
    h(0, 0) = 1;  // cx
    h(1, 1) = 1;  // cy
    h(2, 4) = 1;  // w
    h(3, 5) = 1;  // h
    return h;
}
}  // namespace

void BoxKalman::init(const cv::Rect2f& box, const BoxKalmanParams& params) {
    p_ = params;
    x_ = Vec6(box.x + box.width / 2.0, box.y + box.height / 2.0, 0.0, 0.0, box.width,
              box.height);
    P_ = Mat6::zeros();
    const double pos = p_.meas_pos_noise * p_.meas_pos_noise;
    const double vel = p_.init_vel_std * p_.init_vel_std;
    const double size = p_.meas_size_noise * p_.meas_size_noise;
    P_(0, 0) = P_(1, 1) = pos;
    P_(2, 2) = P_(3, 3) = vel;
    P_(4, 4) = P_(5, 5) = size;
}

void BoxKalman::predict(double dt) {
    if (dt <= 0.0) {
        return;
    }
    Mat6 F = Mat6::eye();
    F(0, 2) = dt;
    F(1, 3) = dt;
    x_ = F * x_;

    // White-noise acceleration model per axis, random walk for the size.
    const double q = p_.accel_noise * p_.accel_noise;
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt3 * dt;
    Mat6 Q = Mat6::zeros();
    for (int a = 0; a < 2; ++a) {
        Q(a, a) = q * dt4 / 4.0;
        Q(a, a + 2) = Q(a + 2, a) = q * dt3 / 2.0;
        Q(a + 2, a + 2) = q * dt2;
    }
    Q(4, 4) = Q(5, 5) = p_.size_noise * p_.size_noise * dt;
    P_ = F * P_ * F.t() + Q;

    x_[4] = std::max(1.0, x_[4]);
    x_[5] = std::max(1.0, x_[5]);
}

void BoxKalman::update(const cv::Rect2f& box) {
    static const Mat46 H = measurementMatrix();
    const Vec4 z(box.x + box.width / 2.0, box.y + box.height / 2.0, box.width, box.height);
    Mat44 R = Mat44::zeros();
    R(0, 0) = R(1, 1) = p_.meas_pos_noise * p_.meas_pos_noise;
    R(2, 2) = R(3, 3) = p_.meas_size_noise * p_.meas_size_noise;

    const Vec4 y = z - H * x_;
    Mat44 S = H * P_ * H.t() + R;
    if (p_.maneuver_nis > 0.0) {
        // Normalised innovation squared of the position.
        const cv::Matx22d Sp(S(0, 0), S(0, 1), S(1, 0), S(1, 1));
        const cv::Vec2d yp(y[0], y[1]);
        const double nis = yp.dot(Sp.inv(cv::DECOMP_CHOLESKY) * yp);
        if (nis > p_.maneuver_nis) {
            // Scale the state uncertainty so this innovation becomes plausible.
            P_ *= nis / p_.maneuver_nis;
            S = H * P_ * H.t() + R;
        }
    }
    const Mat64 K = P_ * H.t() * S.inv(cv::DECOMP_CHOLESKY);
    x_ += K * y;
    // Joseph form keeps P symmetric and positive definite.
    const Mat6 I_KH = Mat6::eye() - K * H;
    P_ = I_KH * P_ * I_KH.t() + K * R * K.t();

    x_[4] = std::max(1.0, x_[4]);
    x_[5] = std::max(1.0, x_[5]);
}

void BoxKalman::reanchor(const cv::Rect2f& box, double pos_noise_px, double size_noise_px) {
    x_[0] = box.x + box.width / 2.0;
    x_[1] = box.y + box.height / 2.0;
    x_[4] = std::max(1.0, static_cast<double>(box.width));
    x_[5] = std::max(1.0, static_cast<double>(box.height));
    // Decouple the corrected components from the velocity and reset their uncertainty.
    for (int i : {0, 1, 4, 5}) {
        for (int j = 0; j < 6; ++j) {
            P_(i, j) = 0.0;
            P_(j, i) = 0.0;
        }
    }
    P_(0, 0) = P_(1, 1) = pos_noise_px * pos_noise_px;
    P_(4, 4) = P_(5, 5) = size_noise_px * size_noise_px;
}

void BoxKalman::setVelocity(const cv::Point2f& velocity, double std_px_s) {
    x_[2] = velocity.x;
    x_[3] = velocity.y;
    for (int i : {2, 3}) {
        for (int j = 0; j < 6; ++j) {
            P_(i, j) = 0.0;
            P_(j, i) = 0.0;
        }
    }
    P_(2, 2) = P_(3, 3) = std_px_s * std_px_s;
}

void BoxKalman::updateCenter(const cv::Point2f& center, double noise_px) {
    using Mat26 = cv::Matx<double, 2, 6>;
    using Mat62 = cv::Matx<double, 6, 2>;
    Mat26 H = Mat26::zeros();
    H(0, 0) = 1;
    H(1, 1) = 1;
    const cv::Matx22d R(noise_px * noise_px, 0, 0, noise_px * noise_px);
    const cv::Vec2d y(center.x - x_[0], center.y - x_[1]);
    cv::Matx22d S = H * P_ * H.t() + R;
    if (p_.maneuver_nis > 0.0) {
        const double nis = y.dot(S.inv(cv::DECOMP_CHOLESKY) * y);
        if (nis > p_.maneuver_nis) {
            P_ *= nis / p_.maneuver_nis;
            S = H * P_ * H.t() + R;
        }
    }
    const Mat62 K = P_ * H.t() * S.inv(cv::DECOMP_CHOLESKY);
    x_ += K * y;
    const Mat6 I_KH = Mat6::eye() - K * H;
    P_ = I_KH * P_ * I_KH.t() + K * R * K.t();
}

double BoxKalman::positionStd() const { return std::sqrt(std::max(P_(0, 0), P_(1, 1))); }

cv::Rect2f BoxKalman::box() const {
    const double w = x_[4];
    const double h = x_[5];
    return {static_cast<float>(x_[0] - w / 2.0), static_cast<float>(x_[1] - h / 2.0),
            static_cast<float>(w), static_cast<float>(h)};
}

double BoxKalman::mahalanobis2(const cv::Point2f& point) const {
    const double r = p_.meas_pos_noise * p_.meas_pos_noise;
    const cv::Matx22d S(P_(0, 0) + r, P_(0, 1), P_(1, 0), P_(1, 1) + r);
    const cv::Vec2d d(point.x - x_[0], point.y - x_[1]);
    const cv::Vec2d sd = S.inv(cv::DECOMP_CHOLESKY) * d;
    return d.dot(sd);
}

}  // namespace fruitfinder
