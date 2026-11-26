#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/detection/fruit.hpp"

namespace fruitfinder {

/// Finds whatever differs from a learned picture of the empty scene: a fast, colour-free
/// detector for a fixed camera in front of a plain background (the OptiTrack set-up).
///
///   warm-up:  per-pixel median of a few frames spread over warmup_s (fruit moving through
///             the view at start-up do not end up in the background); detection already
///             runs meanwhile against the median of the frames so far
///   detect:   |frame - background| (largest channel difference on colour frames)
///             > max(min_diff, noise_k x noise sigma, measured every frame)
///             -> open/close -> external contours -> keep blobs of plausible size
///   learn:    background pixels follow the scene with time constant learn_s (lighting
///             drift); foreground pixels with the much slower absorb_s, so a fruit that
///             stays put fades into the background and a left-behind "ghost" clears
///   reset:    when most of the frame changes at once (lights switched, camera moved),
///             warm up again
///
/// It finds *where* things are, not what they are: blobs come out as FruitClass::Unknown,
/// except elongated, curved ones that match the catalog's banana shape rule. Anything that
/// moves is found (hands too), and shadows count as foreground. All times are in seconds
/// of frame time, so it behaves the same at 30 and 500 fps and in --async mode, where it
/// sees only some frames.
class BackgroundDetector final : public IDetector {
public:
    struct Options {
        int max_width = 640;          ///< work on frames shrunk to at most this width (0 = full)
        double warmup_s = 1.0;        ///< start-up learning time (detections are rougher meanwhile)
        int warmup_samples = 9;       ///< frames in the start-up median
        double learn_s = 2.0;         ///< background follows slow scene changes this fast
        double absorb_s = 10.0;       ///< a still object fades into the background this fast
        float min_diff = 12.f;        ///< smallest difference counted, in 8-bit levels
        float noise_k = 4.f;          ///< ...or this many noise sigmas, whichever is larger
        float min_area_px = 80.f;     ///< smallest blob, in full-resolution pixels
        float max_area_frac = 0.5f;   ///< largest blob, as a fraction of the frame
        float reset_frac = 0.5f;      ///< re-learn when this fraction of the frame changes
        bool guess_banana = false;    ///< label banana-shaped blobs as bananas
    };

    BackgroundDetector();
    explicit BackgroundDetector(Options options, const FruitCatalog& catalog = defaultFruitCatalog());

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat) const override { return true; }
    [[nodiscard]] std::string name() const override { return "background"; }

    /// Forget the background and warm up again from the next frame.
    void reset();

    /// True once the start-up median is complete (detections come out before that too).
    [[nodiscard]] bool ready() const { return ready_; }
    /// Foreground mask of the last frame (working resolution, 255 = foreground).
    [[nodiscard]] const cv::Mat& foreground() const { return mask_; }
    /// False when the last frame produced no mask (first frame, or a re-learn started).
    [[nodiscard]] bool foregroundValid() const { return mask_valid_; }
    /// Difference threshold used for the last frame (8-bit levels).
    [[nodiscard]] float threshold() const { return threshold_; }
    [[nodiscard]] const Options& options() const { return opts_; }

private:
    void startWarmup(const cv::Mat& small, int64_t t_ns);
    void medianOfSamples();
    void learn(const cv::Mat& smallf, double dt_s);

    Options opts_;
    ClassicalRule banana_;  // shape part only
    bool ready_ = false;
    bool mask_valid_ = false;
    std::vector<cv::Mat> samples_;  // warm-up frames (CV_32F, working resolution)
    int64_t warmup_start_ns_ = 0;
    int64_t last_t_ns_ = 0;
    bool have_last_ = false;
    double scale_ = 1.0;           // working / full resolution
    cv::Size full_size_;
    int full_type_ = -1;
    cv::Mat background_;           // CV_32FC1 or CV_32FC3
    cv::Mat small_, smallf_, diff_, diff1_, mask_, learn_mask_, kernel_open_, kernel_close_;
    std::vector<float> noise_scratch_;
    float threshold_ = 0.f;
};

}  // namespace fruitfinder
