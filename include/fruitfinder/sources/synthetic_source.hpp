#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/sources/frame_source.hpp"

namespace fruitfinder {

/// How a synthetic object is drawn.
enum class SynthShape {
    Ellipse,  ///< apple, orange, blueberry, watermelon, … (size = full width x height)
    Banana,   ///< curved thick arc (size = length x thickness)
    Cluster,  ///< bunch of small berries, e.g. grapes (size = extent of the bunch)
    Sprite,   ///< real fruit cut out of a photo (SynthObject::sprite, drawn at `size`)
};

/// Surface pattern for shaded rendering. Auto picks one from the label (watermelon ->
/// stripes, orange/lemon -> peel, strawberry -> seeds, pineapple -> diamond, else smooth).
enum class SynthTexture { Auto, Smooth, Peel, Stripes, Seeds, Diamond };

[[nodiscard]] SynthTexture textureForLabel(const std::string& label);

/// How a synthetic object moves. All motions are analytic functions of time, so the
/// ground truth at any time is exact and identical at every simulated frame rate.
enum class SynthMotion {
    Linear,     ///< constant velocity, bouncing off the image edges
    Circle,     ///< circular path around `position`
    Ballistic,  ///< thrown: gravity + elastic bounce on the image bottom, edges bounce
};

struct SynthObject {
    std::string label = "apple";            ///< fruit name, written to ground truth
    SynthShape shape = SynthShape::Ellipse;
    cv::Size2f size{60.f, 60.f};            ///< px, see SynthShape
    cv::Scalar color{40, 40, 200};          ///< BGR
    float angle_deg = 0.f;                  ///< initial rotation
    float spin_deg_s = 0.f;                 ///< rotation speed
    int cluster_count = 12;                 ///< berries per Cluster
    SynthTexture texture = SynthTexture::Auto;
    cv::Mat sprite;                         ///< Sprite: BGRA image, alpha = outline (see
                                            ///< cutouts.hpp); not in YAML

    SynthMotion motion = SynthMotion::Linear;
    cv::Point2f position{100.f, 100.f};     ///< start position (or circle centre), px
    cv::Point2f velocity{200.f, 0.f};       ///< px/s (Linear, Ballistic)
    float radius = 100.f;                   ///< px (Circle)
    float angular_speed = 1.f;              ///< rad/s (Circle)
    float phase = 0.f;                      ///< rad (Circle)
    float gravity = 980.f;                  ///< px/s², downward (Ballistic)
};

struct SynthScene {
    int width = 640;
    int height = 480;
    double fps = 30.0;
    int64_t frames = 0;                     ///< 0 = unlimited
    PixelFormat format = PixelFormat::BGR8;
    cv::Scalar background{60, 60, 60};      ///< BGR
    cv::Mat background_image;               ///< optional: used instead of `background`
                                            ///< (resized to width x height); not in YAML
    double background_texture = 0.0;        ///< 0..1: static blotches/grain on the background
    bool shaded = true;                     ///< 3-D shading + surface texture (false = flat)
    bool shadows = true;                    ///< soft drop shadows (shaded mode only)
    double noise_sigma = 0.0;               ///< Gaussian pixel noise (grey levels)
    double exposure_s = 0.0;                ///< > 0 enables motion blur over this exposure
    int blur_samples = 5;                   ///< sub-frames averaged for motion blur
    uint64_t seed = 1;
    std::vector<SynthObject> objects;
};

/// Exact position of one object in one frame.
struct GroundTruth {
    int object_id = 0;
    std::string label;
    cv::Point2f center;
    cv::Rect2f box;        ///< axis-aligned bounds of the drawn shape (may extend off-image)
    float angle_deg = 0.f;
    float visible = 1.f;   ///< fraction of the shape's pixels that can be seen: not behind
                           ///< objects drawn later (in front) and not off-image
    cv::Rect2f visible_box;///< bounds of the visible pixels (empty when fully hidden)
};

/// A small mixed scene (apple, orange, banana, grapes, blueberry, watermelon).
[[nodiscard]] SynthScene defaultScene();

/// Load a scene from YAML/JSON (cv::FileStorage format). Returns nullopt on error.
/// A top-level `cutouts: DIR` draws every fruit that has cutouts in DIR as a real photo
/// cutout (applyCutouts in cutouts.hpp); a missing DIR only warns.
[[nodiscard]] std::optional<SynthScene> loadScene(const std::filesystem::path& path);

/// Object centre at time @p t_s inside a frame of size @p frame.
[[nodiscard]] cv::Point2f objectPosition(const SynthObject& obj, double t_s, cv::Size frame);

/// Reflect @p p into [lo, hi] as if bouncing between two walls (triangle wave).
[[nodiscard]] double reflectInto(double p, double lo, double hi);

/// Renders a SynthScene frame by frame, with exact ground truth. Frame content depends
/// only on (scene, frame index), so seeking and replaying are fully deterministic.
class SyntheticSource final : public IFrameSource {
public:
    /// @param ground_truth_csv  If not empty, ground truth for every frame read is
    ///                          appended to this CSV file.
    explicit SyntheticSource(SynthScene scene, std::filesystem::path ground_truth_csv = {});

    bool open() override;
    bool read(Frame& out) override;
    void close() override;

    [[nodiscard]] double nominalFps() const override { return scene_.fps; }
    [[nodiscard]] cv::Size resolution() const override {
        return {scene_.width, scene_.height};
    }
    [[nodiscard]] PixelFormat format() const override { return scene_.format; }
    [[nodiscard]] bool isLive() const override { return false; }
    [[nodiscard]] std::string describe() const override;

    [[nodiscard]] int64_t frameCount() const override {
        return scene_.frames > 0 ? scene_.frames : -1;
    }
    [[nodiscard]] int64_t position() const override { return index_; }
    [[nodiscard]] bool seekable() const override { return true; }
    bool seek(int64_t index) override;

    /// Ground truth for the most recently read frame.
    [[nodiscard]] const std::vector<GroundTruth>& groundTruth() const { return last_gt_; }

    /// Ground truth at an arbitrary time (seconds from the first frame).
    [[nodiscard]] std::vector<GroundTruth> groundTruthAt(double t_s) const;

    [[nodiscard]] const SynthScene& scene() const { return scene_; }

    /// Render the scene at time @p t_s (no blur, no noise) into a BGR image.
    void renderAt(double t_s, cv::Mat& bgr) const;

private:
    struct SpriteCache {
        cv::Mat premul;                   // BGR8, multiplied by alpha, at the drawn size
        cv::Mat alpha;                    // 8-bit
        std::vector<cv::Point2f> hull;    // outline hull, relative to the centre, unrotated
    };

    struct Berry {
        cv::Point2f offset;  // relative to cluster centre, unrotated
        float radius;
        cv::Scalar color;
    };

    void drawObjectFlat(cv::Mat& img, size_t i, double t_s) const;
    void drawObjectShaded(cv::Mat& img, size_t i, double t_s) const;
    void drawShadow(cv::Mat& img, size_t i, double t_s) const;
    /// Blend sprite @p i into @p img centred at @p c (img coordinates).
    void drawSprite(cv::Mat& img, size_t i, cv::Point2f c, float angle_deg) const;
    /// Fill object @p i's shape with @p value into an 8-bit mask; @p c is its centre in mask
    /// coordinates.
    void drawObjectMask(cv::Mat& mask, size_t i, cv::Point2f c, float angle_deg,
                        uchar value) const;
    /// Fill in visible / visible_box of @p gt (all objects at one time, in drawing order).
    void computeVisibility(std::vector<GroundTruth>& gt) const;

    SynthScene scene_;
    cv::Mat background_;                        // precomputed, BGR
    std::filesystem::path gt_path_;
    std::ofstream gt_file_;
    std::vector<std::vector<Berry>> clusters_;  // per object (empty unless Cluster)
    std::vector<SpriteCache> sprites_;          // per object (empty unless Sprite)
    std::vector<GroundTruth> last_gt_;
    int64_t index_ = 0;
    cv::Mat render_, accum_;
};

}  // namespace fruitfinder
