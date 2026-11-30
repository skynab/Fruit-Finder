#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace fruitfinder {

/// Keyboard commands understood by the viewer.
enum class ViewerCommand {
    None,
    Quit,              // q, Esc
    TogglePause,       // space
    StepForward,       // .
    StepBack,          // ,
    SeekForward,       // ]   (+1 s)
    SeekBack,          // [   (-1 s)
    ToggleOverlay,     // o
    ToggleView,        // v   (minimal <-> full)
    NextFruit,         // c   (cycle the fruit choice: all, banana, apple, ...)
    ToggleMono,        // m   (colour <-> simulated 8-bit grayscale camera)
    ToggleGroundTruth, // g
    ToggleRoi,         // z   (zoomed panel of the primary fruit beside the view)
    Snapshot,          // s
    ToggleRecord,      // r
    ToggleFast,        // f   (real time <-> as fast as possible)
    Help,              // h
};

/// Key reference text, one entry per line.
[[nodiscard]] const char* viewerHelpText();

/// Thin wrapper around an OpenCV HighGUI window.
class Viewer {
public:
    explicit Viewer(std::string title);
    ~Viewer();
    Viewer(const Viewer&) = delete;
    Viewer& operator=(const Viewer&) = delete;

    /// Show a Mono8 or BGR8 image.
    void show(const cv::Mat& image);

    /// Wait up to @p wait_ms for a key and translate it.
    [[nodiscard]] ViewerCommand poll(int wait_ms);

    /// False once the user closed the window.
    [[nodiscard]] bool isOpen() const;

    /// Adds a slider (0..@p max) above the image. OpenCV windows have no dropdowns or text
    /// boxes, so choices are sliders; the status line shows what each value means.
    void addSlider(const std::string& name, int max, int initial);
    /// Slider position, or -1 when there is no such slider (or the window is gone).
    [[nodiscard]] int slider(const std::string& name) const;
    void setSlider(const std::string& name, int value);

private:
    std::string title_;
    std::vector<std::string> sliders_;
};

}  // namespace fruitfinder
