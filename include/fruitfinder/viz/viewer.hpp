#pragma once

#include <string>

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
    ToggleGroundTruth, // g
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

private:
    std::string title_;
};

}  // namespace fruitfinder
