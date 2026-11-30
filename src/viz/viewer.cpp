#include "fruitfinder/viz/viewer.hpp"

#include <algorithm>

#include <opencv2/highgui.hpp>

#ifdef __APPLE__
#include "macos_window.hpp"
#endif

namespace fruitfinder {

const char* viewerHelpText() {
    return "Keys:\n"
           "  q / Esc   quit\n"
           "  space     pause / resume\n"
           "  .  ,      step forward / back one frame (file sources)\n"
           "  ]  [      seek forward / back one second (file sources)\n"
           "  f         toggle real-time / as-fast-as-possible playback\n"
           "  r         start / stop recording\n"
           "  s         save snapshot PNG\n"
           "  v         switch view: minimal (fruit only) / full (all tracks, details)\n"
           "  c         next fruit to track: all, banana, apple, ... (or the Fruit slider)\n"
           "  m         toggle mono: track on 8-bit grayscale, like an OptiTrack camera\n"
           "  o         toggle info overlay (status line / panel)\n"
           "  g         toggle ground truth (synthetic sources)\n"
           "  z         toggle the zoom panel: the primary (most confident) fruit, enlarged\n"
           "  h         print this help\n";
}

Viewer::Viewer(std::string title) : title_(std::move(title)) {
    cv::namedWindow(title_, cv::WINDOW_AUTOSIZE);
#ifdef __APPLE__
    detail::enableCloseButton(title_);
#endif
}

Viewer::~Viewer() {
    try {
        cv::destroyWindow(title_);
    } catch (const cv::Exception&) {
        // Window already gone; nothing to do.
    }
}

void Viewer::show(const cv::Mat& image) { cv::imshow(title_, image); }

ViewerCommand Viewer::poll(int wait_ms) {
    const int key = cv::waitKey(wait_ms);
    if (key < 0) {
        return ViewerCommand::None;
    }
    switch (key & 0xFF) {
        case 'q':
        case 27:
            return ViewerCommand::Quit;
        case ' ':
            return ViewerCommand::TogglePause;
        case '.':
            return ViewerCommand::StepForward;
        case ',':
            return ViewerCommand::StepBack;
        case ']':
            return ViewerCommand::SeekForward;
        case '[':
            return ViewerCommand::SeekBack;
        case 'o':
            return ViewerCommand::ToggleOverlay;
        case 'v':
            return ViewerCommand::ToggleView;
        case 'c':
            return ViewerCommand::NextFruit;
        case 'm':
            return ViewerCommand::ToggleMono;
        case 'g':
            return ViewerCommand::ToggleGroundTruth;
        case 'z':
            return ViewerCommand::ToggleRoi;
        case 's':
            return ViewerCommand::Snapshot;
        case 'r':
            return ViewerCommand::ToggleRecord;
        case 'f':
            return ViewerCommand::ToggleFast;
        case 'h':
            return ViewerCommand::Help;
        default:
            return ViewerCommand::None;
    }
}

void Viewer::addSlider(const std::string& name, int max, int initial) {
    cv::createTrackbar(name, title_, nullptr, max);
    cv::setTrackbarPos(name, title_, initial);
    sliders_.push_back(name);
}

int Viewer::slider(const std::string& name) const {
    if (std::find(sliders_.begin(), sliders_.end(), name) == sliders_.end()) {
        return -1;
    }
    try {
        return cv::getTrackbarPos(name, title_);
    } catch (const cv::Exception&) {
        return -1;  // window closed
    }
}

void Viewer::setSlider(const std::string& name, int value) {
    if (std::find(sliders_.begin(), sliders_.end(), name) != sliders_.end()) {
        cv::setTrackbarPos(name, title_, value);
    }
}

bool Viewer::isOpen() const {
    try {
        return cv::getWindowProperty(title_, cv::WND_PROP_VISIBLE) >= 1;
    } catch (const cv::Exception&) {
        return false;
    }
}

}  // namespace fruitfinder
