#include "fruitfinder/viz/viewer.hpp"

#include <opencv2/highgui.hpp>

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
           "  o         toggle info overlay (status line / panel)\n"
           "  g         toggle ground truth (synthetic sources)\n"
           "  h         print this help\n";
}

Viewer::Viewer(std::string title) : title_(std::move(title)) {
    cv::namedWindow(title_, cv::WINDOW_AUTOSIZE);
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
        case 'g':
            return ViewerCommand::ToggleGroundTruth;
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

bool Viewer::isOpen() const {
    try {
        return cv::getWindowProperty(title_, cv::WND_PROP_VISIBLE) >= 1;
    } catch (const cv::Exception&) {
        return false;
    }
}

}  // namespace fruitfinder
