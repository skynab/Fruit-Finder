// Fruit-Finder — Phase 0 webcam viewer.
//
// Opens a camera with OpenCV, shows the live image with a measured FPS overlay.
// Keys: q / Esc = quit, space = pause, s = save snapshot.

#include <cstdio>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/fps_counter.hpp"

namespace {

constexpr const char* kWindow = "Fruit-Finder";

constexpr const char* kKeys =
    "{help h usage ? |     | show this help}"
    "{camera c       | 0   | camera index}"
    "{backend b      | any | capture backend: any, msmf, dshow (Windows), v4l2 (Linux), avfoundation (macOS)}"
    "{width          | 0   | requested frame width (0 = camera default)}"
    "{height         | 0   | requested frame height (0 = camera default)}"
    "{frames n       | 0   | stop after this many frames (0 = run until quit)}"
    "{headless       |     | run without a window (prints FPS to the console)}";

bool parseBackend(const std::string& name, int& api) {
    if (name == "any") {
        api = cv::CAP_ANY;
    } else if (name == "msmf") {
        api = cv::CAP_MSMF;
    } else if (name == "dshow") {
        api = cv::CAP_DSHOW;
    } else if (name == "v4l2") {
        api = cv::CAP_V4L2;
    } else if (name == "avfoundation") {
        api = cv::CAP_AVFOUNDATION;
    } else {
        return false;
    }
    return true;
}

void drawOverlay(cv::Mat& img, const std::string& text) {
    constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double kScale = 0.6;
    constexpr int kThickness = 1;
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(text, kFont, kScale, kThickness, &baseline);
    const cv::Point org(10, 10 + ts.height);
    cv::rectangle(img, cv::Point(org.x - 6, org.y - ts.height - 6),
                  cv::Point(org.x + ts.width + 6, org.y + baseline + 4), cv::Scalar(0, 0, 0),
                  cv::FILLED);
    cv::putText(img, text, org, kFont, kScale, cv::Scalar(0, 255, 0), kThickness, cv::LINE_AA);
}

}  // namespace

int main(int argc, char** argv) {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);

    cv::CommandLineParser args(argc, argv, kKeys);
    args.about("Fruit-Finder webcam viewer (Phase 0)");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }

    const int camera = args.get<int>("camera");
    const std::string backend_name = args.get<std::string>("backend");
    const int width = args.get<int>("width");
    const int height = args.get<int>("height");
    const int max_frames = args.get<int>("frames");
    const bool headless = args.has("headless");
    if (!args.check()) {
        args.printErrors();
        return 2;
    }

    int api = cv::CAP_ANY;
    if (!parseBackend(backend_name, api)) {
        std::fprintf(stderr, "Unknown backend '%s' (use any, msmf, dshow, v4l2 or avfoundation)\n",
                     backend_name.c_str());
        return 2;
    }

    cv::VideoCapture cap;
    if (!cap.open(camera, api)) {
        std::fprintf(stderr, "Could not open camera %d with backend '%s'\n", camera,
                     backend_name.c_str());
        return 1;
    }
    if (width > 0) {
        cap.set(cv::CAP_PROP_FRAME_WIDTH, width);
    }
    if (height > 0) {
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, height);
    }

    std::printf("Camera %d opened: backend=%s, %dx%d, reported fps=%.1f\n", camera,
                cap.getBackendName().c_str(),
                static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)),
                static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT)),
                cap.get(cv::CAP_PROP_FPS));

    if (!headless) {
        cv::namedWindow(kWindow, cv::WINDOW_AUTOSIZE);
    }

    fruitfinder::FpsCounter fps(1.0);
    cv::Mat frame;
    cv::Mat view;
    long long frame_count = 0;
    int64_t first_ns = 0;
    int64_t last_ns = 0;
    int64_t last_print_ns = 0;
    bool paused = false;

    while (true) {
        if (!paused) {
            if (!cap.read(frame) || frame.empty()) {
                std::fprintf(stderr, "Camera stopped delivering frames\n");
                break;
            }
            last_ns = fruitfinder::nowNs();
            if (frame_count == 0) {
                first_ns = last_ns;
                last_print_ns = last_ns;
            }
            fps.tick(last_ns);
            ++frame_count;
        }

        if (headless) {
            if (last_ns - last_print_ns >= fruitfinder::secondsToNs(1.0)) {
                std::printf("frame %lld  %.1f fps\n", frame_count, fps.fps());
                last_print_ns = last_ns;
            }
        } else {
            frame.copyTo(view);
            drawOverlay(view, cv::format("%.1f fps  %dx%d  frame %lld%s", fps.fps(), frame.cols,
                                         frame.rows, frame_count, paused ? "  [PAUSED]" : ""));
            cv::imshow(kWindow, view);

            const int key = cv::waitKey(paused ? 30 : 1) & 0xFF;
            if (key == 'q' || key == 27) {
                break;
            }
            if (key == ' ') {
                paused = !paused;
            } else if (key == 's') {
                const std::string path = cv::format("snapshot_%06lld.png", frame_count);
                if (cv::imwrite(path, frame)) {
                    std::printf("Saved %s\n", path.c_str());
                }
            }
            if (cv::getWindowProperty(kWindow, cv::WND_PROP_VISIBLE) < 1) {
                break;  // window closed with the X button
            }
        }

        if (max_frames > 0 && frame_count >= max_frames) {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();

    const double elapsed_s = fruitfinder::nsToSeconds(last_ns - first_ns);
    std::printf("Captured %lld frames in %.2f s (average %.1f fps)\n", frame_count, elapsed_s,
                elapsed_s > 0 ? static_cast<double>(frame_count - 1) / elapsed_s : 0.0);
    return 0;
}
