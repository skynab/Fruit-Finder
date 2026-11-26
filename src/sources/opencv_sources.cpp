#include "fruitfinder/sources/opencv_sources.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <system_error>

#include <opencv2/imgcodecs.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/log.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

double sanitizeFps(double fps, double fallback) {
    return (std::isfinite(fps) && fps > 0.0 && fps < 100000.0) ? fps : fallback;
}

int64_t frameTimeNs(int64_t index, double fps) {
    return static_cast<int64_t>(std::llround(static_cast<double>(index) * 1e9 / fps));
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool isImageFile(const fs::path& p) {
    static const char* kExts[] = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm", ".ppm"};
    const std::string ext = lower(p.extension().string());
    return std::any_of(std::begin(kExts), std::end(kExts),
                       [&](const char* e) { return ext == e; });
}

}  // namespace

// ---------------------------------------------------------------------------- Camera

bool CameraSource::open() {
    if (!cap_.open(opts_.index, opts_.api)) {
        logError(cv::format("Could not open camera %d", opts_.index));
        return false;
    }
    if (opts_.width > 0) {
        cap_.set(cv::CAP_PROP_FRAME_WIDTH, opts_.width);
    }
    if (opts_.height > 0) {
        cap_.set(cv::CAP_PROP_FRAME_HEIGHT, opts_.height);
    }
    if (opts_.fps > 0) {
        cap_.set(cv::CAP_PROP_FPS, opts_.fps);
    }
    size_ = cv::Size(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)),
                     static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)));
    fps_ = sanitizeFps(cap_.get(cv::CAP_PROP_FPS), 0.0);
    next_id_ = 0;
    return true;
}

bool CameraSource::read(Frame& out) {
    if (!cap_.grab()) {
        return false;
    }
    const int64_t t = nowNs();
    if (!cap_.retrieve(out.image) || out.image.empty()) {
        return false;
    }
    convertImage(out.image, PixelFormat::BGR8, out.image);
    out.id = next_id_++;
    out.t_ns = t;
    out.camera = opts_.index;
    out.format = PixelFormat::BGR8;
    size_ = out.image.size();
    return true;
}

bool CameraSource::requestFrameRate(double fps) {
    if (!cap_.isOpened() || !(fps > 0.0)) {
        return false;
    }
    // Many webcams and backends ignore this or only offer a few fixed rates; the pipeline
    // skips frames to hold a lower target either way.
    const bool accepted = cap_.set(cv::CAP_PROP_FPS, fps);
    fps_ = sanitizeFps(cap_.get(cv::CAP_PROP_FPS), fps_);
    logInfo(cv::format("Camera %d: asked for %.0f fps, %s (reports %.0f fps)", opts_.index, fps,
                       accepted ? "accepted" : "not supported by this camera/backend", fps_));
    return accepted;
}

std::string CameraSource::describe() const {
    return cv::format("camera %d (%s)", opts_.index,
                      cap_.isOpened() ? cap_.getBackendName().c_str() : "closed");
}

// ---------------------------------------------------------------------------- Video file

bool VideoFileSource::open() {
    std::error_code ec;
    if (!fs::is_regular_file(path_, ec)) {
        logError("Video file not found: " + path_.string());
        return false;
    }
    if (!cap_.open(path_.string())) {
        logError("Could not open video file: " + path_.string());
        return false;
    }
    size_ = cv::Size(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)),
                     static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)));
    fps_ = sanitizeFps(cap_.get(cv::CAP_PROP_FPS), 30.0);
    const double n = cap_.get(cv::CAP_PROP_FRAME_COUNT);
    count_ = (std::isfinite(n) && n > 0) ? static_cast<int64_t>(n) : -1;
    index_ = 0;
    return true;
}

bool VideoFileSource::read(Frame& out) {
    if (!cap_.read(out.image) || out.image.empty()) {
        return false;
    }
    convertImage(out.image, PixelFormat::BGR8, out.image);
    out.id = static_cast<uint64_t>(index_);
    out.t_ns = frameTimeNs(index_, fps_);
    out.camera = 0;
    out.format = PixelFormat::BGR8;
    ++index_;
    return true;
}

bool VideoFileSource::seek(int64_t index) {
    if (index < 0 || (count_ > 0 && index >= count_)) {
        return false;
    }
    if (!cap_.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(index))) {
        return false;
    }
    index_ = index;
    return true;
}

std::string VideoFileSource::describe() const {
    return cv::format("video %s (%s)", path_.filename().string().c_str(),
                      cap_.isOpened() ? cap_.getBackendName().c_str() : "closed");
}

// ---------------------------------------------------------------------------- Images

bool naturalLess(const std::string& a, const std::string& b) {
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[j]);
        if (std::isdigit(ca) && std::isdigit(cb)) {
            size_t ie = i;
            size_t je = j;
            while (ie < a.size() && std::isdigit(static_cast<unsigned char>(a[ie]))) ++ie;
            while (je < b.size() && std::isdigit(static_cast<unsigned char>(b[je]))) ++je;
            size_t is = i;
            size_t js = j;
            while (is + 1 < ie && a[is] == '0') ++is;  // skip leading zeros
            while (js + 1 < je && b[js] == '0') ++js;
            const size_t la = ie - is;
            const size_t lb = je - js;
            if (la != lb) {
                return la < lb;
            }
            const int cmp = a.compare(is, la, b, js, lb);
            if (cmp != 0) {
                return cmp < 0;
            }
            i = ie;
            j = je;
        } else {
            const int la = std::tolower(ca);
            const int lb = std::tolower(cb);
            if (la != lb) {
                return la < lb;
            }
            ++i;
            ++j;
        }
    }
    if ((a.size() - i) != (b.size() - j)) {
        return (a.size() - i) < (b.size() - j);
    }
    return a < b;
}

bool ImageSequenceSource::open() {
    std::error_code ec;
    if (!fs::is_directory(dir_, ec)) {
        logError("Image folder not found: " + dir_.string());
        return false;
    }
    files_.clear();
    for (const auto& entry : fs::directory_iterator(dir_, ec)) {
        if (entry.is_regular_file() && isImageFile(entry.path())) {
            files_.push_back(entry.path());
        }
    }
    if (files_.empty()) {
        logError("No images found in " + dir_.string());
        return false;
    }
    std::sort(files_.begin(), files_.end(), [](const fs::path& x, const fs::path& y) {
        return naturalLess(x.filename().string(), y.filename().string());
    });
    const cv::Mat first = cv::imread(files_.front().string(), cv::IMREAD_UNCHANGED);
    if (first.empty() || first.depth() != CV_8U) {
        logError("Could not read an 8-bit image from " + files_.front().string());
        return false;
    }
    format_ = first.channels() == 1 ? PixelFormat::Mono8 : PixelFormat::BGR8;
    size_ = first.size();
    fps_ = sanitizeFps(fps_, 30.0);
    index_ = 0;
    return true;
}

bool ImageSequenceSource::read(Frame& out) {
    if (index_ >= static_cast<int64_t>(files_.size())) {
        return false;
    }
    const auto& path = files_[static_cast<size_t>(index_)];
    const cv::Mat img = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (img.empty() || img.depth() != CV_8U) {
        logError("Could not read image " + path.string());
        return false;
    }
    convertImage(img, format_, out.image);
    out.id = static_cast<uint64_t>(index_);
    out.t_ns = frameTimeNs(index_, fps_);
    out.camera = 0;
    out.format = format_;
    ++index_;
    return true;
}

bool ImageSequenceSource::seek(int64_t index) {
    if (index < 0 || index >= static_cast<int64_t>(files_.size())) {
        return false;
    }
    index_ = index;
    return true;
}

std::string ImageSequenceSource::describe() const {
    return cv::format("images %s (%zu files)", dir_.string().c_str(), files_.size());
}

}  // namespace fruitfinder
