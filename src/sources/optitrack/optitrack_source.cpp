// OptiTrack Camera SDK frame source.
//
// UNTESTED: written from the Camera SDK documentation and samples (CameraLibrary
// namespace: CameraManager, CameraList, Camera, Frame). It has not been compiled against a
// real SDK or run with a camera. Function names differ slightly between SDK versions;
// check each call below against the installed headers (cameralibrary.h) and samples.
// All SDK usage is confined to this file.

#include "fruitfinder/sources/optitrack_source.hpp"

#include <chrono>
#include <cmath>
#include <thread>

#include "cameralibrary.h"
#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

bool optiTrackAvailable() { return true; }

struct OptiTrackSource::Impl {
    CameraLibrary::Camera* camera = nullptr;
    bool manager_started = false;
    int serial = 0;
    int64_t last_frame_id = -1;
    int64_t t0_hw_ns = -1;  // first hardware timestamp, to start the clock near zero
};

OptiTrackSource::OptiTrackSource(OptiTrackOptions options)
    : impl_(std::make_unique<Impl>()), opts_(options) {}

OptiTrackSource::~OptiTrackSource() { close(); }

bool OptiTrackSource::open() {
    using namespace CameraLibrary;
    CameraManager::X().WaitForInitialization();
    impl_->manager_started = true;
    if (!CameraManager::X().AreCamerasInitialized()) {
        logError("OptiTrack: no cameras initialised (is Motive running? are cameras connected?)");
        return false;
    }

    CameraList list;
    int chosen = -1;
    for (int i = 0; i < list.Count(); ++i) {
        logInfo(cv::format("OptiTrack camera %d: %s (serial %d)", i, list[i].Name(),
                           list[i].Serial()));
        if (chosen < 0 && (opts_.serial == 0 || list[i].Serial() == opts_.serial)) {
            chosen = i;
        }
    }
    if (chosen < 0) {
        logError(opts_.serial == 0 ? "OptiTrack: no cameras found"
                                   : cv::format("OptiTrack: camera serial %d not found", opts_.serial));
        return false;
    }
    impl_->camera = CameraManager::X().GetCamera(list[chosen].UID());
    if (!impl_->camera) {
        logError("OptiTrack: could not open the camera");
        return false;
    }
    Camera* cam = impl_->camera;
    impl_->serial = cam->Serial();

    cam->SetVideoType(opts_.mjpeg ? Core::MJPEGMode : Core::GrayscaleMode);
    if (opts_.fps > 0) cam->SetFrameRate(opts_.fps);
    if (opts_.exposure >= 0) cam->SetExposure(opts_.exposure);
    if (opts_.threshold >= 0) cam->SetThreshold(opts_.threshold);
    if (opts_.ir_intensity >= 0) cam->SetIntensity(opts_.ir_intensity);
    if (cam->IsFilterSwitchAvailable()) cam->SetIRFilter(opts_.ir_filter);
    cam->SetTextOverlay(false);
    cam->Start();

    size_ = {cam->Width(), cam->Height()};
    fps_ = static_cast<double>(cam->FrameRate());
    impl_->last_frame_id = -1;
    impl_->t0_hw_ns = -1;
    dropped_ = 0;
    return true;
}

bool OptiTrackSource::read(Frame& out) {
    using namespace CameraLibrary;
    if (!impl_->camera) {
        return false;
    }
    const int64_t deadline = nowNs() + secondsToNs(opts_.frame_timeout_s);
    for (;;) {
        CameraLibrary::Frame* f = impl_->camera->GetFrame();
        if (f) {
            // Rasterize straight into our buffer (reused when the size is unchanged).
            out.image.create(size_, CV_8UC1);
            f->Rasterize(static_cast<unsigned int>(size_.width), static_cast<unsigned int>(size_.height),
                         static_cast<unsigned int>(out.image.step), 8, out.image.data);
            const int64_t id = f->FrameID();
            const int64_t hw_ns = static_cast<int64_t>(f->TimeStamp() * 1e9);
            f->Release();

            if (impl_->last_frame_id >= 0 && id > impl_->last_frame_id + 1) {
                dropped_ += id - impl_->last_frame_id - 1;
            }
            impl_->last_frame_id = id;
            if (impl_->t0_hw_ns < 0) {
                impl_->t0_hw_ns = hw_ns;
            }
            out.id = static_cast<uint64_t>(id);
            out.t_ns = hw_ns - impl_->t0_hw_ns;  // hardware clock, starting at ~0
            out.camera = impl_->serial;
            out.format = PixelFormat::Mono8;
            return true;
        }
        if (nowNs() > deadline) {
            logError("OptiTrack: no frame received within the timeout");
            return false;
        }
        // GetFrame() does not block; yield rather than sleep (Windows sleeps are >= 1 ms,
        // longer than a frame at high rates).
        std::this_thread::yield();
    }
}

void OptiTrackSource::close() {
    if (impl_ && impl_->camera) {
        impl_->camera->Stop();
        impl_->camera->Release();
        impl_->camera = nullptr;
    }
    if (impl_ && impl_->manager_started) {
        CameraLibrary::CameraManager::X().Shutdown();
        impl_->manager_started = false;
    }
}

bool OptiTrackSource::requestFrameRate(double fps) {
    if (!impl_ || !impl_->camera || !(fps > 0.0)) {
        return false;
    }
    CameraLibrary::Camera* cam = impl_->camera;
    cam->SetFrameRate(static_cast<int>(std::lround(fps)));
    fps_ = static_cast<double>(cam->FrameRate());
    logInfo(cv::format("OptiTrack camera %d: asked for %.0f fps, camera reports %.0f fps",
                       impl_->serial, fps, fps_));
    return true;
}

std::string OptiTrackSource::describe() const {
    return cv::format("OptiTrack camera %d (%s)", impl_ ? impl_->serial : 0,
                      opts_.mjpeg ? "MJPEG" : "grayscale");
}

}  // namespace fruitfinder
