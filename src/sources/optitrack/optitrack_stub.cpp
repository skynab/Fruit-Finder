// Stand-in used when the project is built without the OptiTrack Camera SDK.

#include "fruitfinder/sources/optitrack_source.hpp"

#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

bool optiTrackAvailable() { return false; }

struct OptiTrackSource::Impl {};

OptiTrackSource::OptiTrackSource(OptiTrackOptions options) : opts_(options) {}

OptiTrackSource::~OptiTrackSource() = default;

bool OptiTrackSource::open() {
    logError("This build has no OptiTrack support. Rebuild on Windows with "
             "-DFRUIT_WITH_OPTITRACK=ON and the OptiTrack Camera SDK installed "
             "(see README, \"OptiTrack cameras\").");
    return false;
}

bool OptiTrackSource::read(Frame&) { return false; }

void OptiTrackSource::close() {}

bool OptiTrackSource::requestFrameRate(double) { return false; }

std::string OptiTrackSource::describe() const {
    return cv::format("OptiTrack camera %d (not available in this build)", opts_.serial);
}

}  // namespace fruitfinder
