#include "app_config.hpp"

#include <type_traits>

#include <opencv2/core.hpp>

#include "fruitfinder/core/config_file.hpp"
#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

namespace {

template <typename T>
void readInto(const cv::FileNode& root, const char* key, T& value) {
    const cv::FileNode n = root[key];
    if (!n.empty()) {
        if constexpr (std::is_same_v<T, bool>) {
            value = static_cast<int>(n) != 0;
        } else if constexpr (std::is_same_v<T, std::string>) {
            value = static_cast<std::string>(n);
        } else if constexpr (std::is_same_v<T, int64_t>) {
            value = static_cast<int64_t>(static_cast<double>(n));
        } else {
            value = static_cast<T>(n);
        }
    }
}

}  // namespace

bool loadAppConfig(const std::filesystem::path& path, AppConfig& cfg) {
    try {
        cv::FileStorage fs;
        if (!openConfigFile(fs, path)) {
            logError("Could not open config file " + path.string());
            return false;
        }
        const cv::FileNode root = fs.root();
        readInto(root, "source", cfg.source);
        readInto(root, "backend", cfg.backend);
        readInto(root, "width", cfg.width);
        readInto(root, "height", cfg.height);
        readInto(root, "camera_fps", cfg.camera_fps);
        readInto(root, "optitrack_exposure", cfg.optitrack_exposure);
        readInto(root, "optitrack_ir", cfg.optitrack_ir);
        readInto(root, "optitrack_ir_filter", cfg.optitrack_ir_filter);
        readInto(root, "optitrack_mjpeg", cfg.optitrack_mjpeg);
        readInto(root, "images_fps", cfg.images_fps);
        readInto(root, "speed", cfg.speed);
        readInto(root, "loop", cfg.loop);
        readInto(root, "detector", cfg.detector);
        readInto(root, "mono_detector", cfg.mono_detector);
        readInto(root, "catalog", cfg.catalog);
        readInto(root, "tile_zoom", cfg.tile_zoom);
        readInto(root, "tile_roi", cfg.tile_roi);
        readInto(root, "eval", cfg.eval);
        readInto(root, "oracle_noise", cfg.oracle_noise);
        readInto(root, "oracle_miss", cfg.oracle_miss);
        readInto(root, "oracle_fp", cfg.oracle_fp);
        readInto(root, "oracle_latency_ms", cfg.oracle_latency_ms);
        readInto(root, "track", cfg.track);
        readInto(root, "appearance", cfg.appearance);
        readInto(root, "async", cfg.async);
        readInto(root, "detect_hz", cfg.detect_hz);
        readInto(root, "preload", cfg.preload);
        readInto(root, "tracks_csv", cfg.tracks_csv);
        readInto(root, "tracks_json", cfg.tracks_json);
        readInto(root, "udp", cfg.udp);
        readInto(root, "udp_format", cfg.udp_format);
        readInto(root, "mono", cfg.mono);
        readInto(root, "record", cfg.record);
        readInto(root, "record_dir", cfg.record_dir);
        readInto(root, "record_format", cfg.record_format);
        readInto(root, "serve", cfg.serve);
        readInto(root, "ground_truth", cfg.ground_truth);
        readInto(root, "cutouts", cfg.cutouts);
        readInto(root, "truth", cfg.truth);
        readInto(root, "frames", cfg.frames);
        readInto(root, "headless", cfg.headless);
        readInto(root, "view", cfg.view);
        readInto(root, "roi", cfg.roi);
        readInto(root, "only", cfg.only);
        readInto(root, "max_fruit", cfg.max_fruit);
        readInto(root, "min_conf", cfg.min_conf);
        readInto(root, "axis_points", cfg.axis_points);
        return true;
    } catch (const cv::Exception& e) {
        logError("Could not parse config file " + path.string() + ": " + e.what());
        return false;
    }
}

}  // namespace fruitfinder
