#include "fruitfinder/sources/source_factory.hpp"

#include <algorithm>
#include <cctype>
#include <system_error>

#include "fruitfinder/core/log.hpp"
#include "fruitfinder/platform/udp_socket.hpp"
#include "fruitfinder/sources/cutouts.hpp"
#include "fruitfinder/sources/network_source.hpp"
#include "fruitfinder/sources/replay_source.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

bool allDigits(std::string_view s) {
    return !s.empty() &&
           std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

std::optional<SourceSpec> guessSpec(std::string_view text) {
    if (allDigits(text)) {
        return SourceSpec{SourceSpec::Kind::Webcam, std::string(text)};
    }
    const fs::path p{std::string(text)};
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        if (fs::exists(p / "recording.yaml", ec)) {
            return SourceSpec{SourceSpec::Kind::Replay, std::string(text)};
        }
        return SourceSpec{SourceSpec::Kind::Images, std::string(text)};
    }
    if (fs::is_regular_file(p, ec)) {
        std::string ext = p.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".yaml" || ext == ".yml" || ext == ".json") {
            return SourceSpec{SourceSpec::Kind::Synthetic, std::string(text)};
        }
        return SourceSpec{SourceSpec::Kind::Video, std::string(text)};
    }
    return std::nullopt;
}

}  // namespace

const char* toString(SourceSpec::Kind kind) {
    switch (kind) {
        case SourceSpec::Kind::Webcam:
            return "webcam";
        case SourceSpec::Kind::Video:
            return "video";
        case SourceSpec::Kind::Images:
            return "images";
        case SourceSpec::Kind::Replay:
            return "replay";
        case SourceSpec::Kind::Synthetic:
            return "synthetic";
        case SourceSpec::Kind::OptiTrack:
            return "optitrack";
        case SourceSpec::Kind::Network:
            return "net";
    }
    return "?";
}

std::optional<SourceSpec> parseSourceSpec(std::string_view text) {
    if (text.empty()) {
        return std::nullopt;
    }
    // Split at the first ':' only, so Windows paths (video:C:\clip.mp4) survive.
    const auto colon = text.find(':');
    const std::string_view head = text.substr(0, colon);
    const std::string_view tail =
        colon == std::string_view::npos ? std::string_view{} : text.substr(colon + 1);

    struct Prefix {
        std::string_view name;
        SourceSpec::Kind kind;
        bool needs_arg;
    };
    static constexpr Prefix kPrefixes[] = {
        {"webcam", SourceSpec::Kind::Webcam, false},
        {"camera", SourceSpec::Kind::Webcam, false},
        {"video", SourceSpec::Kind::Video, true},
        {"images", SourceSpec::Kind::Images, true},
        {"replay", SourceSpec::Kind::Replay, true},
        {"synthetic", SourceSpec::Kind::Synthetic, false},
        {"optitrack", SourceSpec::Kind::OptiTrack, false},
        {"net", SourceSpec::Kind::Network, true},
    };
    for (const auto& p : kPrefixes) {
        if (head == p.name) {
            if (p.needs_arg && tail.empty() && p.kind != SourceSpec::Kind::Network) {
                logError(std::string(p.name) + " source needs a path, e.g. " +
                         std::string(p.name) + ":path");
                return std::nullopt;
            }
            if ((p.kind == SourceSpec::Kind::Webcam || p.kind == SourceSpec::Kind::OptiTrack) &&
                !tail.empty() && !allDigits(tail)) {
                logError(std::string(p.name) + " source takes a number, e.g. " +
                         std::string(p.name) + ":0");
                return std::nullopt;
            }
            if (p.kind == SourceSpec::Kind::Network) {
                const auto hp = platform::parseHostPort(tail);
                if (!hp || hp->host.empty()) {
                    logError("net source needs HOST:PORT, e.g. net:192.168.1.20:9871");
                    return std::nullopt;
                }
            }
            std::string arg(tail);
            if (p.kind == SourceSpec::Kind::Webcam && arg.empty()) {
                arg = "0";
            }
            return SourceSpec{p.kind, arg};
        }
    }
    if (auto guessed = guessSpec(text)) {
        return guessed;
    }
    logError("Unrecognised source '" + std::string(text) +
             "' (use webcam:N, video:PATH, images:DIR, replay:DIR, synthetic[:SCENE], optitrack[:SERIAL] "
             "or net:HOST:PORT)");
    return std::nullopt;
}

std::optional<int> parseCaptureBackend(std::string_view name) {
    if (name.empty() || name == "any") return cv::CAP_ANY;
    if (name == "msmf") return cv::CAP_MSMF;
    if (name == "dshow") return cv::CAP_DSHOW;
    if (name == "v4l2") return cv::CAP_V4L2;
    if (name == "avfoundation") return cv::CAP_AVFOUNDATION;
    return std::nullopt;
}

FrameSourcePtr makeSource(const SourceSpec& spec, const SourceOptions& opts) {
    switch (spec.kind) {
        case SourceSpec::Kind::Webcam: {
            CameraOptions cam = opts.camera;
            cam.index = spec.arg.empty() ? 0 : std::stoi(spec.arg);
            return std::make_unique<CameraSource>(cam);
        }
        case SourceSpec::Kind::Video:
            return std::make_unique<VideoFileSource>(fs::path(spec.arg));
        case SourceSpec::Kind::Images:
            return std::make_unique<ImageSequenceSource>(fs::path(spec.arg), opts.images_fps);
        case SourceSpec::Kind::Replay:
            return std::make_unique<ReplaySource>(fs::path(spec.arg));
        case SourceSpec::Kind::Synthetic: {
            SynthScene scene = defaultScene();
            if (!spec.arg.empty()) {
                auto loaded = loadScene(fs::path(spec.arg));
                if (!loaded) {
                    return nullptr;
                }
                scene = std::move(*loaded);
            }
            if (!opts.cutouts.empty()) {
                const auto lib = CutoutLibrary::load(opts.cutouts);
                if (!lib) {
                    return nullptr;
                }
                const int n = applyCutouts(scene, *lib);
                logInfo(cv::format("Cutouts: %d of %zu fruit drawn from photos in %s", n,
                                   scene.objects.size(), opts.cutouts.string().c_str()));
            }
            return std::make_unique<SyntheticSource>(std::move(scene), opts.ground_truth_csv);
        }
        case SourceSpec::Kind::OptiTrack: {
            OptiTrackOptions o = opts.optitrack;
            o.serial = spec.arg.empty() ? 0 : std::stoi(spec.arg);
            return std::make_unique<OptiTrackSource>(o);
        }
        case SourceSpec::Kind::Network: {
            const auto hp = platform::parseHostPort(spec.arg);
            if (!hp) {
                return nullptr;
            }
            NetworkSourceOptions o = opts.network;
            o.host = hp->host;
            o.port = hp->port;
            return std::make_unique<NetworkSource>(o);
        }
    }
    return nullptr;
}

}  // namespace fruitfinder
