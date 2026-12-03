#include "fruitfinder/detection/tiled_detector.hpp"

#include <algorithm>
#include <cmath>

#include "fruitfinder/detection/dnn_detector.hpp"
#include "fruitfinder/detection/mono_switch_detector.hpp"

namespace fruitfinder {

namespace {

constexpr int kDefaultNetPx = 640;  // non-DNN inner detectors

int roundUp32(int v) { return std::max(32, (v + 31) / 32 * 32); }

}  // namespace

TiledDetector::TiledDetector(DetectorPtr inner) : TiledDetector(std::move(inner), Options{}) {}

TiledDetector::TiledDetector(DetectorPtr inner, Options options)
    : inner_(std::move(inner)), opts_(options) {}

std::string TiledDetector::name() const {
    return "tiled + " + inner_->name();
}

TiledDetector::Stats TiledDetector::lastStats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return last_;
}

std::vector<int> TiledDetector::tileStarts(int length, int tile, int overlap) {
    if (length <= tile || tile <= 0) {
        return {0};
    }
    overlap = std::clamp(overlap, 0, tile - 1);
    // n tiles over `length` with every neighbour pair sharing >= overlap pixels:
    // (n - 1) * (tile - overlap) >= length - tile.
    const int n = 1 + (length - tile + (tile - overlap) - 1) / (tile - overlap);
    std::vector<int> starts(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        starts[static_cast<size_t>(i)] = static_cast<int>(
            std::lround(static_cast<double>(i) * (length - tile) / std::max(1, n - 1)));
    }
    return starts;
}

std::vector<cv::Rect> TiledDetector::tiles(const cv::Rect& area, int tile, int overlap) {
    std::vector<cv::Rect> out;
    for (int y : tileStarts(area.height, tile, overlap)) {
        for (int x : tileStarts(area.width, tile, overlap)) {
            out.push_back(cv::Rect(area.x + x, area.y + y, tile, tile) & area);
        }
    }
    return out;
}

bool TiledDetector::cutByTile(const cv::Rect2f& box, const cv::Rect& tile, cv::Size frame,
                              float margin) {
    const auto tx0 = static_cast<float>(tile.x);
    const auto ty0 = static_cast<float>(tile.y);
    const auto tx1 = static_cast<float>(tile.x + tile.width);
    const auto ty1 = static_cast<float>(tile.y + tile.height);
    return (tile.x > 0 && box.x <= tx0 + margin) ||
           (tile.y > 0 && box.y <= ty0 + margin) ||
           (tile.x + tile.width < frame.width && box.x + box.width >= tx1 - margin) ||
           (tile.y + tile.height < frame.height && box.y + box.height >= ty1 - margin);
}

IDetector& TiledDetector::innerFor(PixelFormat format) {
    if (auto* sw = dynamic_cast<MonoSwitchDetector*>(inner_.get())) {
        return sw->pick(format);
    }
    return *inner_;
}

std::vector<Detection> TiledDetector::detect(const Frame& frame) {
    Stats st;
    IDetector& det = innerFor(frame.format);
    auto* dnn = dynamic_cast<DnnDetector*>(&det);
    const cv::Size model = dnn ? dnn->config().input_size : cv::Size(kDefaultNetPx, kDefaultNetPx);
    const int net = roundUp32(opts_.net_px > 0 ? opts_.net_px : std::max(model.width, model.height));
    const float zoom = std::max(0.05f, opts_.zoom);
    const int tile = std::max(32, static_cast<int>(std::lround(static_cast<float>(net) / zoom)));
    const int overlap = static_cast<int>(std::lround(std::clamp(opts_.overlap, 0.f, 0.9f) * tile));
    const cv::Size size = frame.image.size();
    const cv::Rect whole({0, 0}, size);
    const cv::Rect area = opts_.roi.empty() ? whole : (opts_.roi & whole);

    if (frame.image.empty() || area.empty() ||
        (opts_.roi.empty() && size.width <= tile && size.height <= tile)) {
        st.cost = frame.image.empty() ? 0.f : 1.f;
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            last_ = st;
        }
        return frame.image.empty() ? std::vector<Detection>{} : det.detect(frame);
    }

    const float margin = std::max(2.f, opts_.edge_margin * static_cast<float>(tile));
    const float near_edge = std::max(margin, opts_.near_edge * static_cast<float>(tile));
    std::vector<Detection> full;
    if (opts_.full_frame) {
        full = det.detect(frame);
        st.cost += 1.f;
    }
    std::vector<Detection> all = full;
    // A piece of a big fruit that a tile cut, whose box stops short of the cut: near an inner
    // edge and mostly inside a bigger box of the same class from the full-frame pass.
    const auto pieceOfBigger = [&](const Detection& d) {
        return std::any_of(full.begin(), full.end(), [&](const Detection& f) {
            return f.cls == d.cls && f.box.area() >= 1.5f * d.box.area() &&
                   (f.box & d.box).area() >= 0.8f * d.box.area();
        });
    };
    const double model_area = static_cast<double>(model.area());
    for (const cv::Rect& t : tiles(area, tile, overlap)) {
        Frame sub = frame;
        sub.image = frame.image(t);  // a view: the inner detector letterboxes it
        std::vector<Detection> dets;
        if (dnn) {
            // Network side for this tile at `zoom` (edge tiles may be narrower than `tile`).
            const cv::Size in(roundUp32(static_cast<int>(std::lround(t.width * zoom))),
                              roundUp32(static_cast<int>(std::lround(t.height * zoom))));
            const cv::Size sq(std::max(in.width, in.height), std::max(in.width, in.height));
            dets = dnn->detect(sub, sq);  // square: one loaded net for every tile
            st.cost += static_cast<float>(sq.area() / model_area);
        } else {
            dets = det.detect(sub);
            st.cost += static_cast<float>(static_cast<double>(t.area()) / std::max(1, size.area()));
        }
        ++st.tiles;
        for (auto& d : dets) {
            d.box.x += static_cast<float>(t.x);
            d.box.y += static_cast<float>(t.y);
            if (opts_.full_frame && (cutByTile(d.box, t, size, margin) ||
                                     (cutByTile(d.box, t, size, near_edge) && pieceOfBigger(d)))) {
                ++st.cut;
                continue;
            }
            all.push_back(d);
        }
    }
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        last_ = st;
    }
    // Duplicates from overlapping passes, then one fruit given two classes by different passes
    // (or by one: small fruit are easily called apple and orange at once).
    return nonMaxSuppression(nonMaxSuppression(std::move(all), opts_.nms_iou, false),
                             opts_.same_fruit_iou, /*class_agnostic=*/true);
}

}  // namespace fruitfinder
