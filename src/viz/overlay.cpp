#include "fruitfinder/viz/overlay.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace fruitfinder {

cv::Scalar idColor(int id) {
    static const cv::Scalar kPalette[] = {
        {75, 25, 230},  {75, 180, 60},  {25, 225, 255}, {200, 130, 0},  {48, 130, 245},
        {180, 30, 145}, {240, 240, 70}, {230, 50, 240}, {60, 245, 210}, {212, 190, 250},
    };
    constexpr int n = static_cast<int>(sizeof(kPalette) / sizeof(kPalette[0]));
    return kPalette[((id % n) + n) % n];
}

void drawInfoPanel(cv::Mat& bgr, const std::vector<std::string>& lines) {
    if (lines.empty() || bgr.empty()) {
        return;
    }
    constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double kScale = 0.5;
    constexpr int kThick = 1;
    constexpr int kPad = 6;
    int baseline = 0;
    int width = 0;
    int line_h = 0;
    for (const auto& l : lines) {
        const cv::Size ts = cv::getTextSize(l, kFont, kScale, kThick, &baseline);
        width = std::max(width, ts.width);
        line_h = std::max(line_h, ts.height + baseline + 4);
    }
    const cv::Rect panel =
        cv::Rect(4, 4, width + 2 * kPad, line_h * static_cast<int>(lines.size()) + kPad) &
        cv::Rect(0, 0, bgr.cols, bgr.rows);
    cv::Mat roi = bgr(panel);
    cv::Mat dark(roi.size(), roi.type(), cv::Scalar::all(0));
    cv::addWeighted(roi, 0.4, dark, 0.6, 0.0, roi);
    int y = panel.y + kPad / 2;
    for (const auto& l : lines) {
        y += line_h;
        cv::putText(bgr, l, {panel.x + kPad, y - baseline - 2}, kFont, kScale,
                    cv::Scalar(255, 255, 255), kThick, cv::LINE_AA);
    }
}

void drawGroundTruth(cv::Mat& bgr, const std::vector<GroundTruth>& truth) {
    for (const auto& g : truth) {
        const cv::Scalar c = idColor(g.object_id);
        cv::rectangle(bgr, cv::Rect(g.box), c, 1, cv::LINE_AA);
        cv::circle(bgr, cv::Point(g.center), 2, c, cv::FILLED, cv::LINE_AA);
        cv::putText(bgr, cv::format("%d %s", g.object_id, g.label.c_str()),
                    cv::Point(static_cast<int>(g.box.x), static_cast<int>(g.box.y) - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv::LINE_AA);
    }
}

void drawDetections(cv::Mat& bgr, const std::vector<Detection>& dets) {
    constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double kScale = 0.5;
    for (const auto& d : dets) {
        const cv::Scalar c = fruitColor(d.cls);
        const cv::Rect r(d.box);
        cv::rectangle(bgr, r, c, 2, cv::LINE_AA);
        const std::string label = cv::format("%s %.2f", toString(d.cls), d.score);
        int baseline = 0;
        const cv::Size ts = cv::getTextSize(label, kFont, kScale, 1, &baseline);
        const cv::Point org(r.x, std::max(ts.height + 4, r.y + r.height + ts.height + 4));
        cv::rectangle(bgr, cv::Rect(org.x - 1, org.y - ts.height - 3, ts.width + 4, ts.height + 6),
                      c, cv::FILLED);
        cv::putText(bgr, label, {org.x + 1, org.y}, kFont, kScale, cv::Scalar(0, 0, 0), 1,
                    cv::LINE_AA);
    }
}

void updateTrails(TrailMap& trails, const std::vector<Track>& tracks, size_t max_len) {
    TrailMap next;
    for (const Track& t : tracks) {
        if (t.state == TrackState::Tentative) {
            continue;
        }
        auto& trail = next[t.id];
        if (const auto old = trails.find(t.id); old != trails.end()) {
            trail = std::move(old->second);
        }
        if (t.state == TrackState::Confirmed) {
            trail.push_back(t.center());
            while (trail.size() > max_len) {
                trail.pop_front();
            }
        }
    }
    trails = std::move(next);
}

std::vector<const Track*> shownTracks(const std::vector<Track>& tracks, const TrackFilter& filter) {
    std::vector<const Track*> out;
    for (const Track& t : tracks) {
        if (t.state == TrackState::Confirmed && (!filter.only || t.cls == *filter.only)) {
            out.push_back(&t);
        }
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const Track* a, const Track* b) { return a->confidence > b->confidence; });
    if (filter.max_count > 0 && out.size() > static_cast<size_t>(filter.max_count)) {
        out.resize(static_cast<size_t>(filter.max_count));
    }
    return out;
}

void drawTracksMinimal(cv::Mat& bgr, const std::vector<Track>& tracks, const TrailMap& trails,
                       const TrackFilter& filter, size_t trail_len) {
    constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double kScale = 0.55;
    for (const Track* tp : shownTracks(tracks, filter)) {
        const Track& t = *tp;
        const cv::Scalar c = idColor(static_cast<int>(t.id));
        if (const auto trail = trails.find(t.id); trail != trails.end()) {
            const auto& pts = trail->second;
            const size_t first = pts.size() > trail_len ? pts.size() - trail_len : 0;
            // A step longer than ~2 box sizes is the tracker re-linking the id, not motion:
            // leave a gap instead of a line across the image.
            const float max_step = std::max(30.f, 2.f * std::max(t.box.width, t.box.height));
            for (size_t i = first + 1; i < pts.size(); ++i) {
                const cv::Point2f d = pts[i] - pts[i - 1];
                if (d.x * d.x + d.y * d.y <= max_step * max_step) {
                    cv::line(bgr, pts[i - 1], pts[i], c, 2, cv::LINE_AA);
                }
            }
        }
        const cv::Rect r(t.box);
        cv::rectangle(bgr, r, c, 2, cv::LINE_AA);
        cv::circle(bgr, t.center(), 4, c, cv::FILLED, cv::LINE_AA);
        // Label on a filled tab above the box (inside it when the box touches the top edge).
        const std::string label = cv::format("#%u %s %.0f%%", t.id, toString(t.cls),
                                             100.f * t.confidence);
        int baseline = 0;
        const cv::Size ts = cv::getTextSize(label, kFont, kScale, 1, &baseline);
        const int y = r.y - ts.height - 6 >= 0 ? r.y : r.y + ts.height + 6;
        const int x = std::max(0, std::min(r.x, bgr.cols - ts.width - 6));  // keep it on screen
        cv::rectangle(bgr, cv::Rect(x, y - ts.height - 6, ts.width + 6, ts.height + 6), c,
                      cv::FILLED);
        cv::putText(bgr, label, {x + 3, y - 4}, kFont, kScale, cv::Scalar(0, 0, 0), 1,
                    cv::LINE_AA);
    }
}

void drawAxes(cv::Mat& bgr, const std::vector<Track>& tracks, const TrackAxisMap& axes,
              const TrackFilter& filter) {
    if (axes.empty()) {
        return;
    }
    for (const Track* t : shownTracks(tracks, filter)) {
        const auto a = axes.find(t->id);
        if (a == axes.end() || a->second.points.size() < 2) {
            continue;
        }
        const cv::Scalar c = idColor(static_cast<int>(t->id));
        std::vector<cv::Point> pts;
        for (const auto& p : a->second.points) {
            pts.emplace_back(cvRound(p.x), cvRound(p.y));
        }
        cv::polylines(bgr, pts, false, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);  // dark outline
        cv::polylines(bgr, pts, false, c, 2, cv::LINE_AA);
        for (size_t i = 0; i < pts.size(); ++i) {
            const int r = i == 0 ? 6 : 3;
            cv::circle(bgr, pts[i], r + 1, cv::Scalar(0, 0, 0), cv::FILLED, cv::LINE_AA);
            cv::circle(bgr, pts[i], r, c, cv::FILLED, cv::LINE_AA);
        }
    }
}

void drawStatusBar(cv::Mat& bgr, const std::string& text) {
    if (bgr.empty() || text.empty()) {
        return;
    }
    constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
    int baseline = 0;
    // Shrink the text to fit the image width (down to a still-readable size).
    double scale = 0.5;
    const int full_w = cv::getTextSize(text, kFont, scale, 1, &baseline).width;
    if (full_w > bgr.cols - 12) {
        scale = std::max(0.35, scale * (bgr.cols - 12) / full_w);
    }
    const cv::Size ts = cv::getTextSize(text, kFont, scale, 1, &baseline);
    const cv::Rect strip = cv::Rect(0, 0, bgr.cols, ts.height + baseline + 10) &
                           cv::Rect(0, 0, bgr.cols, bgr.rows);
    cv::Mat roi = bgr(strip);
    cv::Mat dark(roi.size(), roi.type(), cv::Scalar::all(0));
    cv::addWeighted(roi, 0.4, dark, 0.6, 0.0, roi);
    cv::putText(bgr, text, {6, ts.height + 5}, kFont, scale, cv::Scalar(255, 255, 255), 1,
                cv::LINE_AA);
}

void drawTracks(cv::Mat& bgr, const std::vector<Track>& tracks, const TrailMap& trails,
                const TrackFilter& filter) {
    const std::vector<const Track*> shown = shownTracks(tracks, filter);
    for (const Track& t : tracks) {
        if (t.state == TrackState::Tentative || (filter.only && t.cls != *filter.only)) {
            continue;
        }
        if (t.state == TrackState::Confirmed &&
            std::find(shown.begin(), shown.end(), &t) == shown.end()) {
            continue;  // over the count limit
        }
        const bool lost = t.state == TrackState::Lost;
        const cv::Scalar c = lost ? cv::Scalar(150, 150, 150) : idColor(static_cast<int>(t.id));
        const auto trail = trails.find(t.id);
        if (trail != trails.end() && trail->second.size() > 1) {
            const auto& pts = trail->second;
            for (size_t i = 1; i < pts.size(); ++i) {
                cv::line(bgr, pts[i - 1], pts[i], c, 1, cv::LINE_AA);
            }
        }
        const cv::Rect r(t.box);
        cv::rectangle(bgr, r, c, lost ? 1 : 2, cv::LINE_AA);
        const cv::Point2f ctr = t.center();
        // Velocity arrow: where the fruit will be in 0.1 s.
        cv::arrowedLine(bgr, ctr, ctr + t.velocity * 0.1f, c, 1, cv::LINE_AA, 0, 0.2);
        cv::putText(bgr,
                    cv::format("#%u %s %.0f%%%s", t.id, toString(t.cls), 100.f * t.confidence,
                               lost ? " (lost)" : ""),
                    {r.x, std::max(12, r.y - 5)}, cv::FONT_HERSHEY_SIMPLEX, 0.5, c, 1,
                    cv::LINE_AA);
    }
}

}  // namespace fruitfinder
