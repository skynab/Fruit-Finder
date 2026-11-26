#include "fruitfinder/io/label_truth.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>
#include <system_error>

#include <opencv2/core.hpp>

#include "fruitfinder/core/log.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

std::string trim(std::string s) {
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> out;
    std::string cell;
    std::istringstream ss(line);
    while (std::getline(ss, cell, ',')) {
        out.push_back(trim(cell));
    }
    if (!line.empty() && line.back() == ',') {
        out.emplace_back();
    }
    return out;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::optional<double> toNumber(const std::string& s) {
    try {
        size_t used = 0;
        const double v = std::stod(s, &used);
        return used == s.size() ? std::optional<double>(v) : std::nullopt;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

GroundTruth makeTruth(int id, const std::string& label, double x, double y, double w, double h,
                      double visible) {
    GroundTruth g;
    g.object_id = id;
    g.label = label;
    g.box = cv::Rect2f(static_cast<float>(x), static_cast<float>(y), static_cast<float>(w),
                       static_cast<float>(h));
    g.center = {g.box.x + g.box.width / 2.f, g.box.y + g.box.height / 2.f};
    g.visible = static_cast<float>(std::clamp(visible, 0.0, 1.0));
    g.visible_box = {};  // unknown: the evaluators use the whole box
    return g;
}

}  // namespace

std::optional<LabelTruth> LabelTruth::load(const fs::path& path_in,
                                           const std::vector<uint64_t>& position_ids) {
    std::error_code ec;
    fs::path path = path_in;
    if (fs::is_directory(path, ec)) {
        for (const fs::path cand : {path / "gt" / "gt.txt", path / "gt.txt"}) {
            if (fs::is_regular_file(cand, ec)) {
                path = cand;
                break;
            }
        }
        if (fs::is_directory(path, ec)) {
            logError("No gt/gt.txt (MOT labels) in " + path_in.string());
            return std::nullopt;
        }
    }
    std::ifstream in(path);
    if (!in) {
        logError("Could not open labels " + path.string());
        return std::nullopt;
    }
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (lines.empty() && line.size() >= 3 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) {
            line.erase(0, 3);  // UTF-8 byte-order mark
        }
        if (!trim(line).empty()) {
            lines.push_back(line);
        }
    }
    if (lines.empty()) {
        logError("No labels in " + path.string());
        return std::nullopt;
    }

    LabelTruth t;
    uint64_t lo = std::numeric_limits<uint64_t>::max();
    uint64_t hi = 0;
    const auto add = [&](uint64_t id, GroundTruth g) {
        t.by_id_[id].push_back(std::move(g));
        lo = std::min(lo, id);
        hi = std::max(hi, id);
        ++t.boxes_;
    };
    // A frame position (0-based) -> frame id.
    const auto idAt = [&](int64_t pos) -> std::optional<uint64_t> {
        if (pos < 0) {
            return std::nullopt;
        }
        if (position_ids.empty()) {
            return static_cast<uint64_t>(pos);
        }
        if (static_cast<size_t>(pos) >= position_ids.size()) {
            return std::nullopt;
        }
        return position_ids[static_cast<size_t>(pos)];
    };

    const std::vector<std::string> first = splitCsv(lines[0]);
    const bool header = std::any_of(first.begin(), first.end(),
                                    [](const std::string& c) { return !toNumber(c).has_value(); });
    if (header) {
        // Fruit-Finder CSV.
        std::map<std::string, size_t> col;
        for (size_t i = 0; i < first.size(); ++i) {
            col[lower(first[i])] = i;
        }
        for (const char* need : {"frame", "label", "x", "y", "w", "h"}) {
            if (!col.count(need)) {
                logError(std::string("Labels CSV needs a '") + need + "' column: " + path.string());
                return std::nullopt;
            }
        }
        const auto get = [&](const std::vector<std::string>& row, const char* name) -> std::string {
            const auto it = col.find(name);
            return it != col.end() && it->second < row.size() ? row[it->second] : std::string();
        };
        for (size_t r = 1; r < lines.size(); ++r) {
            const auto row = splitCsv(lines[r]);
            const auto frame = toNumber(get(row, "frame"));
            const auto x = toNumber(get(row, "x"));
            const auto y = toNumber(get(row, "y"));
            const auto w = toNumber(get(row, "w"));
            const auto h = toNumber(get(row, "h"));
            if (!frame || !x || !y || !w || !h || *frame < 0) {
                logError(cv::format("Bad row %zu in %s", r + 1, path.string().c_str()));
                return std::nullopt;
            }
            const auto id = toNumber(get(row, "object_id"));
            const auto vis = toNumber(get(row, "visible"));
            add(static_cast<uint64_t>(*frame),
                makeTruth(id ? static_cast<int>(*id) : static_cast<int>(r), lower(get(row, "label")),
                          *x, *y, *w, *h, vis ? *vis : 1.0));
        }
        t.what_ = "Fruit-Finder CSV";
    } else {
        // MOT (CVAT "MOT 1.1"): class names from labels.txt beside gt.txt.
        std::vector<std::string> names;
        std::ifstream ln(path.parent_path() / "labels.txt");
        for (std::string line; std::getline(ln, line);) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            names.push_back(lower(trim(line)));
        }
        if (names.empty()) {
            logError("MOT labels need labels.txt (class names, one per line) beside " +
                     path.string());
            return std::nullopt;
        }
        int64_t pos_lo = std::numeric_limits<int64_t>::max();
        int64_t pos_hi = -1;
        size_t outside = 0;
        for (size_t r = 0; r < lines.size(); ++r) {
            const auto row = splitCsv(lines[r]);
            std::vector<double> v;
            for (const auto& c : row) {
                const auto n = toNumber(c);
                if (!n) {
                    break;
                }
                v.push_back(*n);
            }
            if (v.size() < 8) {
                logError(cv::format("Bad MOT row %zu in %s (need frame, id, x, y, w, h, "
                                    "not_ignored, class[, visibility])",
                                    r + 1, path.string().c_str()));
                return std::nullopt;
            }
            const auto pos = static_cast<int64_t>(v[0]) - 1;  // MOT frames start at 1
            const auto cls = static_cast<int>(v[7]);
            if (cls < 1 || cls > static_cast<int>(names.size())) {
                logError(cv::format("MOT row %zu: class %d is not in labels.txt (%zu names)",
                                    r + 1, cls, names.size()));
                return std::nullopt;
            }
            const auto id = idAt(pos);
            if (!id) {
                ++outside;
                continue;
            }
            pos_lo = std::min(pos_lo, pos);
            pos_hi = std::max(pos_hi, pos);
            const double visibility = v.size() > 8 ? v[8] : 1.0;
            const bool counted = v[6] != 0.0;
            add(*id, makeTruth(static_cast<int>(v[1]), names[static_cast<size_t>(cls - 1)], v[2],
                               v[3], v[4], v[5], counted ? visibility : 0.0));
        }
        if (outside > 0) {
            logWarn(cv::format("%zu label rows refer to frames the source does not have", outside));
        }
        if (pos_hi >= 0) {
            // The range is in frames as labelled, which may not be contiguous ids.
            lo = *idAt(pos_lo);
            hi = *idAt(pos_hi);
        }
        t.what_ = "MOT";
    }
    if (t.boxes_ == 0) {
        logError("No usable labels in " + path.string());
        return std::nullopt;
    }
    t.lo_ = lo;
    t.hi_ = hi;
    return t;
}

std::optional<std::vector<GroundTruth>> LabelTruth::at(uint64_t frame_id) const {
    if (frame_id < lo_ || frame_id > hi_) {
        return std::nullopt;
    }
    const auto it = by_id_.find(frame_id);
    return it == by_id_.end() ? std::vector<GroundTruth>{} : it->second;
}

std::string LabelTruth::describe() const {
    return cv::format("%s labels, %zu boxes on %zu frames, frame ids %llu-%llu scored",
                      what_.c_str(), boxes_, by_id_.size(), static_cast<unsigned long long>(lo_),
                      static_cast<unsigned long long>(hi_));
}

}  // namespace fruitfinder
