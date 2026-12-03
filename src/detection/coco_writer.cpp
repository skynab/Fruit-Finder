#include "fruitfinder/detection/coco_writer.hpp"

#include <algorithm>
#include <fstream>
#include <system_error>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/log.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

std::string jsonEscape(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') out += '\\';
        out += ch;
    }
    return out;
}

}  // namespace

bool CocoWriter::open(const fs::path& out, std::string description) {
    out_ = out;
    description_ = std::move(description);
    std::error_code ec;
    for (const char* sub : {"train2017", "val2017", "annotations"}) {
        fs::create_directories(out / sub, ec);
        if (ec) {
            logError("Could not create " + (out / sub).string() + ": " + ec.message());
            return false;
        }
    }
    return true;
}

bool CocoWriter::add(bool val, int image_id, const std::string& file_name, const cv::Mat& image,
                     const LabelledBoxes& boxes, const std::vector<int>& imwrite_params) {
    const fs::path file = out_ / (val ? "val2017" : "train2017") / file_name;
    if (!cv::imwrite(file.string(), image, imwrite_params)) {
        logError("Could not write " + file.string());
        return false;
    }
    Split& sp = splits_[val ? 1 : 0];
    sp.images << (sp.first_image ? "" : ",\n") << "    {\"id\": " << image_id << ", \"file_name\": \""
              << jsonEscape(file_name) << "\", \"width\": " << image.cols << ", \"height\": " << image.rows
              << "}";
    sp.first_image = false;
    for (const auto& [cls, b] : boxes) {
        sp.annotations << (sp.first_ann ? "" : ",\n") << "    {\"id\": " << sp.ann_id++
                       << ", \"image_id\": " << image_id
                       << ", \"category_id\": " << static_cast<int>(cls) + 1
                       << cv::format(", \"bbox\": [%.2f, %.2f, %.2f, %.2f], \"area\": %.2f", b.x,
                                     b.y, b.width, b.height, b.area())
                       << ", \"iscrowd\": 0}";
        sp.first_ann = false;
    }
    return true;
}

void CocoWriter::writePreview(const std::string& file_name, const cv::Mat& image,
                              const LabelledBoxes& boxes,
                              const std::vector<int>& imwrite_params) const {
    cv::Mat vis;
    if (image.channels() == 1) {
        cv::cvtColor(image, vis, cv::COLOR_GRAY2BGR);
    } else {
        vis = image.clone();
    }
    for (const auto& [cls, b] : boxes) {
        cv::rectangle(vis, cv::Rect(b), fruitColor(cls), 1, cv::LINE_AA);
        cv::putText(vis, toString(cls), {static_cast<int>(b.x), std::max(10, static_cast<int>(b.y) - 3)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, fruitColor(cls), 1, cv::LINE_AA);
    }
    std::error_code ec;
    fs::create_directories(out_ / "preview", ec);
    cv::imwrite((out_ / "preview" / file_name).string(), vis, imwrite_params);
}

bool CocoWriter::finish() {
    std::ostringstream categories;
    for (int c = 0; c < kFruitClassCount; ++c) {
        categories << (c ? ",\n" : "") << "    {\"id\": " << c + 1 << ", \"name\": \""
                   << jsonEscape(toString(static_cast<FruitClass>(c)))
                   << "\", \"supercategory\": \"fruit\"}";
    }
    const char* ann_names[2] = {"instances_train2017.json", "instances_val2017.json"};
    for (int k = 0; k < 2; ++k) {
        std::ofstream js(out_ / "annotations" / ann_names[k], std::ios::out | std::ios::trunc);
        if (!js) {
            logError("Could not write annotations");
            return false;
        }
        js << "{\n  \"info\": {\"description\": \"" << jsonEscape(description_)
           << "\", \"version\": \"1\"},\n  \"licenses\": [],\n  \"images\": [\n"
           << splits_[k].images.str() << "\n  ],\n  \"annotations\": [\n"
           << splits_[k].annotations.str() << "\n  ],\n  \"categories\": [\n" << categories.str()
           << "\n  ]\n}\n";
        if (!js) {
            logError("Could not write annotations");
            return false;
        }
    }
    return true;
}

}  // namespace fruitfinder
