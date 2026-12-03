#pragma once

#include <filesystem>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/fruit.hpp"

namespace fruitfinder {

/// Fruit boxes of one training image, in pixels of that image.
using LabelledBoxes = std::vector<std::pair<FruitClass, cv::Rect2f>>;

/// Writes a detection dataset in COCO 2017 layout, which YOLOX (and most detection
/// frameworks, and training/merge_coco.py) read directly:
///
///   <out>/train2017/…   <out>/val2017/…
///   <out>/annotations/instances_train2017.json, instances_val2017.json
///
/// Category ids 1..10 follow FruitClass order (banana, apple, orange, lemon, grape,
/// blueberry, strawberry, pineapple, watermelon, pear). Both annotation files are always
/// written, so an empty split is a valid (empty) COCO file.
class CocoWriter {
public:
    /// Creates the folders. @p description goes into each file's "info".
    bool open(const std::filesystem::path& out, std::string description);

    /// Saves @p image as <split>/<file_name> (Mono8 or BGR8; the extension picks the codec)
    /// and records its boxes. @p image_id must be unique across both splits.
    bool add(bool val, int image_id, const std::string& file_name, const cv::Mat& image,
             const LabelledBoxes& boxes, const std::vector<int>& imwrite_params = {});

    /// Saves a copy of @p image with the boxes and class names drawn, as
    /// <out>/preview/<file_name>, to check labels by eye.
    void writePreview(const std::string& file_name, const cv::Mat& image,
                      const LabelledBoxes& boxes,
                      const std::vector<int>& imwrite_params = {}) const;

    /// Writes the annotation files. Returns false if they could not be written.
    bool finish();

private:
    struct Split {
        std::ostringstream images, annotations;
        bool first_image = true, first_ann = true;
        int ann_id = 1;
    };

    std::filesystem::path out_;
    std::string description_;
    Split splits_[2];  // 0 = train, 1 = val
};

}  // namespace fruitfinder
