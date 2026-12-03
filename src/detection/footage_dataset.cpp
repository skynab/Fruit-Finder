#include "fruitfinder/detection/footage_dataset.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/core.hpp>

#include "fruitfinder/core/log.hpp"
#include "fruitfinder/detection/coco_writer.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

/// Labelled frames the source holds (positions whose id is in the labelled range).
int64_t labelledFrameCount(const IFrameSource& source, const LabelTruth& labels,
                           const std::vector<uint64_t>& position_ids) {
    const uint64_t lo = labels.firstId();
    const uint64_t hi = labels.lastId();
    if (!position_ids.empty()) {
        return std::count_if(position_ids.begin(), position_ids.end(),
                             [&](uint64_t id) { return id >= lo && id <= hi; });
    }
    uint64_t last = hi;  // id == position
    if (source.frameCount() > 0) {
        last = std::min(last, static_cast<uint64_t>(source.frameCount() - 1));
    }
    return last >= lo ? static_cast<int64_t>(last - lo + 1) : 0;
}

}  // namespace

std::optional<FootageDatasetStats> writeFootageDataset(IFrameSource& source, const LabelTruth& labels,
                                                       const std::vector<uint64_t>& position_ids,
                                                       const fs::path& out,
                                                       const FootageDatasetOptions& opts) {
    if (opts.every < 1) {
        logError("every must be >= 1");
        return std::nullopt;
    }
    CocoWriter writer;
    if (!writer.open(out, "Fruit-Finder labelled footage: " + source.describe())) {
        return std::nullopt;
    }

    // Kept frames are labelled frames 0, every, 2 * every, ...; the last n_val of them go to val.
    const int64_t n_labelled = labelledFrameCount(source, labels, position_ids);
    const int64_t n_kept = (n_labelled + opts.every - 1) / opts.every;
    const auto n_val = static_cast<int64_t>(
        std::lround(static_cast<double>(n_kept) * std::clamp(opts.val_fraction, 0.0, 1.0)));
    logInfo(cv::format("%lld labelled frames, keeping %lld (every %d), %lld for val",
                       static_cast<long long>(n_labelled), static_cast<long long>(n_kept),
                       opts.every, static_cast<long long>(n_val)));

    FootageDatasetStats stats;
    int64_t labelled_index = 0;  // labelled frames seen so far
    int64_t kept_index = 0;      // frames considered for the dataset so far
    int image_id = 0;
    Frame frame;
    cv::Mat image;
    while (source.read(frame)) {
        if (frame.id > labels.lastId()) {
            break;
        }
        const auto truth = labels.at(frame.id);
        if (!truth) {
            continue;  // before the labelled range
        }
        if (labelled_index++ % opts.every != 0) {
            continue;
        }
        const bool val = kept_index++ >= n_kept - n_val;

        if (opts.mono) {
            convertImage(frame.image, PixelFormat::Mono8, image);
        } else {
            image = frame.image;
        }
        const cv::Rect2f bounds(0.f, 0.f, static_cast<float>(image.cols),
                                static_cast<float>(image.rows));
        LabelledBoxes boxes;
        for (const auto& g : *truth) {
            const auto cls = parseFruitClass(g.label);
            const cv::Rect2f b = g.box & bounds;
            if (!cls || *cls == FruitClass::Unknown || b.width < 2.f || b.height < 2.f) {
                ++stats.skipped_boxes;
                continue;
            }
            boxes.emplace_back(*cls, b);
        }
        if (boxes.empty() && !opts.keep_empty) {
            continue;
        }

        const std::string name = cv::format("%s%08llu.png", opts.name_prefix.c_str(),
                                            static_cast<unsigned long long>(frame.id));
        ++image_id;
        if (!writer.add(val, image_id, name, image, boxes)) {
            return std::nullopt;
        }
        if (image_id <= opts.preview) {
            writer.writePreview(name, image, boxes);
        }
        for (const auto& b : boxes) {
            ++stats.objects;
            ++stats.per_class[static_cast<size_t>(b.first)];
        }
        stats.empty_images += boxes.empty() ? 1 : 0;
        (val ? stats.val_images : stats.train_images)++;
        if (image_id % 200 == 0) {
            logInfo(cv::format("  %d images", image_id));
        }
    }
    if (image_id == 0) {
        logError("No labelled frame of the labels was found in " + source.describe() +
                 " (do the labels belong to this footage?)");
        return std::nullopt;
    }
    if (!writer.finish()) {
        return std::nullopt;
    }

    cv::FileStorage fsw((out / "dataset.yaml").string(), cv::FileStorage::WRITE);
    fsw << "generator" << "fruitfinder_dataset --footage";
    fsw << "source" << source.describe() << "labels" << labels.describe();
    fsw << "every" << opts.every << "val_fraction" << opts.val_fraction
        << "mono" << static_cast<int>(opts.mono) << "keep_empty" << static_cast<int>(opts.keep_empty);
    fsw << "train_images" << stats.train_images << "val_images" << stats.val_images
        << "empty_images" << stats.empty_images << "objects" << stats.objects
        << "skipped_boxes" << stats.skipped_boxes;
    fsw << "class_names" << "[";
    for (int c = 0; c < kFruitClassCount; ++c) {
        fsw << toString(static_cast<FruitClass>(c));
    }
    fsw << "]";
    fsw << "objects_per_class" << "{";
    for (int c = 0; c < kFruitClassCount; ++c) {
        fsw << toString(static_cast<FruitClass>(c)) << stats.per_class[static_cast<size_t>(c)];
    }
    fsw << "}";
    return stats;
}

}  // namespace fruitfinder
