// fruitfinder_dataset: generate a domain-randomised synthetic fruit dataset in COCO 2017
// layout (train2017/, val2017/, annotations/instances_*.json) for training a detector, or
// turn hand-labelled footage (e.g. grayscale frames from an OptiTrack camera) into one.
//
//   fruitfinder_dataset --out=data/fruit_synth --count=5000
//   fruitfinder_dataset --out=data/fruit_synth_mono --count=5000 --mono=1.0
//   fruitfinder_dataset --out=data/fruit_paste --count=5000 --cutouts=data/cutouts \
//                       --backgrounds=data/backgrounds        # real fruit, real scenes
//   fruitfinder_dataset --footage=replay:recordings/ot1 --truth=labels/ot1 \
//                       --out=data/ot1 --every=4               # labelled camera frames

#include <array>
#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/detection/footage_dataset.hpp"
#include "fruitfinder/detection/synthetic_dataset.hpp"
#include "fruitfinder/io/label_truth.hpp"
#include "fruitfinder/sources/replay_source.hpp"
#include "fruitfinder/sources/source_factory.hpp"

using namespace fruitfinder;

namespace {

void logClassCounts(const std::array<int, kFruitClassCount>& per_class) {
    for (int c = 0; c < kFruitClassCount; ++c) {
        logInfo(cv::format("  %-11s %6d", toString(static_cast<FruitClass>(c)),
                           per_class[static_cast<size_t>(c)]));
    }
}

/// --footage mode: labelled frames of a recording, video or image folder -> COCO.
int makeFootageDataset(const std::string& spec_text, const std::string& truth_path,
                       const std::string& out, const FootageDatasetOptions& o) {
    const auto spec = parseSourceSpec(spec_text);
    if (!spec) {
        logError("Unknown footage source: " + spec_text);
        return 2;
    }
    auto source = makeSource(*spec, SourceOptions{});
    if (!source || !source->open()) {
        logError("Could not open footage " + spec_text);
        return 1;
    }
    if (source->isLive()) {
        logError("--footage needs recorded footage (replay:DIR, video:PATH or images:DIR), not a live source");
        return 2;
    }
    const auto* replay = dynamic_cast<const ReplaySource*>(source.get());
    const std::vector<uint64_t> ids = replay ? replay->frameIds() : std::vector<uint64_t>{};
    const auto labels = LabelTruth::load(truth_path, ids);
    if (!labels) {
        return 1;
    }
    logInfo("Footage: " + source->describe());
    logInfo("Labels: " + labels->describe());
    const int64_t t0 = nowNs();
    const auto stats = writeFootageDataset(*source, *labels, ids, out, o);
    if (!stats) {
        return 1;
    }
    logInfo(cv::format("Done in %.1f s: %d train + %d val images (%d without fruit), %d labelled "
                       "fruit, %d other labels skipped, into %s",
                       nsToSeconds(nowNs() - t0), stats->train_images, stats->val_images,
                       stats->empty_images, stats->objects, stats->skipped_boxes, out.c_str()));
    logClassCounts(stats->per_class);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);
    const char* keys =
        "{help h ? |                   | show this help}"
        "{out o    |                   | output folder (default data/fruit_synth; --footage: required)}"
        "{count n  | 2000              | number of images}"
        "{val      |                   | fraction of images in the validation split (default 0.1; --footage: 0, the end of the clip)}"
        "{width    | 640               | image width}"
        "{height   | 640               | image height}"
        "{mono     |                   | fraction of grayscale images (OptiTrack-like, default 0.5); --footage: 1 = convert colour frames to grey}"
        "{min_fruit| 1                 | fewest fruit per image}"
        "{max_fruit| 12                | most fruit per image}"
        "{clutter  | 0.7               | probability of background clutter}"
        "{blur     | 0.3               | probability of motion blur}"
        "{seed     | 1                 | random seed (same seed = same dataset)}"
        "{preview  | 0                 | also save the first N images with label boxes drawn}"
        "{cutouts  |                   | folder of photo cutouts (<class>/*.png, training/make_cutouts.py)}"
        "{cutout_prob | 1.0            | share of fruit pasted from cutouts when their class has some}"
        "{backgrounds |                | folder of background photos, e.g. frames of the empty scene}"
        "{background_prob | 1.0        | share of images on a background photo}"
        "{footage  |                   | labelled footage instead of synthetic images: replay:DIR, video:PATH or images:DIR (needs --truth)}"
        "{truth    |                   | --footage labels: CVAT MOT 1.1 export (gt.txt + labels.txt, or its folder) or a ground-truth CSV}"
        "{every    | 1                 | --footage: keep every Nth labelled frame}"
        "{prefix   |                   | --footage: prefix for the image file names (e.g. the clip name)}"
        "{keep_empty | 1               | --footage: 1 = keep labelled frames without fruit (scene backgrounds)}";
    cv::CommandLineParser args(argc, argv, keys);
    args.about("Fruit-Finder dataset generator (COCO format): synthetic images, or labelled footage");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    std::string out = args.get<std::string>("out");
    if (args.has("footage")) {
        FootageDatasetOptions f;
        f.every = args.get<int>("every");
        f.val_fraction = args.has("val") ? args.get<double>("val") : 0.0;
        const double mono = args.has("mono") ? args.get<double>("mono") : 0.0;
        f.mono = mono != 0.0;
        f.keep_empty = args.get<int>("keep_empty") != 0;
        f.preview = args.get<int>("preview");
        f.name_prefix = args.get<std::string>("prefix");
        const std::string footage = args.get<std::string>("footage");
        const std::string truth = args.get<std::string>("truth");
        if (!args.check()) {
            args.printErrors();
            return 2;
        }
        if (out.empty() || truth.empty() || f.every < 1 || f.val_fraction < 0.0 || f.val_fraction > 1.0 ||
            (mono != 0.0 && mono != 1.0)) {
            logError("--footage needs --out=DIR, --truth=LABELS, every >= 1, 0 <= val <= 1 and mono 0 or 1");
            return 2;
        }
        return makeFootageDataset(footage, truth, out, f);
    }

    if (out.empty()) {
        out = "data/fruit_synth";
    }
    DatasetOptions o;
    o.count = args.get<int>("count");
    o.val_fraction = args.has("val") ? args.get<double>("val") : 0.1;
    o.size = {args.get<int>("width"), args.get<int>("height")};
    o.mono_fraction = args.has("mono") ? args.get<double>("mono") : 0.5;
    o.min_fruit = args.get<int>("min_fruit");
    o.max_fruit = args.get<int>("max_fruit");
    o.clutter = args.get<double>("clutter");
    o.blur = args.get<double>("blur");
    o.seed = static_cast<uint64_t>(args.get<int>("seed"));
    o.preview = args.get<int>("preview");
    o.cutouts = args.get<std::string>("cutouts");
    o.cutout_prob = args.get<double>("cutout_prob");
    o.backgrounds = args.get<std::string>("backgrounds");
    o.background_prob = args.get<double>("background_prob");
    if (!args.check()) {
        args.printErrors();
        return 2;
    }
    if (o.count <= 0 || o.size.width < 64 || o.size.height < 64 || o.min_fruit < 0 ||
        o.max_fruit < o.min_fruit) {
        logError("Invalid options (count > 0, size >= 64, 0 <= min_fruit <= max_fruit)");
        return 2;
    }

    logInfo(cv::format("Generating %d images (%dx%d, %.0f%% grayscale) into %s", o.count,
                       o.size.width, o.size.height, o.mono_fraction * 100.0, out.c_str()));
    const int64_t t0 = nowNs();
    const auto stats = generateSyntheticDataset(out, o);
    if (!stats) {
        return 1;
    }
    logInfo(cv::format("Done in %.1f s: %d train + %d val images, %d labelled fruit",
                       nsToSeconds(nowNs() - t0), stats->train_images, stats->val_images,
                       stats->objects));
    logClassCounts(stats->per_class);
    return 0;
}
