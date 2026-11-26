// fruitfinder_dataset: generate a domain-randomised synthetic fruit dataset in COCO 2017
// layout (train2017/, val2017/, annotations/instances_*.json) for training a detector.
//
//   fruitfinder_dataset --out=data/fruit_synth --count=5000
//   fruitfinder_dataset --out=data/fruit_synth_mono --count=5000 --mono=1.0
//   fruitfinder_dataset --out=data/fruit_paste --count=5000 --cutouts=data/cutouts \
//                       --backgrounds=data/backgrounds        # real fruit, real scenes

#include <cstdio>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/detection/synthetic_dataset.hpp"

using namespace fruitfinder;

int main(int argc, char** argv) {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);
    const char* keys =
        "{help h ? |                   | show this help}"
        "{out o    | data/fruit_synth  | output folder}"
        "{count n  | 2000              | number of images}"
        "{val      | 0.1               | fraction of images in the validation split}"
        "{width    | 640               | image width}"
        "{height   | 640               | image height}"
        "{mono     | 0.5               | fraction of grayscale images (OptiTrack-like)}"
        "{min_fruit| 1                 | fewest fruit per image}"
        "{max_fruit| 12                | most fruit per image}"
        "{clutter  | 0.7               | probability of background clutter}"
        "{blur     | 0.3               | probability of motion blur}"
        "{seed     | 1                 | random seed (same seed = same dataset)}"
        "{preview  | 0                 | also save the first N images with label boxes drawn}"
        "{cutouts  |                   | folder of photo cutouts (<class>/*.png, training/make_cutouts.py)}"
        "{cutout_prob | 1.0            | share of fruit pasted from cutouts when their class has some}"
        "{backgrounds |                | folder of background photos, e.g. frames of the empty scene}"
        "{background_prob | 1.0        | share of images on a background photo}";
    cv::CommandLineParser args(argc, argv, keys);
    args.about("Fruit-Finder synthetic dataset generator (COCO format)");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    DatasetOptions o;
    o.count = args.get<int>("count");
    o.val_fraction = args.get<double>("val");
    o.size = {args.get<int>("width"), args.get<int>("height")};
    o.mono_fraction = args.get<double>("mono");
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
    const std::string out = args.get<std::string>("out");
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
    for (int c = 0; c < kFruitClassCount; ++c) {
        logInfo(cv::format("  %-11s %6d", toString(static_cast<FruitClass>(c)),
                           stats->per_class[static_cast<size_t>(c)]));
    }
    return 0;
}
