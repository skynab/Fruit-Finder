#pragma once

#include <string_view>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/detection/fruit.hpp"

namespace fruitfinder {

/// Create a detector from a `--detector` value:
///
///   none                 no detection (returns nullptr, ok = true)
///   classical            colour + shape rules from @p catalog
///   dnn:MODEL.yaml       neural network described by a model config
///   MODEL.yaml           same as dnn:MODEL.yaml
///   MODEL.onnx           YOLOX model with default settings (640x640, COCO classes)
///   background           moving blobs against a learned background (class unknown)
///   motion:SPEC          fixed camera: SPEC runs only where something moved and its
///                        detections must lie on moving pixels (MotionGatedDetector)
///   tiled:SPEC           small fruit: SPEC runs on full-resolution tiles of the frame plus
///                        once on the whole frame (TiledDetector)
///
/// On failure returns nullptr with ok = false (and logs why).
[[nodiscard]] DetectorPtr makeDetector(std::string_view spec, const FruitCatalog& catalog,
                                       bool& ok);

}  // namespace fruitfinder
