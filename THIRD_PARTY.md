# Third-party components

Fruit-Finder is intended for use in commercial, closed-source products, so every
component must be permissively licensed. Check this list before adding anything new.
This is an engineering inventory, not legal advice.

| Component | Used for | License | Ships with the app? |
|---|---|---|---|
| [OpenCV](https://opencv.org) 4.x | images, video, DNN inference, GUI | Apache-2.0 | yes (DLLs / static) |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) pretrained ONNX models | COCO detector (banana, apple, orange) | Apache-2.0 | yes, if a DNN detector is used |
| [GoogleTest](https://github.com/google/googletest) | unit tests | BSD-3-Clause | no (tests only) |
| [vcpkg](https://github.com/microsoft/vcpkg) | dependency builds | MIT | no (build tool) |

OpenCV pulls in further libraries (libjpeg-turbo, libpng, zlib, protobuf, …). vcpkg
collects each one's license text in `build/<preset>/vcpkg_installed/<triplet>/share/<port>/copyright`;
include those files when distributing a build. On Linux, the distro's OpenCV package
lists its dependencies' licenses in `/usr/share/doc/<package>/copyright`.

## Items for legal review

- **Training data behind pretrained weights.** The YOLOX weights were trained on COCO.
  COCO annotations are CC BY 4.0; the images come from Flickr under various licenses.
  Weights trained on COCO are widely used commercially, but this has not been settled
  case by case.
- **OptiTrack Camera SDK** (planned): proprietary; check its redistribution terms.

## Explicitly excluded

- **Ultralytics YOLO (v5, v8, 11, …) code and weights**: AGPL-3.0 (or paid enterprise
  license). Not compatible with closed-source distribution without a commercial license.
