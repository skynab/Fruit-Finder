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
| [PyTorch](https://pytorch.org) | training only (`training/`) | BSD-3-Clause | no |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) code | training only | Apache-2.0 | no (the exported ONNX weights ship) |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) pretrained PyTorch weights (`yolox_s.pth`, `yolox_tiny.pth`) | starting point for training (`-c` / `train_cpu.py --init`) | Apache-2.0 | as part of the trained weights derived from them |
| Python packages in [training/requirements.txt](training/requirements.txt): NumPy, opencv-python-headless, loguru, tqdm, tabulate, psutil, thop, TensorBoard, pycocotools, ONNX | training only | BSD / MIT / Apache-2.0 (tqdm: MIT + MPL-2.0) | no |

OpenCV pulls in further libraries (libjpeg-turbo, libpng, zlib, protobuf, …). vcpkg
collects each one's license text in `build/<preset>/vcpkg_installed/<triplet>/share/<port>/copyright`;
include those files when distributing a build. On Linux, the distro's OpenCV package
lists its dependencies' licenses in `/usr/share/doc/<package>/copyright`.

## Items for legal review

- **Training data behind pretrained weights.** The YOLOX weights were trained on COCO.
  COCO annotations are CC BY 4.0; the images come from Flickr under various licenses.
  Weights trained on COCO are widely used commercially, but this has not been settled
  case by case.
- **OptiTrack Camera SDK**: proprietary; check its redistribution terms before shipping a
  build with `FRUIT_WITH_OPTITRACK=ON`.
- **Open Images** (if used for training): annotations CC BY 4.0, images listed as
  CC BY 2.0 — attribution requirements; review before shipping weights trained on it.
  `training/get_openimages.py` keeps each image's author, license and source page in
  `attribution.csv`. (It replaces FiftyOne, which bundles a MongoDB server that is not
  permissively licensed.)
- **Synthetic data** from `fruitfinder_dataset` is generated in-house (no third-party
  content), except fruit pasted from photo cutouts (`--cutouts`): each cutout keeps the
  license of the photo it was cut from. `training/make_cutouts.py` records the source
  image, author, license and source page of every cutout in `cutouts.csv` (outlines from
  Open Images' segmentation masks, CC BY 4.0, or OpenCV's GrabCut).

## Explicitly excluded

- **Ultralytics YOLO (v5, v8, 11, …) code and weights**: AGPL-3.0 (or paid enterprise
  license). Not compatible with closed-source distribution without a commercial license.
