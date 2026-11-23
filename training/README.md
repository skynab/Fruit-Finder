# Training a custom fruit detector

The pretrained COCO models know only banana, apple and orange, and only in colour. This
folder trains a **YOLOX** model (Apache-2.0) on all 10 Fruit-Finder classes, in colour
*and* grayscale, then exports it to ONNX for `--detector=dnn:config/models/fruit_yolox_s.yaml`.

Everything here must stay permissively licensed (the product is commercial); see
[../THIRD_PARTY.md](../THIRD_PARTY.md).

**Status:** the data tools are tested. The training recipe itself (`exps/*.py`, the YOLOX
commands below) has not been run yet; training needs a CUDA GPU in practice (CPU training
of YOLOX-S would take days).

## 1. Data

Mix three kinds of data. Real images matter most; synthetic data adds volume, rare poses
and grayscale.

| Source | How | License notes |
|---|---|---|
| **Synthetic** | `fruitfinder_dataset --out=data/fruit_synth --count=20000 --preview=20` | generated here; no restrictions |
| **Open Images V7** (real photos; banana, apple, orange, lemon, grape, strawberry, pineapple, watermelon, pear — check whether blueberry exists) | e.g. FiftyOne (Apache-2.0): `foz.load_zoo_dataset("open-images-v7", split="train", label_types=["detections"], classes=[...])`, then export as COCO | annotations CC BY 4.0; images listed by Google as CC BY 2.0 — attribution needed; legal review before shipping weights |
| **Your own footage** (most important) | record with `fruitfinder --record=...`, extract frames, label in CVAT or Label Studio, export COCO | yours |

For the OptiTrack path, label real **grayscale** frames from the actual cameras and
lighting; even a few hundred help more than thousands of synthetic images.

Merge everything into one COCO 2017-layout folder (category names are mapped to the 10
classes; anything else is dropped):

```sh
python training/merge_coco.py data/fruit_all \
  --train data/fruit_synth/annotations/instances_train2017.json:data/fruit_synth/train2017 \
  --train data/openimages/labels.json:data/openimages/data \
  --val   data/my_footage/annotations/instances_val2017.json:data/my_footage/val2017 \
  --link
```

Validate on **real** images from the target setup, never only on synthetic ones.

## 2. Train (needs PyTorch + YOLOX)

```sh
git clone https://github.com/Megvii-BaseDetection/YOLOX
cd YOLOX
pip install torch torchvision        # pick the CUDA build for your GPU, see pytorch.org
pip install -v -e .
# optional: start from the COCO-pretrained weights (Apache-2.0)
curl -L -O https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth

export FRUIT_DATA=/path/to/Fruit-Finder/data/fruit_all          # PowerShell: $env:FRUIT_DATA=...
python tools/train.py -f /path/to/Fruit-Finder/training/exps/fruit_yolox_s.py -d 1 -b 16 --fp16 -c yolox_s.pth
```

`fruit_yolox_tiny.py` is the faster 416×416 variant (≈ YOLOX-Nano speed class, better
accuracy).

## 3. Export to ONNX and use it

```sh
python tools/export_onnx.py -f /path/to/Fruit-Finder/training/exps/fruit_yolox_s.py \
       -c YOLOX_outputs/fruit_yolox_s/best_ckpt.pth --output-name fruit_yolox_s.onnx
cp fruit_yolox_s.onnx /path/to/Fruit-Finder/models/
```

Keep the default export (no `--decode_in_inference`): Fruit-Finder decodes the raw grid
outputs itself (`outputs_decoded: 0`). Then:

```powershell
.\build\msvc-release\fruitfinder.exe --detector=dnn:config/models/fruit_yolox_s.yaml --source=webcam:0
.\build\msvc-release\fruitfinder.exe --detector=dnn:config/models/fruit_yolox_s.yaml --source=synthetic:config/scenes/fruit_mix.yaml --eval
```

The class order in `config/models/fruit_yolox_*.yaml` must match the training classes
(banana, apple, orange, lemon, grape, blueberry, strawberry, pineapple, watermelon, pear).
