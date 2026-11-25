# Training a custom fruit detector

The pretrained COCO models know only banana, apple and orange, and only in colour. This
folder trains a **YOLOX** model (Apache-2.0) on all 10 Fruit-Finder classes, in colour
*and* grayscale, then exports it to ONNX for `--detector=dnn:config/models/fruit_yolox_s.yaml`.

Everything here must stay permissively licensed (the product is commercial); see
[../THIRD_PARTY.md](../THIRD_PARTY.md).

**Status:** the data tools are tested, and `smoke_test.py` runs the whole chain (data →
training steps → ONNX → `fruitfinder`) on a CPU. A full training run has not been done
yet; in practice it needs an NVIDIA GPU (CPU training of YOLOX-S would take days).

## 0. Set up and check the chain (any PC, ~15 minutes)

Needs Python 3.10 or newer, git, and the C++ project built first (see the main README).

```sh
python training/setup_env.py              # CPU PyTorch; on a GPU machine: --torch=cu128
training/.venv/Scripts/python training/smoke_test.py    # Windows
training/.venv/bin/python training/smoke_test.py        # Linux / macOS
```

`setup_env.py` creates `training/.venv` with pinned versions of PyTorch,
[requirements.txt](requirements.txt) and YOLOX (a pinned checkout in `training/.yolox`,
put on the environment's path; nothing is compiled). Re-running it is safe.

`smoke_test.py` generates 240 synthetic images, merges them with `merge_coco.py`, trains
30 steps with YOLOX's model, data loader and loss, exports ONNX with `export_onnx.py`,
and runs `fruitfinder --detector=dnn:... --eval` on it. About a minute on the dev PC
(4 cores, no GPU). The model learns nothing in 30 steps (it detects nothing); the test
proves that the data format, the experiment files, the class order and the ONNX format
fit together. `--model s` checks the YOLOX-S files instead of YOLOX-Tiny. On a GPU machine
add `--gpu` to use YOLOX's real trainer for one epoch instead (YOLOX's trainer only runs
on CUDA; this mode has not been tried yet). Output goes to `data/smoke/`.

On Windows, if long paths are off (the default) and the repository sits in a deep folder,
PyTorch's install fails on a path over 260 characters; `setup_env.py` checks this first
and says what to do (a shorter `--venv` folder, or enabling long paths).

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

## 2. Train (needs an NVIDIA GPU)

With the environment from step 0 (`--torch=cu128` or the CUDA build matching your driver),
from the YOLOX checkout:

```sh
cd training/.yolox
# optional: start from the COCO-pretrained weights (Apache-2.0)
curl -L -O https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth

export FRUIT_DATA=/path/to/Fruit-Finder/data/fruit_all          # PowerShell: $env:FRUIT_DATA=...
../.venv/bin/python tools/train.py -f ../exps/fruit_yolox_s.py -d 1 -b 16 --fp16 -c yolox_s.pth
```

(On Windows the environment's Python is `..\.venv\Scripts\python`.)

`fruit_yolox_tiny.py` is the faster 416×416 variant (≈ YOLOX-Nano speed class, better
accuracy).

## 3. Export to ONNX and use it

From the repository root:

```sh
training/.venv/bin/python training/export_onnx.py --exp training/exps/fruit_yolox_s.py \
    --ckpt training/.yolox/YOLOX_outputs/fruit_yolox_s/best_ckpt.pth --out models/fruit_yolox_s.onnx
```

Use this script, not YOLOX's `tools/export_onnx.py`: that one calls a PyTorch function
that recent versions removed (and still reports success). Ours writes the same format:
raw grid outputs that Fruit-Finder decodes itself (`outputs_decoded: 0`), one
self-contained file, opset 11. Then:

```powershell
.\build\msvc-release\fruitfinder.exe --detector=dnn:config/models/fruit_yolox_s.yaml --source=webcam:0
.\build\msvc-release\fruitfinder.exe --detector=dnn:config/models/fruit_yolox_s.yaml --source=synthetic:config/scenes/fruit_mix.yaml --eval
```

The class order in `config/models/fruit_yolox_*.yaml` must match the training classes
(banana, apple, orange, lemon, grape, blueberry, strawberry, pineapple, watermelon, pear).
