# Training a custom fruit detector

The pretrained COCO models know only banana, apple and orange, and only in colour. This
folder trains a **YOLOX** model (Apache-2.0) on all 10 Fruit-Finder classes, in colour
*and* grayscale, then exports it to ONNX for `--detector=dnn:config/models/fruit_yolox_s.yaml`.

Everything here must stay permissively licensed (the product is commercial); see
[../THIRD_PARTY.md](../THIRD_PARTY.md).

**Status:** the data tools are tested, and `smoke_test.py` runs the whole chain (data →
training steps → ONNX → `fruitfinder`) on a CPU. A short CPU run on real Open Images
photos (`train_cpu.py`, below) reached mAP 0.41 / AP50 0.57 on held-out photos in 90
minutes, and an overnight continuation 0.49 / 0.63; that model is `tools\run.cmd`'s default
detector where it has been exported. A full training run has not been done yet; in practice it needs an NVIDIA GPU
(CPU training of YOLOX-S to convergence would take days).

## 0. Set up and check the chain (any PC, ~15 minutes)

Needs Python 3.10 or newer, git, and the C++ project built first (see the main README).

```sh
python training/setup_env.py              # CPU PyTorch; on a GPU machine: --torch=cu128
training/.venv/Scripts/python training/smoke_test.py    # Windows
training/.venv/bin/python training/smoke_test.py        # Linux / macOS
```

`setup_env.py` creates `training/.venv` with PyTorch (capped below the next untested
version), [requirements.txt](requirements.txt) and YOLOX (a pinned checkout in `training/.yolox`,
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
| **Cut and paste** (real fruit in synthetic scenes) | `make_cutouts.py`, then `fruitfinder_dataset --cutouts=...`, below | cutouts keep their photo's license (Open Images: as above; attribution in `cutouts.csv`) |
| **Open Images V7** (real photos of 9 classes; no blueberry) | `get_openimages.py`, below | annotations CC BY 4.0; images listed by Google as CC BY 2.0 — attribution needed (kept in `attribution.csv`); legal review before shipping weights |
| **Your own footage** (most important) | record with `fruitfinder --record=...`, label in CVAT, then `fruitfinder_dataset --footage=... --truth=...`, below | yours |

For the OptiTrack path, label real **grayscale** frames from the actual cameras and
lighting; even a few hundred help more than thousands of synthetic images. A model trained
on colour does not carry over: on the Open Images test photos converted to grey, the
CPU-trained YOLOX-Tiny drops from mAP 0.41 to 0.20, and orange, strawberry and watermelon
fall to AP50 ≈ 0.04 (details in [PLAN.md](../PLAN.md), Phase 4 status).

### Your own footage (grayscale camera frames)

The same hand labels that score a recording (`fruitfinder --truth`, main README, *Scoring
real footage*) turn it into training data, so one labelling pass serves both:

```sh
# 1. Record the real scene with the real camera (OptiTrack: 8-bit grey).
fruitfinder --source=optitrack --record=recordings/ot1
# 2. Export PNG frames, label them in CVAT as rectangle tracks, export MOT 1.1 and unzip
#    to labels/ot1 (main README, "Scoring real footage", steps 2-4).
# 3. Labelled frames -> COCO, every 4th frame, the last 20 % of the clip as val:
fruitfinder_dataset --footage=replay:recordings/ot1 --truth=labels/ot1 \
    --out=data/footage/ot1 --every=4 --val=0.2 --prefix=ot1_ --preview=20
```

`--footage` takes a recording (`replay:DIR`, raw or PNG), a video file (`video:PATH`) or an
image folder (`images:DIR`); `--truth` takes a CVAT *MOT 1.1* export or a ground-truth CSV,
exactly as `fruitfinder --truth` does. Only frames in the labelled range are written, as
lossless PNG; grey frames stay one-channel (YOLOX reads them as three equal channels, as
`DnnDetector` feeds Mono8 frames). Then merge it like any other set (`merge_coco.py`, below).

- **`--every=N`** keeps every Nth labelled frame. At 240-500 fps neighbouring frames are
  near copies; a few hundred varied frames help more than thousands of similar ones.
- **`--val=F`** puts the last share F of the kept frames into `val2017` as one block (default
  0: all train). A random split would put near copies on both sides and flatter the score.
  Better still, label a separate clip (another day, other fruit positions) and use it only
  as `--val` in `merge_coco.py`.
- **Occluded boxes are kept** as normal boxes: the fruit is there, and leaving it out would
  teach the model that it is background. Mark a fruit as *outside* in CVAT when it is fully
  hidden. Labels that are not fruit names (a hand) are dropped.
- **Frames without fruit** in the labelled range are kept as images with no boxes: the real
  scene as negative examples. `--keep_empty=0` drops them.
- **`--mono=1`** converts colour footage (a webcam) to 8-bit grey, e.g. to make a grey val
  set; for training, colour frames are fine as they are, since the experiments turn half of
  all images grey anyway (*Grayscale*, below).
- `--prefix` names the files (e.g. after the clip); `--preview=N` saves the first N images
  with their boxes drawn, to check that labels and frames line up.

### Open Images

```sh
training/.venv/Scripts/python training/get_openimages.py --split train --per-class 1500   # Windows
training/.venv/bin/python training/get_openimages.py --split train --per-class 1500       # Linux / macOS
training/.venv/bin/python training/get_openimages.py --split test --per-class 300
```

It streams Open Images' own CSV files (nothing large is stored), picks images per class,
downloads them from the official public bucket shrunk to 1024 px, and writes
`data/openimages/<split>/{images/, labels.json, attribution.csv}`. `--count-only` reports
what is available without downloading. Streaming the train lists (about 5.5 GB) takes a
few minutes; the downloads themselves go fast (about 20 images/s here).

Usable images after filtering, Nov 2026, train split (the test split adds 521 more and
validation 164; an image can hold several classes):

| banana | apple | orange | lemon | grape | strawberry | pineapple | watermelon | pear |
|---|---|---|---|---|---|---|---|---|
| 369 | 607 | 767 | 530 | 650 | 886 | 209 | 231 | 173 |

Skipped, because their labels would teach the detector something wrong: images with a
generic "Fruit" box (may be one of ours, unlabelled), boxes around a pile of fruit (except
grapes: our grape class is the cluster), drawings, rotated images, images tagged as
showing one of our fruit without boxes for it, and images tagged as showing blueberries
(Open Images has no blueberry boxes, so the model would learn blueberries as
background). The ~520 blueberry-tagged train images are listed in
`blueberry_candidates.txt`: a ready source for labelling blueberries yourself. Open Images
boxes are not perfect (an occasional box around a whole bunch of bananas); spot-check with
a few images.

Merge everything into one COCO 2017-layout folder (category names are mapped to the 10
classes; anything else is dropped):

```sh
python training/merge_coco.py data/fruit_all \
  --train data/fruit_synth/annotations/instances_train2017.json:data/fruit_synth/train2017 \
  --train data/openimages/train/labels.json:data/openimages/train/images \
  --train data/openimages/test/labels.json:data/openimages/test/images \
  --val   data/my_footage/annotations/instances_val2017.json:data/my_footage/val2017 \
  --link
```

Validate on **real** images from the target setup, never only on synthetic ones.

### Real fruit in synthetic scenes (cut and paste)

The drawn fruit of `fruitfinder_dataset` are cartoons: a model learns little from them that
carries over to real photos. Pasting real fruit, cut out of labelled photos, onto
backgrounds keeps what synthetic data is good at (exact labels, any number of images, any
mix of grey, blur, scale and overlap) with fruit that look real.

```sh
# 1. Cut fruit out of the Open Images train photos (masks from Open Images where they
#    exist, GrabCut for the rest). About 9 minutes on the dev PC; 240 MB.
training/.venv/Scripts/python training/make_cutouts.py --out data/cutouts \
    --coco data/openimages/train/labels.json:data/openimages/train/images \
    --attribution data/openimages/train/attribution.csv --oi-masks train
# 2. Look at data/cutouts/sheets/<class>.jpg and delete bad PNGs (file names are printed
#    under each cutout).
# 3. Paste them into training images.
build/vs/RelWithDebInfo/fruitfinder_dataset --out=data/fruit_paste --count=20000 --preview=20 \
    --cutouts=data/cutouts --backgrounds=data/backgrounds
```

- **Outlines.** Open Images has annotator-drawn masks for 8 of our classes (not pineapple
  or blueberry); `--oi-masks` streams the 800 MB mask list and reads only the masks it needs
  out of Google's zip files (HTTP range requests), so nothing large is stored. Other boxes
  are cut with OpenCV's GrabCut, started from the box: no download, and it works for your
  own labels too (any COCO file: `--coco labels.json:images`), but it cuts a fruit that looks
  like its background badly, and bananas (a thin curve in a mostly empty box) so badly that
  they are left out by default (`--no-grabcut-for`). Only whole fruit are used: boxes at the
  image edge or overlapping another fruit are skipped, and the outline must fill its box and
  be solid enough for its class.
- **Result here** (Open Images train, 4,130 photos): 2,425 cutouts (1,673 from masks, 752
  from GrabCut): apple 416, orange 430, lemon 363, grape 428, strawberry 441, banana 118,
  pear 103, watermelon 86, pineapple 40. The mask cutouts are clean; GrabCut's grapes are
  good, its pineapples are often poor. Open Images' labels come along: slices, carved
  watermelons, chocolate strawberries, and the odd lemon-looking "orange". Delete what
  should not teach the model. Blueberries still have no real source: they stay drawn.
- **Never cut from your val photos** (here: the Open Images test split): the model would
  see the val fruit in training and the val score would be too good.
- **Backgrounds.** `--backgrounds=DIR` takes random crops of the photos in DIR (any
  `*.jpg`/`*.png`, searched recursively). The best are frames of the real scene with no fruit
  in it, from the real camera: record a few seconds with `fruitfinder --record=...` and
  export frames. Background photos must not show unlabelled fruit. Without
  `--backgrounds`, the drawn backgrounds are used.
- **Mixing.** `--cutout_prob=P` pastes a cutout for that share of fruit (others are drawn);
  `--background_prob=P` likewise for backgrounds. Each cutout is flipped and colour-jittered
  at random, kept at its own aspect ratio, and never enlarged more than 2x; the usual
  lighting jitter, motion blur and `--mono` share apply to the whole image.
- **Measured (2026-11-26): no gain on Open Images photos, as made here.** Starting from the
  colour + grey CPU model (mAP 0.474 colour / 0.411 grey on the 512 held-out test photos),
  two fine-tunes with identical settings (3,000 steps, batch 8, lr/img 7.8e-5, grey share
  0.5): A on the 4,130 Open Images train photos alone ended at 0.465 / 0.393; B with 4,000
  pasted images added (cutouts as extracted, nothing pruned, drawn backgrounds) at 0.453 /
  0.391. Per class within a few points of each other; neither beat the starting model.
  Not surprising: the cutouts come from the same train photos, so B adds new poses and
  backgrounds but no new fruit, and the drawn backgrounds look like nothing in the test
  photos. Where pasting should pay is new material: fruit from your own footage, classes
  with no photos (blueberries, once someone cuts some), and backgrounds from the real
  camera. Run the same check (A/B fine-tune, compare on `data/oi_cpu` / `data/oi_cpu_gray`)
  before relying on it.

The same cutouts make the synthetic tracking scenes look real: `fruitfinder
--source=synthetic:SCENE --cutouts=data/cutouts` draws each fruit of a scene as a cutout of
its class (chosen by the scene's seed, longest side = the fruit's length), with exact
ground truth from the cutout's outline.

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

### No GPU yet: a short run on the CPU

`train_cpu.py` trains with YOLOX's model, data loader (mosaic), loss and EMA weights on
the CPU and reports COCO mAP and AP50 per class on the dataset's val split every
`--eval-every` steps. YOLOX's own evaluator also needs CUDA, so `--eval-only` is the way to
measure any checkpoint (GPU-trained too) on a CPU. To check real data before paying for
GPU time, hold the Open Images test split out as val:

```sh
python training/merge_coco.py data/oi_cpu \
  --train data/openimages/train/labels.json:data/openimages/train/images \
  --val   data/openimages/test/labels.json:data/openimages/test/images --link
curl -L -o training/.yolox/yolox_tiny.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth
training/.venv/Scripts/python training/train_cpu.py --exp training/exps/fruit_yolox_tiny.py \
  --data data/oi_cpu --out data/oi_cpu_run --init training/.yolox/yolox_tiny.pth --steps 3000
training/.venv/Scripts/python training/export_onnx.py --exp training/exps/fruit_yolox_tiny.py \
  --ckpt data/oi_cpu_run/last.pth --out data/oi_cpu_run/fruit_oi_cpu_tiny.onnx
```

Result on the dev PC (4 cores, batch 8, 1.75 s/step, 88 minutes, ≈ 6 epochs over 4,130
images, from the COCO weights): **mAP 0.411, AP50 0.566** on the 512 held-out test photos.
AP50 per class: lemon 0.73, apple 0.70, watermelon 0.68, pear 0.63, pineapple 0.61,
grape 0.57, banana 0.51, orange 0.39, strawberry 0.27 (no blueberry in Open Images). Still
rising at the end (0.29 at step 500, 0.49 at 2000), so a GPU run of the full schedule should
do much better. In `fruitfinder` the exported model decodes correctly (≈ 60 ms per frame on
the CPU); on the synthetic `fruit_mix` scene it finds orange, grape, banana and apple well but
not the synthetic strawberries, pineapples and watermelons, which look nothing like real ones —
judge models on real images.

Continuing from that checkpoint overnight (`--init data/oi_cpu_run/last.pth --steps 15000`,
7.4 hours) reached **mAP 0.488, AP50 0.633**. AP50 per class: watermelon 0.82, apple 0.80,
lemon 0.77, pear 0.75, pineapple 0.67, orange 0.59, grape 0.56, banana 0.52, strawberry
0.19. Exported for `tools\run.cmd -Detector fruit-colour` (it was the default detector until it
missed a backlit green banana on the webcam that YOLOX-S found; YOLOX-S is the default now):

```sh
training/.venv/Scripts/python training/export_onnx.py --exp training/exps/fruit_yolox_tiny.py \
  --ckpt data/oi_cpu_run2/last.pth --out models/fruit_colour_tiny.onnx
```

It is a colour model ([config/models/fruit_colour_tiny.yaml](../config/models/fruit_colour_tiny.yaml));
grayscale frames go to `fruit_yolox_tiny.yaml` when that model exists (below).

### Grayscale

Both experiments turn half of the training images grey (`gray_prob = 0.5`, applied after
mosaic: OpenCV's BGR→grey, the same conversion as `fruitfinder --mono`, with random gamma,
contrast, brightness and some sensor noise to stand in for NIR tone differences; see
[exps/fruit_aug.py](exps/fruit_aug.py)). One model then serves colour and grayscale cameras.
`train_cpu.py --gray-prob P` overrides the share. `--gray-val FOLDER` evaluates a second val
split at every evaluation (grey copies of the same photos), and `best.pth` keeps the
checkpoint with the best mean of the colour and grey mAP. Grey copies of the Open Images
test photos for that are in `data/oi_cpu_gray` (made with `cv2.cvtColor(..., BGR2GRAY)`, same
file names and annotations as the colour val split).

Fine-tuning the colour CPU model with grey images (overnight on the dev PC, 9,000 steps,
half the learning rate):

```sh
training/.venv/Scripts/python training/train_cpu.py --exp training/exps/fruit_yolox_tiny.py \
  --data data/oi_cpu --gray-val data/oi_cpu_gray --out data/oi_gray_run \
  --init data/oi_cpu_run2/last.pth --steps 9000 --lr-per-img 0.000078125 --eval-every 1500 --keep-awake
training/.venv/Scripts/python training/export_onnx.py --exp training/exps/fruit_yolox_tiny.py \
  --ckpt data/oi_gray_run/best.pth --out models/fruit_yolox_tiny.onnx
```

With `models/fruit_yolox_tiny.onnx` in place, `tools\run.cmd` sends grayscale frames to it
(`--mono_detector`, see the main README's *Mono* section).

### Upside-down and sideways fruit

YOLOX's own augmentation only tilts by ±15° (`degrees`) and mirrors left-right, and photos
rarely show fruit upside down, so a banana held upside down in front of the webcam was often
missed. Measured on the 512 test photos turned 180° (AP50):

| Model | All, upright | All, upside down | Banana, upright | Banana, upside down |
|---|---|---|---|---|
| Colour (`fruit_colour_tiny`) | 0.633 | 0.491 | 0.525 | 0.362 |
| Mono (`fruit_yolox_tiny`, on grey copies) | 0.545 | 0.344 | 0.528 | 0.339 |

Turned 90/180/270° in turn, the colour model reaches 0.530 overall and 0.427 on bananas.

Both experiments now turn half of the training images by a random quarter turn (90, 180
or 270°, `rot_prob = 0.5`, in [exps/fruit_aug.py](exps/fruit_aug.py)); exact quarter turns
keep the boxes tight. `train_cpu.py --rot-prob P` overrides the share. `--rot-val FOLDER`
(may be repeated) also scores turned copies of the val photos at every evaluation, and
`best.pth` keeps the checkpoint with the best mean mAP over all the val sets. Make the
turned copies with [make_rotated_val.py](make_rotated_val.py) (`--angle 90|180|270|mixed`,
`--gray`).

**Not trained yet.** To retrain both models from the current ones (any computer; on the
dev PC each would be an overnight run like the grey fine-tune):

1. On the training computer: clone the repo (the C++ build is only needed for
   `smoke_test.py`, not for training) and run `python training/setup_env.py` (section 0;
   `--torch=cu128` with an NVIDIA GPU).
2. Copy over from this PC (all in the git-ignored `data/` folder, same paths):
   `data/oi_cpu/` (the 4,130 train + 512 test photos, ~790 MB), `data/oi_cpu_gray/` (grey
   test copies), and the two starting checkpoints `data/oi_cpu_run2/last.pth` (colour model)
   and `data/oi_gray_run/best.pth` (mono model), ~20 MB each. Or rebuild `data/oi_cpu`
   with `get_openimages.py` and `merge_coco.py` (section 1 and above; the photo choice may
   differ, so scores are then not exactly comparable).
3. Make the turned test sets:

   ```sh
   training/.venv/Scripts/python training/make_rotated_val.py data/oi_cpu data/oi_cpu_rot180
   training/.venv/Scripts/python training/make_rotated_val.py data/oi_cpu data/oi_cpu_rot_mixed --angle mixed
   training/.venv/Scripts/python training/make_rotated_val.py data/oi_cpu data/oi_cpu_rot180_gray --gray
   ```

4. Colour model (it was trained without grey images, so keep `--gray-prob 0`):

   ```sh
   training/.venv/Scripts/python training/train_cpu.py --exp training/exps/fruit_yolox_tiny.py \
     --data data/oi_cpu --rot-val data/oi_cpu_rot180 --rot-val data/oi_cpu_rot_mixed \
     --out data/oi_rot_colour_run --init data/oi_cpu_run2/last.pth --gray-prob 0 \
     --steps 9000 --lr-per-img 0.000078125 --eval-every 1500 --keep-awake
   training/.venv/Scripts/python training/export_onnx.py --exp training/exps/fruit_yolox_tiny.py \
     --ckpt data/oi_rot_colour_run/best.pth --out models/fruit_colour_tiny.onnx
   ```

5. Mono model:

   ```sh
   training/.venv/Scripts/python training/train_cpu.py --exp training/exps/fruit_yolox_tiny.py \
     --data data/oi_cpu --gray-val data/oi_cpu_gray --rot-val data/oi_cpu_rot180_gray \
     --out data/oi_rot_gray_run --init data/oi_gray_run/best.pth \
     --steps 9000 --lr-per-img 0.000078125 --eval-every 1500 --keep-awake
   training/.venv/Scripts/python training/export_onnx.py --exp training/exps/fruit_yolox_tiny.py \
     --ckpt data/oi_rot_gray_run/best.pth --out models/fruit_yolox_tiny.onnx
   ```

   (Linux / macOS: `training/.venv/bin/python`. With a GPU, YOLOX's own trainer also uses
   the quarter turns, since they are in the experiments' data loader; score its checkpoint
   on the turned sets with `train_cpu.py --eval-only --rot-val ...`.)

6. Compare the `EVAL` lines with the table above: the upside-down scores should rise a lot,
   and the upright ones should stay within a point or two. Then bring the models back with
   `.\tools\models.ps1 push` on the training computer and `.\tools\models.ps1 pull` here
   (main README, *Detectors*; `pull -Force` replaces the current local models).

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
