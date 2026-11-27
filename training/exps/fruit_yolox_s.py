#!/usr/bin/env python3
# YOLOX-S experiment for Fruit-Finder's 10 fruit classes (YOLOX: Apache-2.0).
#
# Train (from a YOLOX checkout, see training/README.md):
#   python tools/train.py -f <Fruit-Finder>/training/exps/fruit_yolox_s.py -d 1 -b 16 --fp16 \
#          -c yolox_s.pth        # optional: start from the COCO-pretrained weights
#
# Dataset: COCO 2017 layout (train2017/, val2017/, annotations/instances_*2017.json), e.g.
# from fruitfinder_dataset and/or training/merge_coco.py. Point FRUIT_DATA at it.

import os
import sys

from yolox.exp import Exp as BaseExp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fruit_aug import add_fruit_aug  # noqa: E402

# Must match FruitClass order (ids 1..10) and config/models/fruit_yolox_*.yaml.
FRUIT_CLASSES = ("banana", "apple", "orange", "lemon", "grape", "blueberry", "strawberry",
                 "pineapple", "watermelon", "pear")


class Exp(BaseExp):
    def __init__(self):
        super().__init__()
        # Model size: YOLOX-S
        self.depth = 0.33
        self.width = 0.50
        self.num_classes = len(FRUIT_CLASSES)

        # Data
        self.data_dir = os.environ.get("FRUIT_DATA", "datasets/fruit")
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.multiscale_range = 5

        # Augmentation. Part of the images are made grey and part turned by a quarter turn
        # (gray_prob, rot_prob below); keep colour
        # jitter moderate so grayscale (OptiTrack) frames stay in distribution.
        self.mosaic_prob = 1.0
        self.mixup_prob = 0.5
        self.hsv_prob = 0.5
        self.flip_prob = 0.5
        self.degrees = 15.0
        # Share of training images made grey (NIR-like tone changes, see fruit_aug.py), so
        # one model serves colour cameras and grayscale ones (OptiTrack, the viewer's Mono).
        self.gray_prob = 0.5
        # Share of training images turned by 90, 180 or 270 degrees (see fruit_aug.py), so
        # fruit held upside down or sideways is found as well as upright fruit.
        self.rot_prob = 0.5

        # Schedule
        self.max_epoch = 60
        self.no_aug_epochs = 10
        self.warmup_epochs = 3
        self.eval_interval = 5
        self.save_history_ckpt = False

        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img=None):
        loader = super().get_data_loader(batch_size, is_distributed, no_aug, cache_img)
        return add_fruit_aug(self, loader)
