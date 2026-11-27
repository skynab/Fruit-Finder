#!/usr/bin/env python3
# YOLOX-Tiny experiment for Fruit-Finder (faster, 416x416 input). See fruit_yolox_s.py.
#   python tools/train.py -f <Fruit-Finder>/training/exps/fruit_yolox_tiny.py -d 1 -b 32 --fp16

import os
import sys

from yolox.exp import Exp as BaseExp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fruit_aug import add_fruit_aug  # noqa: E402

FRUIT_CLASSES = ("banana", "apple", "orange", "lemon", "grape", "blueberry", "strawberry",
                 "pineapple", "watermelon", "pear")


class Exp(BaseExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.375
        self.num_classes = len(FRUIT_CLASSES)

        self.data_dir = os.environ.get("FRUIT_DATA", "datasets/fruit")
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"
        self.input_size = (416, 416)
        self.test_size = (416, 416)
        self.multiscale_range = 3
        self.mosaic_scale = (0.5, 1.5)
        self.mixup_prob = 0.0
        self.hsv_prob = 0.5
        self.degrees = 15.0
        # Share of training images made grey (NIR-like tone changes, see fruit_aug.py), so
        # one model serves colour cameras and grayscale ones (OptiTrack, the viewer's Mono).
        self.gray_prob = 0.5
        # Share of training images turned by 90, 180 or 270 degrees (see fruit_aug.py), so
        # fruit held upside down or sideways is found as well as upright fruit.
        self.rot_prob = 0.5

        self.max_epoch = 80
        self.no_aug_epochs = 10
        self.eval_interval = 5
        self.save_history_ckpt = False

        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img=None):
        loader = super().get_data_loader(batch_size, is_distributed, no_aug, cache_img)
        return add_fruit_aug(self, loader)
