#!/usr/bin/env python3
# YOLOX-Tiny experiment for Fruit-Finder (faster, 416x416 input). See fruit_yolox_s.py.
#   python tools/train.py -f <Fruit-Finder>/training/exps/fruit_yolox_tiny.py -d 1 -b 32 --fp16

import os

from yolox.exp import Exp as BaseExp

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

        self.max_epoch = 80
        self.no_aug_epochs = 10
        self.eval_interval = 5
        self.save_history_ckpt = False

        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]
