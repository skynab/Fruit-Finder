# Grayscale augmentation shared by the Fruit-Finder YOLOX experiments.
#
# OptiTrack cameras (and the viewer's Mono mode) give 8-bit grayscale. A model trained only
# on colour photos collapses there (Open Images test photos in grey: mAP 0.41 -> 0.20), so
# a share of the training images is turned grey, with NIR-like brightness changes, after
# mosaic/mixup and before YOLOX's own transform. Grey uses OpenCV's BGR2GRAY weights, the
# same conversion as Fruit-Finder's --mono; the network still sees 3 equal channels, which
# is how DnnDetector feeds Mono8 frames (GRAY2BGR).

import random

import cv2
import numpy as np


def to_gray_nir(img):
    """BGR uint8 -> 3-channel grey with random gamma, contrast, brightness and noise."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # NIR and mono sensors map materials to different grey levels than visible colour does:
    # vary the tone curve, contrast and level so the model cannot rely on exact brightness.
    g = np.power(g, random.uniform(0.6, 1.6))
    g = (g - 0.5) * random.uniform(0.7, 1.3) + 0.5 + random.uniform(-0.12, 0.12)
    g = g * 255.0
    if random.random() < 0.3:  # sensor noise
        g += np.random.normal(0.0, random.uniform(2.0, 6.0), g.shape).astype(np.float32)
    g = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class GrayAug:
    """Wraps a YOLOX train transform: makes the image grey with probability p first."""

    def __init__(self, base, p):
        self.base = base
        self.p = p

    def __call__(self, image, targets, input_dim):
        if self.p > 0 and random.random() < self.p:
            image = to_gray_nir(image)
        return self.base(image, targets, input_dim)


def add_gray_aug(exp, loader):
    """Call on the loader returned by Exp.get_data_loader (MosaicDetection's preproc runs on
    every sample, with and without mosaic)."""
    p = getattr(exp, "gray_prob", 0.0)
    ds = exp.dataset
    if p > 0 and hasattr(ds, "preproc") and not isinstance(ds.preproc, GrayAug):
        ds.preproc = GrayAug(ds.preproc, p)
    return loader
