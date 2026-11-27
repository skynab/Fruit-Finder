# Extra augmentation shared by the Fruit-Finder YOLOX experiments: grey and quarter turns.
#
# Grey: OptiTrack cameras (and the viewer's Mono mode) give 8-bit grayscale. A model trained
# only on colour photos collapses there (Open Images test photos in grey: mAP 0.41 -> 0.20),
# so a share of the training images is turned grey, with NIR-like brightness changes. Grey
# uses OpenCV's BGR2GRAY weights, the same conversion as Fruit-Finder's --mono; the network
# still sees 3 equal channels, which is how DnnDetector feeds Mono8 frames (GRAY2BGR).
#
# Quarter turns: YOLOX itself only tilts by +-degrees (15) and mirrors left-right, and
# photos rarely show fruit upside down, so a banana held upside down was found far less
# often (banana AP50 on the test photos turned 180 degrees: 0.52 -> 0.36). A share of the
# training images is turned by 90, 180 or 270 degrees (rot_prob). Exact quarter turns keep
# the boxes tight, unlike a large free rotation of an axis-aligned box.
#
# Both run after mosaic/mixup and before YOLOX's own transform (colour jitter, mirror,
# resize), on every sample, with and without mosaic. Targets there are [x1, y1, x2, y2, cls]
# in pixels of the image passed in.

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


_CV_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
              270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate_quarter(img, boxes, angle):
    """Turns img clockwise by angle (90, 180 or 270) and moves the xyxy boxes (N x >=4 array,
    columns after the 4th are kept) with it. Returns new arrays."""
    h, w = img.shape[:2]
    out = cv2.rotate(img, _CV_ROTATE[angle])
    b = np.array(boxes, dtype=np.float32, copy=True)
    if len(b):
        x1, y1, x2, y2 = (b[:, i].copy() for i in range(4))
        if angle == 90:  # (x, y) -> (h - y, x)
            b[:, 0], b[:, 1], b[:, 2], b[:, 3] = h - y2, x1, h - y1, x2
        elif angle == 180:  # (x, y) -> (w - x, h - y)
            b[:, 0], b[:, 1], b[:, 2], b[:, 3] = w - x2, h - y2, w - x1, h - y1
        else:  # 270: (x, y) -> (y, w - x)
            b[:, 0], b[:, 1], b[:, 2], b[:, 3] = y1, w - x2, y2, w - x1
    return out, b


class FruitAug:
    """Wraps a YOLOX train transform: with probability rot_p turns the image a random quarter
    turn (90, 180 or 270 degrees), and with probability gray_p makes it grey, then hands it
    to the wrapped transform."""

    def __init__(self, base, gray_p, rot_p):
        self.base = base
        self.gray_p = gray_p
        self.rot_p = rot_p

    def __call__(self, image, targets, input_dim):
        if self.rot_p > 0 and random.random() < self.rot_p:
            image, targets = rotate_quarter(image, targets, random.choice((90, 180, 270)))
        if self.gray_p > 0 and random.random() < self.gray_p:
            image = to_gray_nir(image)
        return self.base(image, targets, input_dim)


def add_fruit_aug(exp, loader):
    """Call on the loader returned by Exp.get_data_loader. Uses exp.gray_prob and
    exp.rot_prob (missing = 0)."""
    gray_p = getattr(exp, "gray_prob", 0.0)
    rot_p = getattr(exp, "rot_prob", 0.0)
    ds = exp.dataset
    if (gray_p > 0 or rot_p > 0) and hasattr(ds, "preproc") and not isinstance(ds.preproc, FruitAug):
        ds.preproc = FruitAug(ds.preproc, gray_p, rot_p)
    return loader
