#!/usr/bin/env python3
"""Copies a COCO 2017-layout val split with every photo turned, for checking how well a model
finds fruit that is upside down or sideways (train_cpu.py --rot-val, or --data with
--eval-only). Only val2017/ and annotations/instances_val2017.json are written.

    # the 512 Open Images test photos turned upside down, in colour and in grey
    training/.venv/Scripts/python training/make_rotated_val.py data/oi_cpu data/oi_cpu_rot180
    training/.venv/Scripts/python training/make_rotated_val.py data/oi_cpu data/oi_cpu_rot180_gray --gray

--angle 90, 180 (default) or 270 turns every photo clockwise by that much; "mixed" turns
them by 90, 180 and 270 in turn. --gray also converts to grey (cv2 BGR2GRAY, as for
data/oi_cpu_gray and fruitfinder --mono).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent / "exps"))
from fruit_aug import rotate_quarter  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path, help="COCO folder with val2017/ and annotations/")
    p.add_argument("dst", type=Path, help="output folder (created)")
    p.add_argument("--angle", default="180", choices=["90", "180", "270", "mixed"])
    p.add_argument("--gray", action="store_true", help="also convert the photos to grey")
    args = p.parse_args()

    ann = json.loads((args.src / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))
    (args.dst / "val2017").mkdir(parents=True, exist_ok=True)
    (args.dst / "annotations").mkdir(exist_ok=True)
    by_image = {}
    for a in ann["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)

    for n, im in enumerate(ann["images"]):
        angle = (90, 180, 270)[n % 3] if args.angle == "mixed" else int(args.angle)
        img = cv2.imread(str(args.src / "val2017" / im["file_name"]))
        if img is None:
            sys.exit(f"Cannot read {args.src / 'val2017' / im['file_name']}")
        anns = by_image.get(im["id"], [])
        xyxy = [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)]
        img, boxes = rotate_quarter(img, xyxy, angle)
        for a, (x1, y1, x2, y2) in zip(anns, boxes.tolist()):
            a["bbox"] = [x1, y1, x2 - x1, y2 - y1]
        if args.gray:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        im["height"], im["width"] = img.shape[:2]
        cv2.imwrite(str(args.dst / "val2017" / im["file_name"]), img)

    (args.dst / "annotations" / "instances_val2017.json").write_text(json.dumps(ann), encoding="utf-8")
    print(f"{len(ann['images'])} photos ({args.angle} degrees{', grey' if args.gray else ''}) in {args.dst}")


if __name__ == "__main__":
    main()
