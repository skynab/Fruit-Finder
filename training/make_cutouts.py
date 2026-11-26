#!/usr/bin/env python3
"""Cut real fruit out of labelled photos, for pasting into synthetic training images.

Reads any COCO dataset (Open Images from get_openimages.py, your own CVAT / Label Studio
export, ...) and writes one transparent PNG per usable fruit:

    OUT/<class>/<image>_<n>.png     BGRA, cropped to the fruit, alpha = the fruit's outline
    OUT/cutouts.csv                 file, class, source image, mask method, attribution
    OUT/sheets/<class>.jpg          contact sheets: check by eye, delete bad PNGs

fruitfinder_dataset --cutouts=OUT pastes them into training images, and
fruitfinder --cutouts=OUT draws them in synthetic tracking scenes.

    python training/make_cutouts.py --out data/cutouts \\
        --coco data/openimages/train/labels.json:data/openimages/train/images \\
        --attribution data/openimages/train/attribution.csv --oi-masks train

Outlines come from:
  - Open Images' segmentation masks (--oi-masks SPLIT, when the images are an Open Images
    download): drawn by annotators, the best outlines. Open Images has masks for 8 of our
    classes (not pineapple or blueberry) and only for some boxes. The mask list (800 MB) is
    streamed, and the masks are read straight out of Google's zip files with HTTP range
    requests (about 15 MB of zip index per zip file, 16 files): nothing large is stored.
  - GrabCut (OpenCV), started from the box, for every other box: no download, works for
    your own labels too, but a fruit that looks like its background is cut badly. Strict
    shape checks drop most bad cuts; the contact sheets show the rest.

Only fruit that are whole are used: boxes touching the image edge or overlapping another
fruit's box are skipped, and the outline must fill its box and be a plausible solid shape
for the class. Never cut from images you validate on (e.g. Open Images' test split, if it is
your val set): the model would see the val fruit in training.

Licenses: cutouts inherit their photo's license (Open Images: CC BY 2.0, attribution in
cutouts.csv). Standard library + OpenCV + NumPy; run with the training environment's Python.
"""

import argparse
import csv
import io
import json
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["banana", "apple", "orange", "lemon", "grape", "blueberry", "strawberry",
           "pineapple", "watermelon", "pear"]
# Open Images label ids -> class (same as get_openimages.py).
OI_CLASSES = {"/m/09qck": "banana", "/m/014j1m": "apple", "/m/0cyhj_": "orange",
              "/m/09k_b": "lemon", "/m/0388q": "grape", "/m/07fbm7": "strawberry",
              "/m/0fp6w": "pineapple", "/m/0kpqd": "watermelon", "/m/061_f": "pear"}
OI_BASE = "https://storage.googleapis.com/openimages/v5"
OI_SEG_CSV = OI_BASE + "/{split}-annotations-object-segmentation.csv"
OI_MASK_ZIP = OI_BASE + "/{split}-masks/{split}-masks-{prefix}.zip"
USER_AGENT = "fruitfinder-dataset-tool/1.0"

# Smallest solidity (area / convex hull area) of a believable outline. Round fruit are
# nearly convex; a bite out of the outline means something covered the fruit or the cut
# failed. Bananas curve and grape bunches are lumpy.
MIN_SOLIDITY = {"banana": 0.55, "grape": 0.70, "pineapple": 0.75}
DEFAULT_MIN_SOLIDITY = 0.93
# Share of the box the outline must cover (diagonal bananas cover little of their box).
MIN_FILL = {"banana": 0.22, "grape": 0.45}
DEFAULT_MIN_FILL = 0.55


# ----------------------------------------------------------------------------- input

def split_spec(spec):
    """Split 'labels.json:images' without breaking Windows drive letters (C:\\...)."""
    head = 2 if len(spec) > 2 and spec[1] == ":" and spec[2] in "\\/" else 0
    k = spec.find(":", head)
    if k < 0:
        p = Path(spec)
        return p, p.parent / "images"
    return Path(spec[:k]), Path(spec[k + 1:])


def usable_boxes(w, h, boxes, min_size, edge):
    """Indices of boxes that are probably whole fruit: not cut by the image edge, not
    overlapping another labelled fruit, big enough to show detail."""
    keep = []
    for i, (cls, x, y, bw, bh) in enumerate(boxes):
        if min(bw, bh) < min_size:
            continue
        if x < edge or y < edge or x + bw > w - edge or y + bh > h - edge:
            continue
        overlapped = False
        for j, (_, x2, y2, w2, h2) in enumerate(boxes):
            if i == j:
                continue
            ix = max(0.0, min(x + bw, x2 + w2) - max(x, x2))
            iy = max(0.0, min(y + bh, y2 + h2) - max(y, y2))
            if ix * iy > 0.03 * bw * bh:
                overlapped = True
                break
        if not overlapped:
            keep.append(i)
    return keep


# ----------------------------------------------------------------- Open Images masks

class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, fetched with HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        data = fetch_range(self.url, self.pos, min(self.size, self.pos + len(b)) - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_range(url, first, last, retries=4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       "Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt + 1 == retries:
                raise
            time.sleep(2 ** attempt)


def zip_index(url):
    """{member name: (header offset, compressed size, method)} of a remote zip."""
    with zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), 1 << 20)) as z:
        return {i.filename.rsplit("/", 1)[-1]: (i.header_offset, i.compress_size, i.compress_type)
                for i in z.infolist()}


def zip_member(url, offset, size, method):
    """Read one member of a remote zip with a single range request."""
    data = fetch_range(url, offset, offset + 30 + 1024 + size - 1)
    sig, name_len, extra_len = struct.unpack("<I22xHH", data[:30])
    if sig != 0x04034B50:
        raise OSError("bad zip member header")
    start = 30 + name_len + extra_len
    if len(data) < start + size:
        data += fetch_range(url, offset + len(data), offset + start + size - 1)
    raw = data[start:start + size]
    if method == zipfile.ZIP_STORED:
        return raw
    return zlib.decompress(raw, -15)


def stream_seg_csv(split, image_ids):
    """Rows of Open Images' segmentation list for our classes and the given images."""
    url = OI_SEG_CSV.format(split=split)
    resp = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60)
    total = int(resp.headers.get("Content-Length") or 0)
    text = io.TextIOWrapper(io.BufferedReader(resp, 1 << 20), encoding="utf-8", newline="")
    rows, last, n = [], 0.0, 0
    for r in csv.DictReader(text):
        n += 1
        if r["ImageID"] in image_ids and r["LabelName"] in OI_CLASSES:
            rows.append(r)
        if n % 20000 == 0 and time.time() - last > 2.0:
            print(f"\r  segmentation list: {n} rows, {len(rows)} ours", end="", flush=True)
            last = time.time()
    print(f"\r  segmentation list: {n} rows, {len(rows)} ours" + (f" ({total / 1e6:.0f} MB)" if total else ""))
    return rows


def fetch_oi_masks(split, wanted, workers):
    """wanted: {image id: [(box index, class, normalised box)]} ->
    {(image id, box index): mask PNG bytes} for boxes with a matching Open Images mask."""
    print(f"Matching boxes to Open Images {split} masks")
    rows = stream_seg_csv(split, set(wanted))
    matches = {}  # (image, box index) -> mask path
    for r in rows:
        cls = OI_CLASSES[r["LabelName"]]
        mb = (float(r["BoxXMin"]), float(r["BoxYMin"]), float(r["BoxXMax"]), float(r["BoxYMax"]))
        best, best_iou = None, 0.85
        for k, c, nb in wanted[r["ImageID"]]:
            if c != cls:
                continue
            iou = box_iou(mb, nb)
            if iou > best_iou:
                best, best_iou = k, iou
        if best is not None:
            matches[(r["ImageID"], best)] = r["MaskPath"]
    print(f"  {len(matches)} of our usable boxes have a mask")
    by_zip = {}
    for key, path in matches.items():
        by_zip.setdefault(path[0], []).append((key, path))
    out = {}
    for prefix in sorted(by_zip):
        url = OI_MASK_ZIP.format(split=split, prefix=prefix)
        t0 = time.time()
        index = zip_index(url)

        def job(item):
            key, path = item
            entry = index.get(path)
            if entry is None:
                return key, None
            try:
                return key, zip_member(url, *entry)
            except (OSError, zlib.error):
                return key, None

        with ThreadPoolExecutor(workers) as pool:
            got = [kv for kv in pool.map(job, by_zip[prefix]) if kv[1] is not None]
        out.update(got)
        print(f"  zip {prefix}: {len(got)} / {len(by_zip[prefix])} masks ({time.time() - t0:.0f} s)")
    return out


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ----------------------------------------------------------------------- cutting out

def clean_mask(fg):
    """Largest connected part, holes filled (fruit are solid)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = np.where(labels == big, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def check_shape(m, box, cls):
    """Reasons a cleaned mask (crop coordinates) is not a believable whole fruit, or ''."""
    x, y, w, h = box
    area = cv2.countNonZero(m)
    if area < 0.5 * min(w, h) ** 2 * MIN_FILL.get(cls, DEFAULT_MIN_FILL):
        return "too small"
    rx, ry, rw, rh = cv2.boundingRect(m)
    # A tight box touches the fruit on all four sides.
    if rw < 0.85 * w or rh < 0.85 * h or rw > 1.08 * w + 2 or rh > 1.08 * h + 2:
        return "outline does not fit the box"
    if area < MIN_FILL.get(cls, DEFAULT_MIN_FILL) * w * h or area > 0.97 * w * h:
        return "fill"
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if area < MIN_SOLIDITY.get(cls, DEFAULT_MIN_SOLIDITY) * cv2.contourArea(hull):
        return "not solid"
    return ""


def make_cutout(img, m, max_side, feather):
    """BGRA crop of the masked fruit, shrunk to max_side, with a soft edge."""
    x, y, w, h = cv2.boundingRect(m)
    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    bgr, alpha = img[y0:y1, x0:x1], m[y0:y1, x0:x1]
    s = max_side / max(bgr.shape[:2])
    if s < 1.0:
        size = (max(1, round(bgr.shape[1] * s)), max(1, round(bgr.shape[0] * s)))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather)
    return np.dstack([bgr, alpha])


def grabcut_mask(img, box, work_side=320):
    """GrabCut from the box, on a crop around it. Returns a mask the size of img."""
    x, y, w, h = box
    mx, my = 0.25 * w + 4, 0.25 * h + 4
    x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
    x1, y1 = int(min(img.shape[1], x + w + mx)), int(min(img.shape[0], y + h + my))
    crop = img[y0:y1, x0:x1]
    s = min(1.0, work_side / max(w, h))
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else crop
    rect = (int(round((x - x0) * s)), int(round((y - y0) * s)),
            max(2, int(round(w * s))), max(2, int(round(h * s))))
    gc = np.zeros(small.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc, rect, bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if s < 1.0:
        fg = cv2.resize(fg, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        fg = np.where(fg >= 128, 255, 0).astype(np.uint8)
    full = np.zeros(img.shape[:2], np.uint8)
    full[y0:y1, x0:x1] = fg
    return full


def process_image(job):
    """Cut out the usable boxes of one image. Runs in a worker process."""
    path, boxes, masks, opts = job
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    results = []
    if img is None:
        return results
    for k, cls, box in boxes:
        x, y, w, h = box
        method, m = None, None
        if k in masks:
            mk = cv2.imdecode(np.frombuffer(masks[k], np.uint8), cv2.IMREAD_GRAYSCALE)
            if mk is not None:
                mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
                m, method = np.where(mk >= 128, 255, 0).astype(np.uint8), "oi-mask"
        if m is None and opts["grabcut"]:
            m, method = grabcut_mask(img, box), "grabcut"
        if m is None:
            results.append((k, cls, None, method or "none", "no mask"))
            continue
        # Only the part inside a slightly grown box belongs to this fruit.
        roi = np.zeros_like(m)
        gx, gy = 0.06 * w + 2, 0.06 * h + 2
        roi[int(max(0, y - gy)):int(min(img.shape[0], y + h + gy)),
            int(max(0, x - gx)):int(min(img.shape[1], x + w + gx))] = 255
        m = clean_mask(cv2.bitwise_and(m, roi))
        why = "empty" if m is None else check_shape(m, box, cls)
        if why:
            results.append((k, cls, None, method, why))
            continue
        cut = make_cutout(img, m, opts["max_side"], opts["feather"])
        ok, png = cv2.imencode(".png", cut)
        results.append((k, cls, png.tobytes() if ok else None, method, "" if ok else "encode"))
    return results


# --------------------------------------------------------------------- contact sheets

def contact_sheet(files, out_path, cell=96, cols=12, limit=240):
    files = files[:limit]
    if not files:
        return
    rows = (len(files) + cols - 1) // cols
    sheet = np.full((rows * (cell + 14), cols * cell, 3), 0, np.uint8)
    # Checkerboard behind the cutouts shows the alpha edges.
    yy, xx = np.mgrid[0:sheet.shape[0], 0:sheet.shape[1]]
    sheet[((yy // 8 + xx // 8) % 2) == 0] = (90, 90, 90)
    sheet[((yy // 8 + xx // 8) % 2) == 1] = (140, 140, 140)
    for i, f in enumerate(files):
        im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] != 4:
            continue
        s = (cell - 4) / max(im.shape[:2])
        im = cv2.resize(im, (max(1, round(im.shape[1] * s)), max(1, round(im.shape[0] * s))),
                        interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        oy, ox = r * (cell + 14) + (cell - im.shape[0]) // 2, c * cell + (cell - im.shape[1]) // 2
        dst = sheet[oy:oy + im.shape[0], ox:ox + im.shape[1]].astype(np.float32)
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        sheet[oy:oy + im.shape[0], ox:ox + im.shape[1]] = (dst * (1 - a) + im[:, :, :3] * a).astype(np.uint8)
        cv2.putText(sheet, f.stem[-14:], (c * cell + 2, r * (cell + 14) + cell + 10),
                    cv2.FONT_HERSHEY_PLAIN, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ------------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco", action="append", required=True, metavar="LABELS.json:IMAGES",
                   help="COCO dataset to cut from (repeatable)")
    p.add_argument("--out", type=Path, default=Path("data/cutouts"))
    p.add_argument("--attribution", action="append", default=[], type=Path,
                   help="attribution.csv from get_openimages.py (copied into cutouts.csv)")
    p.add_argument("--oi-masks", choices=["train", "validation", "test"],
                   help="use Open Images' segmentation masks of this split where they exist "
                        "(image file names must be Open Images ids)")
    p.add_argument("--no-grabcut", action="store_true", help="only use real masks (with --oi-masks)")
    p.add_argument("--no-grabcut-for", default="banana",
                   help="classes never cut with GrabCut (default: banana, which it cuts badly: a thin "
                        "curve in a mostly-background box)")
    p.add_argument("--classes", default=",".join(CLASSES), help="comma-separated classes to cut")
    p.add_argument("--min-size", type=float, default=40.0, help="smallest box side, px")
    p.add_argument("--edge", type=float, default=3.0, help="skip boxes this close to the image edge, px")
    p.add_argument("--max-side", type=int, default=384, help="shrink cutouts to this longest side")
    p.add_argument("--feather", type=float, default=0.8, help="alpha edge softening (Gaussian sigma, px)")
    p.add_argument("--per-class", type=int, default=0, help="stop a class at this many cutouts (0 = all)")
    p.add_argument("--max-images", type=int, default=0, help="use only the first N images (quick checks)")
    p.add_argument("--workers", type=int, default=0, help="processes for cutting (0 = CPU count)")
    p.add_argument("--net-workers", type=int, default=16, help="parallel mask downloads")
    args = p.parse_args()

    wanted_classes = {c.strip() for c in args.classes.split(",") if c.strip()}
    if wanted_classes - set(CLASSES):
        sys.exit(f"Unknown classes: {', '.join(sorted(wanted_classes - set(CLASSES)))}")
    if args.no_grabcut and not args.oi_masks:
        sys.exit("--no-grabcut needs --oi-masks")

    attribution = {}
    for a in args.attribution:
        with open(a, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                attribution[r["image_id"]] = r

    # Usable boxes per image.
    jobs = []  # (path, [(box key, class, (x, y, w, h))])
    skipped_boxes = 0
    for spec in args.coco:
        ann, img_dir = split_spec(spec)
        data = json.loads(ann.read_text(encoding="utf-8"))
        names = {c["id"]: c["name"].lower() for c in data["categories"]}
        per_image = {}
        info = {i["id"]: i for i in data["images"]}
        for a in data["annotations"]:
            cls = names.get(a["category_id"])
            if cls not in CLASSES or a.get("iscrowd", 0):
                continue
            per_image.setdefault(a["image_id"], []).append((cls, *a["bbox"]))
        for img_id, boxes in sorted(per_image.items()):
            im = info[img_id]
            keep = usable_boxes(im["width"], im["height"], boxes, args.min_size, args.edge)
            skipped_boxes += len(boxes) - len(keep)
            chosen = [(k, boxes[k][0], tuple(boxes[k][1:])) for k in keep if boxes[k][0] in wanted_classes]
            if chosen:
                jobs.append((img_dir / im["file_name"], chosen, im["width"], im["height"]))
    n_boxes = sum(len(j[1]) for j in jobs)
    print(f"{n_boxes} usable boxes in {len(jobs)} images ({skipped_boxes} skipped: small, at the "
          f"image edge or overlapping another fruit)")
    if args.max_images:
        jobs = jobs[:args.max_images]

    masks = {}
    if args.oi_masks:
        wanted = {}
        for path, boxes, w, h in jobs:
            wanted[path.stem] = [(k, cls, (x / w, y / h, (x + bw) / w, (y + bh) / h))
                                 for k, cls, (x, y, bw, bh) in boxes]
        masks = fetch_oi_masks(args.oi_masks, wanted, args.net_workers)

    no_gc = {c.strip() for c in args.no_grabcut_for.split(",") if c.strip()}
    opts = {"grabcut": not args.no_grabcut, "max_side": args.max_side, "feather": args.feather}
    work = []
    for path, boxes, _, _ in jobs:
        m = {k: masks[(path.stem, k)] for k, _, _ in boxes if (path.stem, k) in masks}
        boxes = [b for b in boxes if b[0] in m or (not args.no_grabcut and b[1] not in no_gc)]
        if boxes:
            work.append((path, boxes, m, opts))

    args.out.mkdir(parents=True, exist_ok=True)
    written = {c: [] for c in CLASSES}
    reasons, methods = {}, {}
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers or None) as pool:
        for n, (job, results) in enumerate(zip(work, pool.map(process_image, work, chunksize=4)), 1):
            path = job[0]
            for k, cls, png, method, why in results:
                if png is None:
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                if args.per_class and len(written[cls]) >= args.per_class:
                    continue
                dst = args.out / cls / f"{path.stem}_{k}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(png)
                written[cls].append(dst)
                methods[method] = methods.get(method, 0) + 1
                a = attribution.get(path.stem, {})
                rows.append([f"{cls}/{dst.name}", cls, path.name, method, a.get("author", ""),
                             a.get("license", ""), a.get("source_page", "")])
            if n % 100 == 0 or n == len(work):
                total = sum(len(v) for v in written.values())
                print(f"\r  {n} / {len(work)} images, {total} cutouts ({time.time() - t0:.0f} s)",
                      end="", flush=True)
    print()

    with open(args.out / "cutouts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "source_image", "method", "author", "license", "source_page"])
        w.writerows(sorted(rows))
    for cls, files in written.items():
        contact_sheet(sorted(files), args.out / "sheets" / f"{cls}.jpg")
    print(f"Wrote {sum(len(v) for v in written.values())} cutouts to {args.out} "
          f"({', '.join(f'{n} {m}' for m, n in sorted(methods.items())) or 'none'})")
    for cls in CLASSES:
        if written[cls]:
            print(f"  {cls:<11} {len(written[cls]):5d}")
    if reasons:
        print("Rejected outlines: " + ", ".join(f"{n} {why}" for why, n in sorted(reasons.items(), key=lambda kv: -kv[1])))
    print(f"Check the contact sheets in {args.out / 'sheets'} and delete any bad PNG before use.")


if __name__ == "__main__":
    main()
