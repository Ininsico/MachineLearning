"""Build a YOLO segmentation dataset for clothing parsing.

Auto-labels your own photos: finds people with the person-segmentation model, then
splits each person into garment regions using pose landmarks (shoulders/hips/
knees) so you get upper_clothes / lower_clothes masks without hand labelling.
Fast, imperfect, and good enough to bootstrap a fine-tune.

Output is a standard YOLO-seg layout:

    data/clothing/
      images/train/*.jpg   images/val/*.jpg
      labels/train/*.txt   labels/val/*.txt
      dataset.yaml
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Class order matters: the index in this list is the class id written into the
# label files, and it must match scripts/train_seg.py and the app's expectations.
CLASSES = [
    "person",
    "upper_clothes",
    "lower_clothes",
    "dress",
    "outerwear",
    "hat",
    "shoes",
    "bag",
    "arm",
    "leg",
    "neck",
]

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def mask_to_yolo_polygons(mask: np.ndarray, min_area: int = 260, epsilon: float = 2.0):
    """Convert a binary mask into simplified outer contours.

    YOLO-seg labels are polygons, not masks. Each external contour is
    approximated with ``cv2.approxPolyDP`` at ``epsilon`` pixels of tolerance to
    keep the label files small, and blobs under ``min_area`` pixels (and
    polygons with fewer than three points) are dropped as noise.
    """
    contours, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2).astype(np.float32)
        polys.append(pts)
    return polys


def normalise(polys, width: int, height: int) -> str:
    """Flatten polygons into YOLO's normalised ``x1 y1 x2 y2 ...`` text form.

    Coordinates are divided by the image size and clamped to [0, 1] so a contour
    that touches the frame edge cannot produce out-of-range values.
    """
    chunks = []
    for pts in polys:
        coords = []
        for x, y in pts:
            coords.append(f"{min(max(x / width, 0.0), 1.0):.6f}")
            coords.append(f"{min(max(y / height, 0.0), 1.0):.6f}")
        chunks.append(" ".join(coords))
    return "\n".join(chunks)


def band_masks(pose, person_mask: np.ndarray, width: int, height: int):
    """Split a person into garment bands using pose landmarks.

    Returns a dict of ``class name -> mask``. The horizontal cut lines come from
    the keypoint rows: upper clothes run from just above the shoulders to just
    below the hips, lower clothes from the hips to the ankles. When a landmark
    is missing the next one is estimated as a fraction of the image height, so a
    photo with no visible ankles still produces a usable lower-clothes band.
    """
    out: dict[str, np.ndarray] = {}
    m = (person_mask > 127).astype(np.uint8)

    def y_of(*names, default=None):
        """Mean y of whichever of ``names`` is visible, else ``default``."""
        vals = []
        for n in names:
            p = pose.point(n)
            if p is not None:
                vals.append(float(p[1]))
        return float(np.mean(vals)) if vals else default

    shoulder_y = y_of("left_shoulder", "right_shoulder")
    hip_y = y_of("left_hip", "right_hip")
    knee_y = y_of("left_knee", "right_knee")
    ankle_y = y_of("left_ankle", "right_ankle")

    if shoulder_y is None:
        return out
    if hip_y is None:
        hip_y = shoulder_y + 0.22 * height
    if knee_y is None:
        knee_y = hip_y + 0.22 * height
    if ankle_y is None:
        ankle_y = knee_y + 0.22 * height

    # Row masks built from a column of y values, broadcast across the width.
    ys = np.arange(height, dtype=np.float32)[:, None]
    upper = ((ys >= max(0, shoulder_y - 0.03 * height)) & (ys < hip_y + 0.02 * height)).astype(np.uint8)
    lower = ((ys >= hip_y - 0.02 * height) & (ys < ankle_y + 0.02 * height)).astype(np.uint8)

    out["upper_clothes"] = m * upper
    out["lower_clothes"] = m * lower

    # Narrow the upper band to the torso quad where all four anchors are known:
    # arms hanging beside the body would otherwise be labelled as clothing.
    hl = pose.point("left_hip")
    hr = pose.point("right_hip")
    sl = pose.point("left_shoulder")
    sr = pose.point("right_shoulder")
    if hl is not None and hr is not None and sl is not None and sr is not None:
        torso = np.zeros_like(m)
        quad = np.array([sl, sr, hr, hl], np.int32)
        cv2.fillPoly(torso, [quad], 1)
        out["upper_clothes"] = np.clip(m * upper + (torso & upper), 0, 1).astype(np.uint8)
    return out


def label_photo(image_path: Path, segmenter, poser) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]] | None:
    """Label one photo; returns ``(image, [(class_name, mask), ...])`` or None.

    None means "skip this file": unreadable, smaller than 200 px, no person
    segmented, or no pose found.
    """
    raw = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    if max(h, w) < 200:
        return None

    seg = segmenter.infer(image)
    if not seg.found:
        return None
    pose = poser.infer(image, person_box=seg.boxes[seg.primary_index()] if len(seg.boxes) else None)
    if not pose.found:
        return None

    # The whole person is always class 0; the bands are added on top of it.
    bands = band_masks(pose, seg.person_mask, w, h)
    items: list[tuple[str, np.ndarray]] = [("person", seg.person_mask)]
    for name, mask in bands.items():
        if mask is not None and (mask > 0).sum() > 400:
            items.append((name, mask))
    return image, items


def write_sample(image: np.ndarray, items, images_dir: Path, labels_dir: Path, stem: str) -> int:
    """Write one image + label pair; returns the number of label lines written.

    A sample with no polygons at all is not written (0 is returned) because an
    empty label file would teach the model that the image contains nothing.
    """
    h, w = image.shape[:2]
    lines = []
    for name, mask in items:
        cls = CLASSES.index(name)
        polys = mask_to_yolo_polygons(mask)
        for pts in polys:
            coords = normalise([pts], w, h)
            if coords:
                lines.append(f"{cls} {coords}")
    if not lines:
        return 0
    cv2.imwrite(str(images_dir / f"{stem}.jpg"), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    (labels_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    return len(lines)


def write_yaml(out_dir: Path) -> Path:
    """Write the YOLO ``dataset.yaml`` describing this dataset.

    The file is generated rather than shipped so it always points at the real
    absolute path of the dataset (YOLO resolves ``train``/``val`` relative to
    ``path``), and the class list comes straight from :data:`CLASSES` so the ids
    in the labels and the names in the yaml can never drift apart.
    """
    yaml_path = out_dir / "dataset.yaml"
    body = [
        # as_posix() gives forward slashes, which Ultralytics accepts on Windows.
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASSES)}",
        "names:",
    ]
    body += [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
    yaml_path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return yaml_path


def main(args) -> int:
    """Auto-label every photo under ``args.source`` into a YOLO dataset.

    Returns 0 on success, 1 when nothing could be written, 2 for bad arguments
    (missing source folder or no images found in it).
    """
    source = Path(args.source) if args.source else None
    out_dir = Path(args.out) if args.out else ROOT / "data" / "clothing"
    if source is None or not source.is_dir():
        print("error: --source <folder of person photos> is required", file=sys.stderr)
        return 2

    photos = [p for p in sorted(source.rglob("*")) if p.suffix.lower() in IMAGE_EXT]
    if args.limit:
        photos = photos[: args.limit]
    if not photos:
        print(f"error: no images found under {source}", file=sys.stderr)
        return 2

    print(f"found {len(photos)} candidate images under {source}")

    # Imported here so --help works without torch/ultralytics installed.
    from clothchanger.config import Config
    from clothchanger.models.poser import PoseEstimator
    from clothchanger.models.segmenter import PersonSegmenter

    cfg = Config()
    segmenter = PersonSegmenter(cfg.model)
    poser = PoseEstimator(cfg.model)
    print(f"segmenter {segmenter.backend_name}\nposer {poser.backend_name}\n")

    if out_dir.exists() and args.clean:
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Seeded shuffle keeps the train/val split reproducible across runs.
    random.seed(args.seed)
    random.shuffle(photos)
    val_every = max(2, int(1.0 / max(0.02, args.val_split)))

    written = skipped = 0
    class_counts = {name: 0 for name in CLASSES}

    for index, path in enumerate(photos):
        try:
            labelled = label_photo(path, segmenter, poser)
        except Exception as exc:
            # One bad file must not abort a run over thousands of photos.
            print(f"  ! {path.name}: {exc}")
            skipped += 1
            continue
        if labelled is None:
            skipped += 1
            continue
        image, items = labelled
        split = "val" if index % val_every == 0 else "train"
        # Prefix the index so two photos with the same stem cannot overwrite
        # each other in the flat images/ directory.
        stem = f"{path.stem[:60]}_{index:05d}"
        n = write_sample(image, items, out_dir / "images" / split, out_dir / "labels" / split, stem)
        if n == 0:
            skipped += 1
        else:
            written += 1
            for name, _ in items:
                class_counts[name] += 1
        if (index + 1) % 25 == 0:
            print(f"  {index+1}/{len(photos)} labelled, {written} written, {skipped} skipped", flush=True)

    yaml_path = write_yaml(out_dir)
    print(f"\nwrote {written} samples ({skipped} skipped) -> {out_dir}")
    print("class coverage:")
    for name in CLASSES:
        if class_counts[name]:
            print(f"  {name:16} {class_counts[name]}")
    print(f"\ndataset yaml: {yaml_path}")
    print(f"train with:  python scripts/train_seg.py --data {yaml_path}")
    return 0 if written else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for this script."""
    parser = argparse.ArgumentParser(
        description="Auto-label person photos into a YOLO segmentation dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="example:\n  python scripts/prepare_dataset.py --source my_photos --out data/clothing\n",
    )
    parser.add_argument("--source", help="folder containing photos of people")
    parser.add_argument("--out", help="output dataset folder (default data/clothing)")
    parser.add_argument("--limit", type=int, default=0, help="cap the number of images")
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--clean", action="store_true", help="wipe the output folder first")
    return parser


if __name__ == "__main__":
    sys.exit(main(build_parser().parse_args()))
