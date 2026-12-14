"""Fine-tune a YOLO segmentation model for clothing + body-part parsing.

Training your own weights is what lifts this from "person mask" to real garment
understanding. The app picks the result up automatically (see models/README.md).

    # 1. build a dataset (either from your own photos or auto-labelled)
    python scripts/prepare_dataset.py --source my_photos --out data/clothing

    # 2. train
    python scripts/train_seg.py --data data/clothing/dataset.yaml --epochs 80

The class list matches what the app expects for garment-aware reasoning.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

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

# Where the fine-tuned checkpoint is copied so the registry picks it up on the
# next start (see models/registry.py: SEG_CANDIDATES).
TARGET_WEIGHTS = MODELS_DIR / "clothseg.pt"


def check_environment() -> bool:
    """Verify torch and ultralytics are importable and report the GPU.

    Prints a hint about batch size and image size when the card has less than
    6 GB of VRAM, which is the usual reason the default settings OOM.
    """
    try:
        import torch
    except ImportError:
        print("error: torch is not installed", file=sys.stderr)
        return False

    try:
        import ultralytics
    except ImportError:
        print("error: ultralytics is not installed. run: pip install ultralytics", file=sys.stderr)
        return False

    print(f"torch      {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1e9
        print(f"gpu        {props.name}  {vram:.2f} GB")
        if vram < 6.0:
            print(f"note: {vram:.1f} GB VRAM is small - use --batch 4 --imgsz 512 and expect slow epochs")
    print(f"ultralytics {ultralytics.__version__}")
    return True


def find_base_weights(explicit: str | None) -> str:
    """Return the checkpoint to start from.

    ``explicit`` wins; otherwise the first YOLO-seg checkpoint already present in
    ``models/``; otherwise the name ``yolo11n-seg.pt``, which Ultralytics will
    download itself.
    """
    if explicit:
        return explicit
    for candidate in ("yolo11n-seg.pt", "yolov8n-seg.pt", "yolo11s-seg.pt"):
        path = MODELS_DIR / candidate
        if path.is_file():
            return str(path)
    return "yolo11n-seg.pt"


def run_training(args: argparse.Namespace) -> int:
    """Run the fine-tune and install the best checkpoint as models/clothseg.pt.

    Returns 0 on success, 1 when the environment or the output weights are
    missing, 2 for a missing/invalid ``--data`` path. A failed post-training
    validation is reported but does not fail the run.
    """
    if not check_environment():
        return 1

    if not args.data:
        print("error: --data <dataset.yaml> is required", file=sys.stderr)
        print("       build one first with: python scripts/prepare_dataset.py --help")
        return 2

    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"error: dataset yaml not found: {data_path}", file=sys.stderr)
        return 2

    from ultralytics import YOLO

    base = find_base_weights(args.model)
    print(f"\nbase weights : {base}")
    print(f"dataset      : {data_path}")
    print(f"epochs       : {args.epochs}   imgsz: {args.imgsz}   batch: {args.batch}")
    print(f"output name  : {args.name}\n")

    model = YOLO(base)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        project=str(ROOT / "runs" / "segment"),
        # Stop early once a quarter of the epochs passed without improvement.
        patience=max(10, args.epochs // 4),
        cache=False,
        workers=args.workers,
        exist_ok=args.exist_ok,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        # Turn mosaic off for the final 10% of training: the model has to settle
        # on real, un-augmented garment layouts before it finishes.
        close_mosaic=max(5, args.epochs // 10),
        # Mild geometric augmentation (garments are photographed upright) with
        # colour augmentation doing more of the generalisation work.
        degrees=8.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.7,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        plots=True,
        verbose=True,
    )

    best = ROOT / "runs" / "segment" / args.name / "weights" / "best.pt"
    if not best.is_file():
        print(f"\ntraining finished but best.pt not found at {best}", file=sys.stderr)
        return 1

    # Copying to models/clothseg.pt is the whole "deployment": the registry
    # prefers that name over the stock YOLO checkpoints on the next start.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, TARGET_WEIGHTS)
    print(f"\ncopied best weights -> {TARGET_WEIGHTS}")

    try:
        model = YOLO(str(TARGET_WEIGHTS))
        metrics = model.val(data=str(data_path), split="val", verbose=False)
        print(f"val mAP50(mask) = {metrics.seg.map50:.4f}   mAP50-95(mask) = {metrics.seg.map:.4f}")
    except Exception as exc:
        print(f"(validation skipped: {exc})")

    print("\nThe app will now use these weights automatically. Restart the server to pick them up.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser, including the low-VRAM guidance in --help."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO segmentation on clothing classes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python scripts/train_seg.py --data data/clothing/dataset.yaml --epochs 80\n"
            "  python scripts/train_seg.py --data data/clothing/dataset.yaml --batch 4 --imgsz 512\n"
            "\n"
            "low-VRAM guidance (4 GB card):\n"
            "  --batch 4 --imgsz 512 --model yolo11n-seg.pt\n"
        ),
    )
    parser.add_argument("--data", help="dataset yaml produced by prepare_dataset.py")
    parser.add_argument("--model", default=None, help="base checkpoint (default: models/yolo11n-seg.pt)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="clothseg")
    parser.add_argument("--exist-ok", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run the training; returns the exit code."""
    return run_training(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
