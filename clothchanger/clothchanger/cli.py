"""Command line entry point for ClothChanger.

`run.py` is a thin wrapper around :func:`main` here. The sub-commands cover the
whole lifecycle of the live try-on pipeline:

* ``serve``    - run the FastAPI + browser UI (the default command)
* ``info``     - print which model backends/weights are available
* ``sources``  - probe camera indexes so you know what to pass to ``--source``
* ``image``    - run the pipeline once over a still photo
* ``video``    - run the pipeline over a video file and render an mp4
* ``weights``  - download the YOLO checkpoints
* ``train``    - fine-tune the segmentation model (see scripts/train_seg.py)
* ``prepare``  - auto-label photos into a YOLO dataset (scripts/prepare_dataset.py)
* ``save-config`` - persist the current configuration to config.json

Every handler receives the parsed ``argparse`` namespace plus the loaded
:class:`~clothchanger.config.Config`, applies its overrides to that config, and
returns a process exit code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .config import Config, load_config, save_config
from .models.garment import garment_from_file
from .models.registry import backend_report
from .pipeline import TryOnPipeline


def _print_backends(cfg: Config) -> None:
    """Print a human-readable table of the optional dependencies and weights."""
    report = backend_report(cfg.model)
    print("backends")
    for key in ("torch", "torchvision", "ultralytics", "onnxruntime", "rembg", "transformers"):
        mark = "yes" if report.get(key) else "no "
        print(f"  {key:14} {mark}")
    print(f"  device         {report['device']}")
    if report.get("gpu"):
        print(f"  gpu            {report['gpu']} ({report['vram_gb']} GB)")
    print(f"  seg weights    {report['seg_weights'] or '(none - will fetch)'}")
    print(f"  pose weights   {report['pose_weights'] or '(none - will fetch)'}")
    if report.get("seg_finetuned"):
        print("  note           custom fine-tuned segmentation weights in use")


def cmd_serve(args: argparse.Namespace, cfg: Config) -> int:
    """Start the live web UI, letting CLI flags override the loaded config."""
    from .app.server import main as serve

    if args.source is not None:
        cfg.live.source = args.source
    if args.quality:
        cfg.live.quality_mode = args.quality
    if args.port:
        cfg.server.port = args.port
    if args.host:
        cfg.server.host = args.host
    if args.width:
        cfg.live.width = args.width
    if args.height:
        cfg.live.height = args.height
    serve(host=cfg.server.host, port=cfg.server.port, config=cfg)
    return 0


def cmd_info(args: argparse.Namespace, cfg: Config) -> int:
    """Print the backend report followed by the operative config sections."""
    _print_backends(cfg)
    print("\nconfig")
    data = cfg.to_dict()
    for section in ("live", "warp", "blend", "garment"):
        print(f"  {section}: {data[section]}")
    return 0


def cmd_sources(args: argparse.Namespace, cfg: Config) -> int:
    """Probe camera indexes 0-4 and report which ones actually deliver frames.

    A device that opens but never returns a frame is common (virtual cameras,
    cameras held by another app), so each index is read three times and only
    counted as usable when a frame really arrives. Exit code 1 means no camera
    was found, which makes the command scriptable.
    """
    print("probing camera indexes 0-4 ...")
    found = []
    for idx in range(5):
        # DirectShow is the backend that reliably enumerates webcams on Windows;
        # the default MSMF backend often reports indexes that cannot be opened.
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        opened = cap.isOpened()
        frames = 0
        size = ""
        if opened:
            for _ in range(3):
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames += 1
                    size = f"{frame.shape[1]}x{frame.shape[0]}"
        cap.release()
        if frames:
            print(f"  camera {idx}: OK  {size}")
            found.append(idx)
        elif opened:
            print(f"  camera {idx}: opened but delivered no frames")
        else:
            print(f"  camera {idx}: unavailable")
    print(f"\nusable: {found or 'none'}")
    print("use one with:  python run.py serve --source <index>")
    return 0 if found else 1


def cmd_image(args: argparse.Namespace, cfg: Config) -> int:
    """Run one full-quality try-on pass over a still photo and save a PNG.

    Exit codes: 0 success, 1 encode failure, 2 bad arguments or unreadable
    input, 3 the image was processed but no person was detected in it.
    """
    if not args.person:
        print("error: --person is required", file=sys.stderr)
        return 2
    if not args.garment:
        print("error: --garment is required", file=sys.stderr)
        return 2
    if not Path(args.person).is_file():
        print(f"error: person image not found: {args.person}", file=sys.stderr)
        return 2
    if not Path(args.garment).is_file():
        print(f"error: garment image not found: {args.garment}", file=sys.stderr)
        return 2

    pipeline = TryOnPipeline(cfg)
    # fromfile + imdecode rather than imread so unicode paths work on Windows.
    raw = np.fromfile(args.person, dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if frame is None:
        print(f"error: cannot read {args.person}", file=sys.stderr)
        return 2
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]

    garment = garment_from_file(args.garment, garment_type=args.type, config=cfg.garment)
    pipeline.library.add(garment)
    pipeline.library.select(garment.id)
    print(f"garment: {garment.name} [{garment.type.value}] {garment.width}x{garment.height}")

    out, stats = pipeline.process(frame, force_quality=True)
    target = Path(args.output or (Path(cfg.output_dir) / "renders" / f"{Path(args.person).stem}-tryon.png"))
    target.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(target.suffix or ".png", out)
    if not ok:
        print("error: encode failed", file=sys.stderr)
        return 1
    buf.tofile(str(target))
    print(
        f"person={stats.person} garment={stats.garment} "
        f"infer={stats.infer_ms:.0f}ms warp={stats.warp_ms:.1f}ms blend={stats.blend_ms:.1f}ms"
    )
    print(f"wrote {target}")
    return 0 if stats.person else 3


def cmd_video(args: argparse.Namespace, cfg: Config) -> int:
    """Render a try-on over every frame of a video file into a new mp4.

    Defaults to the fast quality mode because offline rendering only needs the
    output to look right at playback speed, and reports progress every 25 frames.
    """
    if not args.input or not args.garment:
        print("error: --input and --garment are required", file=sys.stderr)
        return 2
    cfg.live.quality_mode = args.quality or "fast"
    pipeline = TryOnPipeline(cfg)
    garment = garment_from_file(args.garment, garment_type=args.type, config=cfg.garment)
    pipeline.library.add(garment)
    pipeline.library.select(garment.id)
    print(f"garment: {garment.name} [{garment.type.value}]")

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"error: cannot open {args.input}", file=sys.stderr)
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = args.output or str(Path(cfg.output_dir) / "renders" / f"{Path(args.input).stem}-tryon.mp4")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    # mp4v is the MPEG-4 codec shipped with OpenCV; it needs no external binary.
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        print("error: cannot open output writer", file=sys.stderr)
        return 1

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    index = 0
    processed = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            index += 1
            out, stats = pipeline.process(frame)
            if stats.person:
                processed += 1
            writer.write(out)
            if index % 25 == 0:
                bar = f"{index}/{total}" if total else str(index)
                print(f"  {bar} frames, {processed} with try-on", flush=True)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        # Always release the handles, even after Ctrl-C, so the partial mp4 is
        # finalised instead of being left truncated.
        cap.release()
        writer.release()
    print(f"wrote {out_path} ({index} frames, {processed} with a person)")
    return 0


def cmd_weights(args: argparse.Namespace, cfg: Config) -> int:
    """Download segmentation/pose weights via scripts/download_weights.py."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from download_weights import ensure

    names = args.names or [
        f"yolo11{args.size}-seg.pt",
        f"yolo11{args.size}-pose.pt",
    ]
    ok = all(ensure(n, args.force) for n in names)
    _print_backends(cfg)
    return 0 if ok else 1


def cmd_train(args: argparse.Namespace, cfg: Config) -> int:
    """Fine-tune the segmentation model via scripts/train_seg.py."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from train_seg import run_training
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return run_training(args)


def cmd_prepare(args: argparse.Namespace, cfg: Config) -> int:
    """Build a clothing-segmentation dataset via scripts/prepare_dataset.py."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        import prepare_dataset
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return prepare_dataset.main(args)


def cmd_save_config(args: argparse.Namespace, cfg: Config) -> int:
    """Write the current configuration to disk."""
    path = save_config(cfg, args.path)
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the full argparse tree, including the per-command help text."""
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="ClothChanger - live virtual try-on with YOLO segmentation and pose warping",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python run.py serve                     start the live web UI on camera 0\n"
            "  python run.py serve --source demo       run without a camera\n"
            "  python run.py image --person me.jpg --garment shirt.png\n"
            "  python run.py video --input clip.mp4 --garment shirt.png\n"
            "  python run.py sources                   find working cameras\n"
        ),
    )
    parser.add_argument("--config", default=None, help="path to config.json")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("serve", help="start the live web UI (default)")
    p.add_argument("--source", default=None, help="camera index, video path, stream url, or 'demo'")
    p.add_argument("--quality", choices=["fast", "balanced", "quality"], default=None)
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("info", help="show available backends and config")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("sources", help="probe camera indexes")
    p.set_defaults(func=cmd_sources)

    p = sub.add_parser("image", help="try a garment on a still image")
    p.add_argument("--person", required=True, help="photo of a person")
    p.add_argument("--garment", required=True, help="photo of the clothing item")
    p.add_argument("--type", default=None, choices=["upper", "lower", "dress", "outer", "full"])
    p.add_argument("--output", default=None)
    p.set_defaults(func=cmd_image)

    p = sub.add_parser("video", help="try a garment on a video file")
    p.add_argument("--input", required=True)
    p.add_argument("--garment", required=True)
    p.add_argument("--type", default=None, choices=["upper", "lower", "dress", "outer", "full"])
    p.add_argument("--output", default=None)
    p.add_argument("--quality", choices=["fast", "balanced", "quality"], default="fast")
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("weights", help="download YOLO weights")
    p.add_argument("--size", choices=["n", "s"], default="n")
    p.add_argument("--force", action="store_true")
    p.add_argument("names", nargs="*")
    p.set_defaults(func=cmd_weights)

    p = sub.add_parser("train", help="fine-tune the segmentation model")
    p.add_argument("--data", required=False, help="dataset yaml (from prepare)")
    p.add_argument("--model", default=None, help="base weights to start from")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--name", default="clothseg")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("prepare", help="build a clothing-segmentation dataset")
    p.add_argument("--source", default=None, help="folder of person images")
    p.add_argument("--out", default=None, help="output dataset folder")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("save-config", help="write current config to config.json")
    p.add_argument("--path", default=None)
    p.set_defaults(func=cmd_save_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` (defaulting to ``sys.argv[1:]``), dispatch, return an exit code.

    With no sub-command the ``serve`` command is assumed, so a bare
    ``python run.py`` opens the web UI. Ctrl-C is translated to the conventional
    exit code 130.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "command", None):
        args = parser.parse_args(["serve"])

    cfg = load_config(args.config)
    try:
        return int(args.func(args, cfg) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
