"""Fetch YOLO weights for ClothChanger, trying mirrors until one works.

Usage:
    python scripts/download_weights.py                 # n-size (fast)
    python scripts/download_weights.py --size s        # larger, more accurate
    python scripts/download_weights.py --list          # show what is present
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

HF = "https://huggingface.co/Ultralytics/{repo}/resolve/main/{name}"
GH = "https://github.com/ultralytics/assets/releases/download/{tag}/{name}"

# Weight name -> mirror URLs, tried in order. Hugging Face first because it is
# usually faster, GitHub as the fallback.
CATALOG = {
    "yolo11n-seg.pt": [HF.format(repo="YOLO11", name="yolo11n-seg.pt"), GH.format(tag="v8.3.0", name="yolo11n-seg.pt")],
    "yolo11s-seg.pt": [HF.format(repo="YOLO11", name="yolo11s-seg.pt"), GH.format(tag="v8.3.0", name="yolo11s-seg.pt")],
    "yolo11n-pose.pt": [HF.format(repo="YOLO11", name="yolo11n-pose.pt"), GH.format(tag="v8.3.0", name="yolo11n-pose.pt")],
    "yolo11s-pose.pt": [HF.format(repo="YOLO11", name="yolo11s-pose.pt"), GH.format(tag="v8.3.0", name="yolo11s-pose.pt")],
}

DEFAULT = ["yolo11n-seg.pt", "yolo11n-pose.pt"]


def download(url: str, target: Path, timeout: float = 30.0) -> bool:
    """Stream ``url`` into ``target``; True when the file looks complete.

    The data is written to a ``.part`` file and only renamed into place once the
    download finished, so an interrupted transfer never leaves a truncated
    checkpoint that would later be loaded as if it were valid. Transfers smaller
    than ~100 kB are treated as an error page rather than a model.
    """
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as response, open(tmp, "wb") as fh:
            total = 0
            last = t0
            # Read in 256 kB chunks so progress can be reported without slowing
            # the transfer down.
            while True:
                chunk = response.read(262144)
                if not chunk:
                    break
                fh.write(chunk)
                total += len(chunk)
                now = time.time()
                if now - last >= 3.0:
                    rate = total / max(0.1, now - t0) / 1024
                    print(f"    {total/1e6:5.2f} MB  {rate:6.0f} kB/s", flush=True)
                    last = now
        if total < 100_000:
            raise ValueError(f"suspiciously small download ({total} bytes)")
        os.replace(tmp, target)
        print(f"  saved {target.name} ({total/1e6:.2f} MB in {time.time()-t0:.0f}s)", flush=True)
        return True
    except Exception as exc:
        print(f"  failed: {exc}", flush=True)
        # Never leave a partial file behind: a 0-byte .part would be ignored by
        # the registry, but a stale one is just confusing.
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False


def ensure(name: str, force: bool = False) -> bool:
    """Make sure ``name`` exists in ``models/``, downloading it if necessary.

    An existing file larger than 100 kB is accepted as-is unless ``force`` is
    set. Returns False for an unknown name or when every mirror fails.
    """
    target = MODELS_DIR / name
    if target.is_file() and target.stat().st_size > 100_000 and not force:
        print(f"[ok] {name} already present ({target.stat().st_size/1e6:.2f} MB)", flush=True)
        return True
    urls = CATALOG.get(name)
    if not urls:
        print(f"[!!] unknown weights: {name}", flush=True)
        return False
    print(f"[->] {name}", flush=True)
    for url in urls:
        print(f"  trying {url.split('/')[2]}", flush=True)
        if download(url, target):
            return True
    return False


def main() -> int:
    """CLI: download the requested weights (or list what is already there)."""
    parser = argparse.ArgumentParser(description="Download ClothChanger model weights")
    parser.add_argument("--size", choices=["n", "s"], default="n")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if args.list:
        print(f"models dir: {MODELS_DIR}")
        for path in sorted(MODELS_DIR.glob("*.pt")):
            print(f"  {path.name:24} {path.stat().st_size/1e6:6.2f} MB")
        return 0

    # "-n-" in the default names is rewritten to the requested size.
    names = args.names or [n.replace("-n-", f"-{args.size}-") for n in DEFAULT]
    ok = all(ensure(n, args.force) for n in names)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
