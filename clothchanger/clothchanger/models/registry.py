from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from ..config import MODELS_DIR

SEG_CANDIDATES = [
    "clothseg.pt",
    "clothseg-seg.pt",
    "yolo11n-seg.pt",
    "yolov8n-seg.pt",
    "yolo11s-seg.pt",
    "yolov8s-seg.pt",
]

POSE_CANDIDATES = [
    "clothpose.pt",
    "clothpose-pose.pt",
    "yolo11n-pose.pt",
    "yolov8n-pose.pt",
    "yolo11s-pose.pt",
    "yolov8s-pose.pt",
]

SEG_REMOTE = {
    "yolo11n-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt",
    "yolo11s-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt",
    "yolov8n-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-seg.pt",
    "yolov8s-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s-seg.pt",
}

POSE_REMOTE = {
    "yolo11n-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt",
    "yolo11s-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt",
    "yolov8n-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-pose.pt",
    "yolov8s-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s-pose.pt",
}


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


class ModelRegistry:
    """Locates model weights, preferring fine-tuned local checkpoints."""

    def __init__(self, models_dir: Path | str | None = None) -> None:
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def find_local(self, candidates: list[str]) -> Path | None:
        for name in candidates:
            path = self.models_dir / name
            if path.is_file() and path.stat().st_size > 0:
                return path
        return None

    def is_finetuned(self, path: Path | None) -> bool:
        if path is None:
            return False
        return path.name.startswith("cloth")

    def resolve_seg(self, explicit: str = "") -> Path | None:
        if explicit:
            path = Path(explicit)
            if path.is_file():
                return path
        return self.find_local(SEG_CANDIDATES)

    def resolve_pose(self, explicit: str = "") -> Path | None:
        if explicit:
            path = Path(explicit)
            if path.is_file():
                return path
        return self.find_local(POSE_CANDIDATES)

    def fetch_seg(self, name: str = "yolo11n-seg.pt") -> Path | None:
        return self._fetch(name, SEG_REMOTE)

    def fetch_pose(self, name: str = "yolo11n-pose.pt") -> Path | None:
        return self._fetch(name, POSE_REMOTE)

    def _fetch(self, name: str, table: dict[str, str]) -> Path | None:
        target = self.models_dir / name
        if target.is_file() and target.stat().st_size > 0:
            return target
        url = table.get(name)
        if not url:
            return None
        try:
            import urllib.request

            tmp = target.with_suffix(target.suffix + ".part")
            print(f"[registry] downloading {name} ...")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, target)
            print(f"[registry] saved {target}")
            return target
        except Exception as exc:
            print(f"[registry] download failed for {name}: {exc}")
            return None


def backend_report(config=None) -> dict:
    registry = ModelRegistry()
    seg = registry.resolve_seg(getattr(config, "seg_weights", "") if config else "")
    pose = registry.resolve_pose(getattr(config, "pose_weights", "") if config else "")
    torch_ok = has_module("torch")
    device = "cpu"
    gpu_name = ""
    vram_gb = 0.0
    if torch_ok:
        import torch

        if torch.cuda.is_available():
            device = "cuda:0"
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / 1e9, 2)
    return {
        "ultralytics": has_module("ultralytics"),
        "torch": torch_ok,
        "torchvision": has_module("torchvision"),
        "rembg": has_module("rembg"),
        "onnxruntime": has_module("onnxruntime"),
        "transformers": has_module("transformers"),
        "device": device,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "seg_weights": str(seg) if seg else None,
        "seg_finetuned": registry.is_finetuned(seg),
        "pose_weights": str(pose) if pose else None,
        "pose_finetuned": registry.is_finetuned(pose),
    }
