from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"


@dataclass
class ModelConfig:
    seg_weights: str = ""
    pose_weights: str = ""
    seg_imgsz: int = 640
    pose_imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.45
    device: str = "auto"
    max_det: int = 8
    prefer_ultralytics: bool = True

    def resolve_device(self) -> str:
        if self.device and self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


@dataclass
class GarmentConfig:
    matting_backend: str = "auto"
    target_height: int = 1024
    cache_size: int = 32
    default_type: str = "upper"


@dataclass
class WarpConfig:
    shoulder_pad: float = 0.06
    hem_overshoot: float = 0.12
    sleeve_gain: float = 0.55
    silhouette_follow: float = 0.75
    vertical_fit: float = 0.7
    wrinkle_strength: float = 0.35
    wrinkle_scale: float = 0.055
    temporal_smoothing: float = 0.35
    scale: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0


@dataclass
class BlendConfig:
    feather: int = 9
    color_transfer: float = 0.55
    shading_transfer: float = 0.65
    shading_blur: int = 41
    opacity: float = 1.0
    mask_erode: int = 2
    occlude: float = 1.0
    occlude_blur: float = 0.06
    occlude_feather: int = 15


@dataclass
class LiveConfig:
    source: str = "0"
    width: int = 1280
    height: int = 720
    fps: int = 30
    infer_every: int = 1
    fast_imgsz: int = 416
    quality_imgsz: int = 640
    jpeg_quality: int = 80
    quality_mode: str = "balanced"
    max_stream_fps: int = 30
    mirror: bool = True


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    open_browser: bool = True


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    garment: GarmentConfig = field(default_factory=GarmentConfig)
    warp: WarpConfig = field(default_factory=WarpConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    output_dir: str = str(ROOT / "output")
    garment_dir: str = str(ASSETS_DIR / "garments")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            value = data.get(f.name)
            if isinstance(value, dict):
                kwargs[f.name] = _build_section(f.name, value)
            elif value is not None:
                kwargs[f.name] = value
        return cls(**kwargs)


_SECTIONS = {
    "model": ModelConfig,
    "garment": GarmentConfig,
    "warp": WarpConfig,
    "blend": BlendConfig,
    "live": LiveConfig,
    "server": ServerConfig,
}


def _build_section(name: str, values: dict[str, Any]):
    section_cls = _SECTIONS[name]
    valid = {f.name for f in fields(section_cls)}
    return section_cls(**{k: v for k, v in values.items() if k in valid})


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    if path is None:
        path = ROOT / "config.json"
    path = Path(path)
    if not path.exists():
        return Config()
    with open(path, "r", encoding="utf-8") as fh:
        return Config.from_dict(json.load(fh))


def save_config(cfg: Config, path: str | os.PathLike[str] | None = None) -> Path:
    if path is None:
        path = ROOT / "config.json"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
    return path
