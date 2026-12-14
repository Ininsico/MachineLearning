"""Typed configuration for the live virtual try-on pipeline.

Each stage of the pipeline owns one dataclass here: model backends
(:class:`ModelConfig`), garment matting and caching (:class:`GarmentConfig`),
pose-driven placement (:class:`WarpConfig`), compositing (:class:`BlendConfig`),
capture/streaming (:class:`LiveConfig`) and the HTTP server
(:class:`ServerConfig`). They are bundled into a single :class:`Config` object
that the CLI, the FastAPI service and :class:`~clothchanger.pipeline.TryOnPipeline`
all share, so a value edited in the web UI is seen by the very next frame.

``config.json`` at the repository root is the on-disk form of that object:
:func:`load_config` reads it (falling back to defaults when it is missing) and
:func:`save_config` writes the current values back.
"""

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
    """Settings shared by the segmentation and pose backends.

    ``seg_weights`` / ``pose_weights`` are explicit weight paths; when empty the
    model registry falls back to a fine-tuned checkpoint in ``models/`` and then
    to a stock YOLO download. ``imgsz``, ``conf`` and ``iou`` control the
    inference letterbox size and the detector's confidence/NMS thresholds.
    """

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
        """Return the torch device string to run the models on.

        ``"auto"`` (the default) picks CUDA when torch reports a GPU, otherwise
        CPU. Any explicit device string is passed through untouched, and a
        missing/broken torch install degrades to CPU instead of raising.
        """
        if self.device and self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


@dataclass
class GarmentConfig:
    """How garment photos are cut out, resized and cached.

    ``matting_backend`` is ``auto``/``rembg``/``sam``; ``target_height`` is the
    working resolution the garment is normalised to; ``cache_size`` bounds the
    in-memory garment store.
    """

    matting_backend: str = "auto"
    target_height: int = 1024
    cache_size: int = 32
    default_type: str = "upper"


@dataclass
class WarpConfig:
    """Knobs for pose-driven garment placement and mesh-free warping.

    The first block tunes *where* the garment lands (padding past the shoulders,
    hem overshoot, sleeve flare, how strongly the warp follows the person
    silhouette, and how much the fitted height is forced onto the body). The
    second block tunes the fabric look (wrinkles) and temporal stability.
    ``scale`` / ``offset_x`` / ``offset_y`` are user nudges on top of the
    automatic fit.
    """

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
    """Compositing settings: mask softening, relighting and body occlusion.

    ``feather``/``mask_erode`` shape the garment edge, ``shading_transfer`` and
    ``color_transfer`` match the scene lighting and exposure, and the
    ``occlude*`` values control how strongly the original clothing under the new
    garment is flattened out before compositing.
    """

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
    """Capture and streaming settings for :class:`~clothchanger.pipeline.LiveRunner`.

    ``source`` is a camera index, video path, stream URL or ``demo``.
    ``infer_every`` skips segmentation on intermediate frames (the last result
    is reused) and ``quality_mode`` selects which ``imgsz`` the segmenter runs
    at, which is the main speed/accuracy trade-off in the browser stream.
    """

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
    """Bind address for the FastAPI service and whether to open a browser."""

    host: str = "127.0.0.1"
    port: int = 8000
    open_browser: bool = True


@dataclass
class Config:
    """Root configuration object: one section per pipeline stage."""

    model: ModelConfig = field(default_factory=ModelConfig)
    garment: GarmentConfig = field(default_factory=GarmentConfig)
    warp: WarpConfig = field(default_factory=WarpConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    output_dir: str = str(ROOT / "output")
    garment_dir: str = str(ASSETS_DIR / "garments")

    def to_dict(self) -> dict[str, Any]:
        """Serialise the whole tree to plain dicts, ready for JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        """Rebuild a :class:`Config` from a (possibly partial) decoded JSON dict.

        Mapping values are handed to their section dataclass so nested sections
        are restored; scalars are copied as-is; absent keys keep their defaults.
        """
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            value = data.get(f.name)
            if isinstance(value, dict):
                kwargs[f.name] = _build_section(f.name, value)
            elif value is not None:
                kwargs[f.name] = value
        return cls(**kwargs)


# Section name -> dataclass, used to rebuild nested config blocks from JSON.
_SECTIONS = {
    "model": ModelConfig,
    "garment": GarmentConfig,
    "warp": WarpConfig,
    "blend": BlendConfig,
    "live": LiveConfig,
    "server": ServerConfig,
}


def _build_section(name: str, values: dict[str, Any]):
    """Instantiate section ``name`` from ``values``, dropping unknown keys.

    Filtering against the dataclass fields is what keeps an older or
    hand-edited ``config.json`` loadable after a setting is renamed or removed.
    """
    section_cls = _SECTIONS[name]
    valid = {f.name for f in fields(section_cls)}
    return section_cls(**{k: v for k, v in values.items() if k in valid})


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Read ``config.json`` (or ``path``) into a :class:`Config`.

    A missing file is not an error: the defaults from the dataclasses are
    returned, which is the first-run experience.
    """
    if path is None:
        path = ROOT / "config.json"
    path = Path(path)
    if not path.exists():
        return Config()
    with open(path, "r", encoding="utf-8") as fh:
        return Config.from_dict(json.load(fh))


def save_config(cfg: Config, path: str | os.PathLike[str] | None = None) -> Path:
    """Write ``cfg`` to ``path`` (default ``config.json``) and return the path."""
    if path is None:
        path = ROOT / "config.json"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
    return path
