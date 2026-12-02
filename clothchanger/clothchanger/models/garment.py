from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from ..config import GarmentConfig
from .matting import extract_matte


class GarmentType(str, Enum):
    UPPER = "upper"
    LOWER = "lower"
    DRESS = "dress"
    OUTER = "outer"
    FULL = "full"

    @classmethod
    def coerce(cls, value: str | None, fallback: "GarmentType" = None) -> "GarmentType":
        if value:
            try:
                return cls(str(value).lower())
            except ValueError:
                pass
        return fallback or cls.UPPER


@dataclass
class Garment:
    id: str
    name: str
    type: GarmentType
    rgba: np.ndarray
    alpha: np.ndarray
    rgb: np.ndarray
    path: str | None = None
    source_shape: tuple[int, int] = (0, 0)
    row_span: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    shoulder_width: float = 0.0
    anchor_ratio: float = 0.18
    tags: list[str] = field(default_factory=list)

    @property
    def height(self) -> int:
        return int(self.rgba.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgba.shape[1])

    @property
    def aspect(self) -> float:
        return self.width / max(1, self.height)

    def scaled(self, height: int) -> "Garment":
        if height == self.height:
            return self
        scale = height / self.height
        width = max(1, int(round(self.width * scale)))
        rgba = cv2.resize(self.rgba, (width, height), interpolation=cv2.INTER_AREA)
        if self.row_span.shape[0] > 0:
            span = self.row_span * float(scale)
        else:
            span = _row_span(rgba[:, :, 3])
        return Garment(
            id=self.id,
            name=self.name,
            type=self.type,
            rgba=rgba,
            alpha=rgba[:, :, 3].copy(),
            rgb=rgba[:, :, :3].copy(),
            path=self.path,
            source_shape=self.source_shape,
            row_span=span,
            shoulder_width=self.shoulder_width * scale,
            anchor_ratio=self.anchor_ratio,
            tags=self.tags,
        )

    def ensure_span(self) -> np.ndarray:
        if self.row_span.shape[0] != self.height:
            self.row_span = _row_span(self.alpha)
        return self.row_span

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type.value,
            "width": self.width,
            "height": self.height,
            "shoulder_width": round(float(self.shoulder_width), 2),
            "path": self.path,
            "tags": self.tags,
        }


def _row_span(alpha: np.ndarray) -> np.ndarray:
    h, w = alpha.shape[:2]
    span = np.zeros((h, 2), np.float32)
    binary = alpha > 64
    for y in range(h):
        cols = np.where(binary[y])[0]
        if len(cols):
            span[y, 0] = cols[0]
            span[y, 1] = cols[-1] + 1
        else:
            span[y, 0] = np.nan
            span[y, 1] = np.nan
    prev_left, prev_right = 0.0, float(w)
    for y in range(h):
        if np.isnan(span[y, 0]):
            span[y, 0] = prev_left
            span[y, 1] = prev_right
        else:
            prev_left, prev_right = span[y, 0], span[y, 1]
    for y in range(h - 1, -1, -1):
        if np.isnan(span[y, 0]):
            span[y, 0] = prev_left
            span[y, 1] = prev_right
    return span


def _has_leg_gap(binary: np.ndarray, top: int, bottom: int) -> bool:
    """True when the lower part splits into two columns (trousers, not a skirt)."""
    span = bottom - top
    if span < 40:
        return False
    y0 = int(top + 0.55 * span)
    y1 = int(top + 0.95 * span)
    rows = binary[y0:y1]
    if rows.shape[0] < 5:
        return False
    profile = rows.mean(axis=0) < 0.35
    cols = np.where(binary[y1 - 1])[0] if binary[y1 - 1].any() else np.array([])
    if cols.size < 8:
        return False
    left = cols[0]
    right = cols[-1]
    inner = profile[left + 2 : right - 2]
    if inner.size < 6:
        return False
    return bool(inner.mean() > 0.28)


def guess_type(mask: np.ndarray) -> GarmentType:
    h, w = mask.shape[:2]
    if h == 0 or w == 0:
        return GarmentType.UPPER
    binary = mask > 64
    ys = np.where(binary.any(axis=1))[0]
    if len(ys) == 0:
        return GarmentType.UPPER
    top, bottom = int(ys[0]), int(ys[-1])
    height = max(1, bottom - top)
    aspect = w / max(1.0, float(height))

    def width_at(fraction: float) -> float:
        y = int(np.clip(top + fraction * height, 0, h - 1))
        cols = np.where(binary[y])[0]
        return float(cols[-1] - cols[0] + 1) if len(cols) else 0.0

    w_top = width_at(0.12)
    w_bottom = width_at(0.92)
    if w_top <= 0:
        w_top = width_at(0.25)
    if w_bottom <= 0:
        w_bottom = width_at(0.75)
    if w_top <= 0 or w_bottom <= 0:
        return GarmentType.UPPER

    flare = w_bottom / max(1.0, w_top)
    coverage_top = w_top / max(1.0, float(w))
    leg_gap = _has_leg_gap(binary, top, bottom)

    if leg_gap and flare < 1.6:
        return GarmentType.LOWER

    if aspect < 0.8 or height / max(1.0, w) > 1.6:
        return GarmentType.DRESS if flare > 1.4 else GarmentType.LOWER

    if flare > 1.5 and coverage_top < 0.75:
        return GarmentType.DRESS

    if coverage_top > 0.78:
        return GarmentType.OUTER if height / max(1.0, w) > 1.35 else GarmentType.UPPER

    return GarmentType.UPPER


def garment_from_array(
    image_bgr: np.ndarray,
    name: str,
    garment_type: str | None = None,
    config: GarmentConfig | None = None,
    path: str | None = None,
    alpha: np.ndarray | None = None,
) -> Garment:
    config = config or GarmentConfig()

    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    if image_bgr.shape[2] == 4:
        channel = image_bgr[:, :, 3].copy()
        if int(channel.max()) > 0 and int(channel.min()) < 250:
            alpha = channel
        image_bgr = image_bgr[:, :, :3].copy()

    source_shape = (image_bgr.shape[0], image_bgr.shape[1])

    if alpha is None:
        alpha, _ = extract_matte(image_bgr, config)
    elif int(alpha.min()) > 250 and int(alpha.max()) > 250:
        alpha, _ = extract_matte(image_bgr, config)

    ys, xs = np.where(alpha > 24)
    if len(ys) == 0:
        alpha = np.full(alpha.shape, 255, np.uint8)
        ys, xs = np.where(alpha > 24)
    pad = 2
    y0 = max(0, ys.min() - pad)
    y1 = min(image_bgr.shape[0], ys.max() + 1 + pad)
    x0 = max(0, xs.min() - pad)
    x1 = min(image_bgr.shape[1], xs.max() + 1 + pad)

    rgb = image_bgr[y0:y1, x0:x1].copy()
    a = alpha[y0:y1, x0:x1].copy()

    target_h = max(64, int(config.target_height))
    if rgb.shape[0] > target_h:
        scale = target_h / rgb.shape[0]
        new_size = (max(1, int(round(rgb.shape[1] * scale))), target_h)
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, new_size, interpolation=cv2.INTER_AREA)

    a = cv2.GaussianBlur(a, (3, 3), 0)
    rgba = np.dstack([rgb, a]).astype(np.uint8)

    span = _row_span(a)
    anchor_y = int(np.clip(0.18 * a.shape[0], 0, a.shape[0] - 1))
    left = span[anchor_y, 0]
    right = span[anchor_y, 1]
    shoulder = float(max(1.0, right - left))
    if shoulder < a.shape[1] * 0.12:
        shoulder = float(a.shape[1] * 0.55)

    resolved_type = (
        GarmentType.coerce(garment_type) if garment_type else guess_type(a)
    )

    return Garment(
        id=uuid.uuid4().hex[:12],
        name=name or Path(path).name if path else (name or "garment"),
        type=resolved_type,
        rgba=rgba,
        alpha=a,
        rgb=rgb,
        path=path,
        source_shape=source_shape,
        row_span=span,
        shoulder_width=shoulder,
        anchor_ratio=0.18,
    )


def garment_from_file(
    path: str | Path,
    name: str | None = None,
    garment_type: str | None = None,
    config: GarmentConfig | None = None,
) -> Garment:
    path = Path(path)
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return garment_from_array(
        image,
        name=name or path.stem,
        garment_type=garment_type,
        config=config,
        path=str(path),
    )


class GarmentLibrary:
    """Thread-safe store of loaded garments with an LRU-ish cache."""

    def __init__(self, config: GarmentConfig | None = None, directory: str | Path | None = None):
        self.config = config or GarmentConfig()
        self.directory = Path(directory) if directory else None
        self._items: dict[str, Garment] = {}
        self._order: list[str] = []
        self._scaled: dict[tuple[str, int], Garment] = {}
        self._lock = threading.RLock()
        self.active_id: str | None = None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.autoload()

    def autoload(self) -> int:
        if not self.directory:
            return 0
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        loaded = 0
        for path in sorted(self.directory.iterdir()):
            if path.suffix.lower() not in exts:
                continue
            try:
                self.add(garment_from_file(path, config=self.config))
                loaded += 1
            except Exception as exc:
                print(f"[library] skipped {path.name}: {exc}")
        return loaded

    def add(self, garment: Garment) -> Garment:
        with self._lock:
            self._items[garment.id] = garment
            self._order.append(garment.id)
            while len(self._order) > max(1, self.config.cache_size):
                stale = self._order.pop(0)
                self._items.pop(stale, None)
                if self.active_id == stale:
                    self.active_id = self._order[0] if self._order else None
            if self.active_id is None:
                self.active_id = garment.id
        return garment

    def add_from_bytes(
        self,
        data: bytes,
        name: str = "upload",
        garment_type: str | None = None,
        persist: bool = False,
    ) -> Garment:
        buf = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("unsupported or corrupt image data")
        garment = garment_from_array(image, name=name, garment_type=garment_type, config=self.config)
        if persist and self.directory:
            safe = "".join(c for c in Path(name).stem if c.isalnum() or c in "-_ ")[:48] or "garment"
            target = self.directory / f"{safe}_{garment.id}.png"
            cv2.imwrite(str(target), garment.rgba)
            garment.path = str(target)
        return self.add(garment)

    def get(self, garment_id: str, height: int | None = None) -> Garment | None:
        with self._lock:
            garment = self._items.get(garment_id)
            if garment is None:
                return None
            if height is None:
                return garment
            key = (garment_id, height)
            cached = self._scaled.get(key)
            if cached is None:
                cached = garment.scaled(height)
                self._scaled[key] = cached
                if len(self._scaled) > self.config.cache_size * 2:
                    self._scaled.pop(next(iter(self._scaled)))
            return cached

    def active(self, height: int | None = None) -> Garment | None:
        with self._lock:
            if self.active_id is None:
                return None
            return self.get(self.active_id, height)

    def select(self, garment_id: str) -> bool:
        with self._lock:
            if garment_id in self._items:
                self.active_id = garment_id
                return True
            return False

    def remove(self, garment_id: str) -> bool:
        with self._lock:
            if garment_id not in self._items:
                return False
            garment = self._items.pop(garment_id)
            if garment_id in self._order:
                self._order.remove(garment_id)
            for key in [k for k in self._scaled if k[0] == garment_id]:
                self._scaled.pop(key, None)
            if self.active_id == garment_id:
                self.active_id = self._order[0] if self._order else None
            if garment.path and Path(garment.path).exists():
                try:
                    Path(garment.path).unlink()
                except OSError:
                    pass
            return True

    def list(self) -> list[dict]:
        with self._lock:
            return [
                {**self._items[gid].to_dict(), "active": gid == self.active_id}
                for gid in self._order
                if gid in self._items
            ]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._order.clear()
            self._scaled.clear()
            self.active_id = None
