"""Garment matting: cut a garment out of a product photo.

This is the first thing that happens to a garment before it can be worn. The
extractor returns a uint8 alpha mask at the original image size; the garment
loader then crops to it, rescales it and measures the silhouette.

Backends, cheapest first: an alpha channel already present in the file (handled
by the caller), rembg if it is installed, SAM when explicitly requested, and
otherwise a plain-background flood fill refined with GrabCut. A single
:class:`MatteExtractor` is cached per backend name in :data:`SESSION_CACHE`
because loading rembg/SAM sessions is expensive.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from ..config import GarmentConfig
from .registry import has_module

# Backend name -> MatteExtractor, so a session is loaded at most once per process.
SESSION_CACHE: dict[str, object] = {}

# LAB-space distance used by the flood fill: how far a pixel may differ from the
# estimated background colour and still count as background.
UNIFORM_TOLERANCE = 26.0
# If the border pixels are more spread out than this, there is no plain
# background to flood fill and GrabCut's rectangle initialisation is used.
MAX_UNIFORM_SPREAD = 46.0


def _border_pixels(image_bgr: np.ndarray) -> np.ndarray:
    """Sample a thin band around all four edges, as an (N, 3) array.

    The border is the best guess at "background" for a product photo, and it is
    sampled rather than taken exhaustively to keep the estimate cheap.
    """
    h, w = image_bgr.shape[:2]
    band = max(1, int(min(h, w) * 0.012))
    parts = [
        image_bgr[:band, :, :].reshape(-1, 3),
        image_bgr[-band:, :, :].reshape(-1, 3),
        image_bgr[:, :band, :].reshape(-1, 3),
        image_bgr[:, -band:, :].reshape(-1, 3),
    ]
    return np.concatenate(parts, axis=0)


def _uniform_background_mask(image_bgr: np.ndarray) -> np.ndarray | None:
    """Flood-fill a plain studio/product background away from the borders.

    Returns a 0/255 mask marking background pixels, or None when the image has
    no plausibly uniform background (busy scene, gradient, strong vignette).
    Working in CIELAB means the tolerance behaves like a perceptual colour
    distance rather than a raw BGR one.
    """
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = _border_pixels(lab)
    median = np.median(border, axis=0)
    # 92nd percentile of the distance to the median colour: robust against a few
    # off-colour border pixels (a logo, a shadow in one corner).
    spread = float(np.percentile(np.linalg.norm(border - median, axis=1), 92))
    if spread > MAX_UNIFORM_SPREAD:
        return None

    marker = np.zeros((h + 2, w + 2), np.uint8)
    flood = lab.copy()
    seeds: list[tuple[int, int]] = []
    # Seed every ~4% of the way along each edge: one flood fill per seed, so a
    # handful of seeds cover the background without a full-image scan.
    step = max(2, int(min(h, w) * 0.04))
    for x in range(0, w, step):
        seeds.append((x, 0))
        seeds.append((x, h - 1))
    for y in range(0, h, step):
        seeds.append((0, y))
        seeds.append((w - 1, y))
    if not seeds:
        return None

    diff = (UNIFORM_TOLERANCE, UNIFORM_TOLERANCE, UNIFORM_TOLERANCE)
    # The mask flag makes floodFill paint into `marker` (offset by the 1px
    # padding implied by FLOODFILL_MASK_ONLY) instead of into the colour image.
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    filled_any = False
    for seed in seeds:
        color = flood[seed[1], seed[0]]
        # Skip seeds that are not actually background coloured (the garment may
        # touch the edge of the frame).
        if float(np.linalg.norm(color - median)) > spread + 8.0:
            continue
        cv2.floodFill(flood.copy(), marker, seed, 0, diff, diff, flags)
        filled_any = True

    if not filled_any:
        return None
    background = marker[1:-1, 1:-1] > 0
    coverage = float(background.mean())
    # Almost nothing or almost everything: the fill did not find a background.
    if coverage < 0.08 or coverage > 0.97:
        return None
    return background.astype(np.uint8) * 255


def _grabcut_refine(image_bgr: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Refine a coarse background mask with GrabCut and return the foreground.

    GrabCut is initialised with a mask (not a rectangle): background and
    probable background come from the flood fill, everything else starts as
    probable foreground, and a thin image border is pinned to definite
    background. Three iterations are enough for this kind of clean-up and keep
    the cost predictable.
    """
    h, w = image_bgr.shape[:2]
    gc = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    gc[background > 0] = cv2.GC_PR_BGD
    border = max(1, int(min(h, w) * 0.01))
    gc[:border, :] = cv2.GC_BGD
    gc[-border:, :] = cv2.GC_BGD
    gc[:, :border] = cv2.GC_BGD
    gc[:, -border:] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(image_bgr, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    except Exception:
        # GrabCut needs at least a few foreground pixels; fall back to the flood
        # fill result inverted into a foreground mask.
        return (background == 0).astype(np.uint8) * 255
    return np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


class MatteExtractor:
    """Cut a garment out of its photo.

    Backends, in preference order: rembg (if installed), an alpha channel already
    present in the file, plain-background flood fill refined with GrabCut, and SAM
    only when explicitly requested (its weights are a large download).
    """

    def __init__(self, config: GarmentConfig | None = None) -> None:
        """Select the backend named by ``config.matting_backend``."""
        self.config = config or GarmentConfig()
        self.requested = (self.config.matting_backend or "auto").lower()
        self.backend_name = "floodfill+grabcut"
        self._rembg_session = None
        self._sam = None
        self._sam_processor = None
        self._init_backend()

    def _init_backend(self) -> None:
        """Probe the optional backends and settle on the best available one."""
        if self.requested in ("rembg", "auto") and has_module("rembg"):
            if self._probe_rembg():
                return
        if self.requested == "sam":
            if self._probe_sam():
                return
            print("[matting] SAM requested but unavailable; using flood fill + GrabCut")
        self.backend_name = "floodfill+grabcut"

    def _probe_rembg(self) -> bool:
        """Create a rembg session; True on success.

        The model name can be overridden with ``CLOTHCHANGER_REMBG_MODEL``
        (default ``u2net``).
        """
        try:
            from rembg import new_session

            name = os.environ.get("CLOTHCHANGER_REMBG_MODEL", "u2net")
            self._rembg_session = new_session(name)
            if self._rembg_session is not None:
                self.backend_name = "rembg:" + name
                return True
        except Exception as exc:
            print(f"[matting] rembg unavailable ({exc})")
        return False

    def _probe_sam(self) -> bool:
        """Load a SAM model/processor; True on success.

        The checkpoint can be overridden with ``CLOTHCHANGER_SAM_MODEL``
        (default ``facebook/sam-vit-base``).
        """
        try:
            from transformers import SamModel, SamProcessor

            name = os.environ.get("CLOTHCHANGER_SAM_MODEL", "facebook/sam-vit-base")
            print(f"[matting] loading SAM ({name}) - this downloads several hundred MB once")
            self._sam = SamModel.from_pretrained(name)
            self._sam.eval()
            self._sam_processor = SamProcessor.from_pretrained(name)
            self.backend_name = "sam:" + name
            return True
        except Exception as exc:
            print(f"[matting] SAM unavailable ({exc})")
            self._sam = None
            self._sam_processor = None
            return False

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return the alpha matte for ``image_bgr`` as a cleaned uint8 mask."""
        if self.backend_name.startswith("rembg"):
            alpha = self._rembg(image_bgr)
        elif self.backend_name.startswith("sam"):
            alpha = self._sam_matting(image_bgr)
        else:
            alpha = self._plain_background(image_bgr)
        return self._refine(alpha)

    def _rembg(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run rembg and keep the alpha channel of its RGBA output."""
        from rembg import remove

        rgba = remove(image_bgr, session=self._rembg_session)
        if rgba.ndim == 2:
            return rgba.astype(np.uint8)
        return rgba[:, :, 3].astype(np.uint8)

    def _plain_background(self, image_bgr: np.ndarray) -> np.ndarray:
        """Flood fill + GrabCut when possible, plain GrabCut otherwise."""
        background = _uniform_background_mask(image_bgr)
        if background is None:
            return self._grabcut_rect(image_bgr)
        return _grabcut_refine(image_bgr, background)

    def _sam_matting(self, image_bgr: np.ndarray) -> np.ndarray:
        """Prompt SAM with a 3x3 grid of points and keep the best-scoring mask.

        The grid lands on the garment for any centred product photo, and SAM's
        own IoU prediction picks the mask that actually segments the object
        instead of a part of it.
        """
        try:
            import torch
            from PIL import Image

            h, w = image_bgr.shape[:2]
            pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            grid_x = [int(w * f) for f in (0.35, 0.5, 0.65)]
            grid_y = [int(h * f) for f in (0.3, 0.5, 0.7)]
            points = [[[x, y] for x in grid_x for y in grid_y]]
            inputs = self._sam_processor(pil, input_points=points, return_tensors="pt")
            with torch.inference_mode():
                outputs = self._sam(**inputs)
            masks = self._sam_processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )[0]
            # pred_masks has one mask per point prompt; iou_scores ranks them.
            scores = outputs.iou_scores.cpu().numpy().reshape(-1)
            best = int(np.argmax(scores))
            flat = masks.reshape(-1, masks.shape[-2], masks.shape[-1])[best].numpy()
            return (flat > 0.0).astype(np.uint8) * 255
        except Exception as exc:
            print(f"[matting] SAM inference failed ({exc}); using flood fill + GrabCut")
            return self._plain_background(image_bgr)

    def _grabcut_rect(self, image_bgr: np.ndarray) -> np.ndarray:
        """Last-resort matting: GrabCut from a rectangle inset from the border."""
        h, w = image_bgr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        border = max(2, int(min(h, w) * 0.02))
        rect = (border, border, w - 2 * border, h - 2 * border)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(image_bgr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
            return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            # If even that fails, assume the whole photo is the garment.
            return np.full((h, w), 255, np.uint8)

    def _refine(self, alpha: np.ndarray) -> np.ndarray:
        """Clean a raw matte: morphology, largest component, edge softening.

        The largest-component step removes detached blobs (a shadow, a hanger,
        a reflection) by dilating the kept blob before masking, so thin parts
        such as straps that were briefly disconnected survive.
        """
        if alpha.dtype != np.uint8:
            alpha = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
        h, w = alpha.shape[:2]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel)
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)

        num, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 60).astype(np.uint8), 8)
        if num > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best = 1 + int(np.argmax(areas))
            keep = (labels == best).astype(np.uint8) * 255
            keep = cv2.dilate(keep, kernel, iterations=2)
            alpha = np.where(keep > 0, alpha, 0).astype(np.uint8)

        coverage = float((alpha > 60).mean())
        # An empty or essentially full-frame matte means the backend failed;
        # treat the whole image as the garment rather than producing nothing.
        if alpha.max() < 32 or coverage > 0.985:
            alpha = np.full((h, w), 255, np.uint8)

        alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
        return alpha


def extract_matte(
    image_bgr: np.ndarray, config: GarmentConfig | None = None
) -> tuple[np.ndarray, str]:
    """Return ``(alpha, backend_name)`` for ``image_bgr``.

    Extractors are cached per backend name, so the (potentially slow) session
    setup happens once per process instead of once per garment.
    """
    backend = (config.matting_backend if config else "auto") or "auto"
    if backend not in SESSION_CACHE:
        SESSION_CACHE[backend] = MatteExtractor(config)
    extractor = SESSION_CACHE[backend]
    return extractor.extract(image_bgr), extractor.backend_name
