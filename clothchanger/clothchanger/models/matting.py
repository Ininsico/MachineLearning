from __future__ import annotations

import os

import cv2
import numpy as np

from ..config import GarmentConfig
from .registry import has_module

SESSION_CACHE: dict[str, object] = {}

UNIFORM_TOLERANCE = 26.0
MAX_UNIFORM_SPREAD = 46.0


def _border_pixels(image_bgr: np.ndarray) -> np.ndarray:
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
    """Flood-fill a plain studio/product background away from the borders."""
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = _border_pixels(lab)
    median = np.median(border, axis=0)
    spread = float(np.percentile(np.linalg.norm(border - median, axis=1), 92))
    if spread > MAX_UNIFORM_SPREAD:
        return None

    marker = np.zeros((h + 2, w + 2), np.uint8)
    flood = lab.copy()
    seeds: list[tuple[int, int]] = []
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
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    filled_any = False
    for seed in seeds:
        color = flood[seed[1], seed[0]]
        if float(np.linalg.norm(color - median)) > spread + 8.0:
            continue
        cv2.floodFill(flood.copy(), marker, seed, 0, diff, diff, flags)
        filled_any = True

    if not filled_any:
        return None
    background = marker[1:-1, 1:-1] > 0
    coverage = float(background.mean())
    if coverage < 0.08 or coverage > 0.97:
        return None
    return background.astype(np.uint8) * 255


def _grabcut_refine(image_bgr: np.ndarray, background: np.ndarray) -> np.ndarray:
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
        return (background == 0).astype(np.uint8) * 255
    return np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


class MatteExtractor:
    """Cut a garment out of its photo.

    Backends, in preference order: rembg (if installed), an alpha channel already
    present in the file, plain-background flood fill refined with GrabCut, and SAM
    only when explicitly requested (its weights are a large download).
    """

    def __init__(self, config: GarmentConfig | None = None) -> None:
        self.config = config or GarmentConfig()
        self.requested = (self.config.matting_backend or "auto").lower()
        self.backend_name = "floodfill+grabcut"
        self._rembg_session = None
        self._sam = None
        self._sam_processor = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested in ("rembg", "auto") and has_module("rembg"):
            if self._probe_rembg():
                return
        if self.requested == "sam":
            if self._probe_sam():
                return
            print("[matting] SAM requested but unavailable; using flood fill + GrabCut")
        self.backend_name = "floodfill+grabcut"

    def _probe_rembg(self) -> bool:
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
        if self.backend_name.startswith("rembg"):
            alpha = self._rembg(image_bgr)
        elif self.backend_name.startswith("sam"):
            alpha = self._sam_matting(image_bgr)
        else:
            alpha = self._plain_background(image_bgr)
        return self._refine(alpha)

    def _rembg(self, image_bgr: np.ndarray) -> np.ndarray:
        from rembg import remove

        rgba = remove(image_bgr, session=self._rembg_session)
        if rgba.ndim == 2:
            return rgba.astype(np.uint8)
        return rgba[:, :, 3].astype(np.uint8)

    def _plain_background(self, image_bgr: np.ndarray) -> np.ndarray:
        background = _uniform_background_mask(image_bgr)
        if background is None:
            return self._grabcut_rect(image_bgr)
        return _grabcut_refine(image_bgr, background)

    def _sam_matting(self, image_bgr: np.ndarray) -> np.ndarray:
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
            scores = outputs.iou_scores.cpu().numpy().reshape(-1)
            best = int(np.argmax(scores))
            flat = masks.reshape(-1, masks.shape[-2], masks.shape[-1])[best].numpy()
            return (flat > 0.0).astype(np.uint8) * 255
        except Exception as exc:
            print(f"[matting] SAM inference failed ({exc}); using flood fill + GrabCut")
            return self._plain_background(image_bgr)

    def _grabcut_rect(self, image_bgr: np.ndarray) -> np.ndarray:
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
            return np.full((h, w), 255, np.uint8)

    def _refine(self, alpha: np.ndarray) -> np.ndarray:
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
        if alpha.max() < 32 or coverage > 0.985:
            alpha = np.full((h, w), 255, np.uint8)

        alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
        return alpha


def extract_matte(
    image_bgr: np.ndarray, config: GarmentConfig | None = None
) -> tuple[np.ndarray, str]:
    backend = (config.matting_backend if config else "auto") or "auto"
    if backend not in SESSION_CACHE:
        SESSION_CACHE[backend] = MatteExtractor(config)
    extractor = SESSION_CACHE[backend]
    return extractor.extract(image_bgr), extractor.backend_name
