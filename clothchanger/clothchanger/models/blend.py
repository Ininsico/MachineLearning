"""Compositing: put the warped garment onto the person convincingly.

A straight alpha blend of the warped patch looks pasted on. This module adds the
three effects that sell the result:

* **Feathering** - erode the mask, then a wide Gaussian on the alpha, so the
  garment edge has a soft transition instead of a cut line.
* **Shading transfer** - the garment picks up the low-frequency brightness of
  the scene under it (one wide low-pass of the frame, normalised, used as a
  per-pixel gain), so folds of light and shadow fall across it.
* **Exposure matching** - a global scale + shift on luma so the garment's
  brightness and contrast sit in the same range as the frame region it covers.

All three are computed on downscaled copies: they are low-frequency effects, so
the result is indistinguishable while the cost drops by the square of the
downscale factor.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import BlendConfig
from .segmenter import SegResult
from .warp import WarpOutput

# ITU-R BT.601 luma coefficients, in BGR order (this codebase works in BGR).
LUMA_B = 0.114
LUMA_G = 0.587
LUMA_R = 0.299


def _luma(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel luma of a BGR image, as float32."""
    return (rgb[:, :, 0] * LUMA_B + rgb[:, :, 1] * LUMA_G + rgb[:, :, 2] * LUMA_R).astype(np.float32)


def _lowpass(image: np.ndarray, radius: int) -> np.ndarray:
    """Wide blur at a fraction of the cost: downscale, blur, upscale."""
    h, w = image.shape[:2]
    factor = max(1, int(round(radius / 8.0)))
    if factor <= 1:
        k = max(3, int(radius) | 1)
        return cv2.GaussianBlur(image, (k, k), 0)
    small = cv2.resize(image, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    # The kernel scales with the downscale so the effective radius is preserved,
    # and is forced odd because GaussianBlur requires it.
    k = max(3, (int(radius) // factor) | 1)
    blurred = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def _luma_stats(image: np.ndarray, region: np.ndarray) -> tuple[float, float]:
    """Mean/std of luma over a region, measured on a small copy."""
    h, w = image.shape[:2]
    factor = max(1, int(max(h, w) / 160.0))
    if factor > 1:
        sw, sh = max(1, w // factor), max(1, h // factor)
        image = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        # Nearest-neighbour for the mask: it must stay binary.
        region = cv2.resize(
            region.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST
        ) > 0
    luma = _luma(image)
    if region.any():
        values = luma[region]
        # +1e-3 keeps the std usable as a divisor when the region is flat.
        return float(values.mean()), float(values.std()) + 1e-3
    return float(luma.mean()), float(luma.std()) + 1e-3


class Blender:
    """Composites a warped garment onto the frame with lighting-aware realism."""

    def __init__(self, config: BlendConfig | None = None) -> None:
        """Store the compositing settings; the blender keeps no other state."""
        self.config = config or BlendConfig()

    def _soft_person_limit(self, seg: SegResult, bbox: tuple[int, int, int, int]) -> np.ndarray:
        """Soft mask that keeps the garment near the body.

        The dilation and blur happen at a fraction of the resolution: a wide
        kernel at full res costs area x kernel_area, which dominated the frame
        budget for large garments.

        The result is multiplied by 1.35 and clamped to [0.18, 1.0] so the
        garment never gets fully erased by the body mask (a sleeve legitimately
        hangs outside the silhouette) while the parts far from the body fade.
        """
        x0, y0, x1, y1 = bbox
        h = y1 - y0
        w = x1 - x0
        mask = seg.person_mask
        if mask.size == 0 or not mask.any():
            return np.ones((h, w), np.float32)

        roi = mask[y0:y1, x0:x1]
        grow = max(3, int(0.05 * max(w, h)))
        factor = max(1, grow // 2)
        sw = max(1, w // factor)
        sh = max(1, h // factor)

        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        grown = cv2.dilate(small, kernel, iterations=1)
        blurred = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), max(1.0, grow * 0.35 / factor))
        soft = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR) * (1.0 / 255.0)
        return np.clip(soft * 1.35, 0.18, 1.0).astype(np.float32)

    def _shading(self, frame_roi: np.ndarray, garment: np.ndarray, region: np.ndarray) -> np.ndarray:
        """Let the garment pick up the scene's low-frequency lighting.

        Evaluated on a small copy: it is a low-frequency effect, so the full-res
        work collapses to one multiply plus one resize.

        The frame's luma is blurred wide and divided by its mean over the garment
        region, which gives a gain around 1.0 (up where the scene is bright).
        The gain is clipped to [0.55, 1.45] so a specular highlight or a hard
        shadow cannot blow the fabric out, then the result is resized back to
        full resolution and multiplied into the garment colour.
        """
        cfg = self.config
        amount = float(np.clip(cfg.shading_transfer, 0.0, 1.0))
        if amount <= 0.0:
            return garment

        h, w = frame_roi.shape[:2]
        factor = max(1, int(max(h, w) / 120.0))
        if factor > 1:
            sw, sh = max(1, w // factor), max(1, h // factor)
            small = cv2.resize(frame_roi, (sw, sh), interpolation=cv2.INTER_AREA)
            small_region = cv2.resize(
                region.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST
            ) > 0
        else:
            small, small_region = frame_roi, region

        low = _luma(small)
        # Shrink the blur radius along with the image so the visual radius holds.
        k = max(3, (int(cfg.shading_blur) // max(1, factor)) | 1)
        low = cv2.GaussianBlur(low, (k, k), 0)
        ref = (float(low[small_region].mean()) if small_region.any() else float(low.mean())) + 1e-3
        ratio = np.clip(low / ref, 0.55, 1.45)
        # amount interpolates between "no shading" (gain 1.0) and full ratio.
        gain_small = (1.0 - amount) + amount * ratio
        gain = cv2.resize(gain_small, (w, h), interpolation=cv2.INTER_LINEAR)
        return garment * gain[:, :, None]

    def _exposure_match(self, frame_roi: np.ndarray, garment: np.ndarray, region: np.ndarray) -> np.ndarray:
        """Line the garment up with the scene's exposure and contrast.

        A camera exposure change scales R, G and B together, so this is a global
        scale + shift rather than a per-pixel gain.

        The target mean/std are interpolated between the garment's own statistics
        and the frame's by ``color_transfer``. The scale is clamped to
        [0.55, 1.9] and the target std capped at 1.6x the garment's so a dark
        shirt cannot be turned into a grey one by a bright background.
        """
        cfg = self.config
        amount = float(np.clip(cfg.color_transfer, 0.0, 1.0))
        if amount <= 0.0 or not region.any():
            return garment
        if _luma(garment).max() < 1.0:
            # Fully black patch: nothing to match, avoid dividing by ~0.
            return garment

        g_mean, g_std = _luma_stats(garment, region)
        frame_region = np.ones(frame_roi.shape[:2], bool)
        f_mean, f_std = _luma_stats(frame_roi, frame_region)

        target_mean = (1.0 - amount) * g_mean + amount * f_mean
        target_std = (1.0 - amount) * g_std + amount * min(f_std, g_std * 1.6)

        scale = float(np.clip(target_std / g_std, 0.55, 1.9))
        shift = target_mean - scale * g_mean
        return garment * scale + shift

    def blend(
        self,
        frame_bgr: np.ndarray,
        warp: WarpOutput,
        seg: SegResult,
    ) -> tuple[np.ndarray, bool]:
        """Composite ``warp`` onto ``frame_bgr``.

        Returns ``(frame, painted)``. ``painted`` is False when there is nothing
        visible to draw, in which case the input frame is returned untouched.
        """
        cfg = self.config
        h, w = frame_bgr.shape[:2]

        # Tighten the region to the rows/columns that actually carry alpha: the
        # warp bbox is padded, and compositing the padding would waste the whole
        # shading pass on transparent pixels.
        solid = warp.alpha > 6
        if not solid.any():
            return frame_bgr, False
        rows = np.where(solid.any(axis=1))[0]
        cols = np.where(solid.any(axis=0))[0]
        wx0 = int(cols[0])
        wy0 = int(rows[0])
        wx1 = int(cols[-1]) + 1
        wy1 = int(rows[-1]) + 1

        # Clip that region to the frame (a wide garment can run off the sides).
        x0 = max(0, warp.bbox[0] + wx0)
        y0 = max(0, warp.bbox[1] + wy0)
        x1 = min(w, warp.bbox[0] + wx1)
        y1 = min(h, warp.bbox[1] + wy1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return frame_bgr, False

        # Offsets of the clipped region inside the warp patch.
        gx0 = x0 - warp.bbox[0]
        gy0 = y0 - warp.bbox[1]
        garment = warp.rgb[gy0 : gy0 + (y1 - y0), gx0 : gx0 + (x1 - x0)].astype(np.float32)
        alpha = warp.alpha[gy0 : gy0 + (y1 - y0), gx0 : gx0 + (x1 - x0)].astype(np.float32) / 255.0

        if cfg.mask_erode > 0:
            # Erode first so the soft edge sits slightly inside the garment and
            # the pixels sampled outside stay background.
            k = cfg.mask_erode * 2 + 1
            er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            alpha = cv2.erode(alpha, er, iterations=1)

        if cfg.feather > 0:
            # Feathering: blur the alpha itself, which turns the binary cut-out
            # edge into a gradient a few pixels wide.
            f = int(cfg.feather) | 1
            alpha = cv2.GaussianBlur(alpha, (f, f), 0)

        # Fade the garment out away from the body, then apply global opacity.
        alpha = alpha * self._soft_person_limit(seg, (x0, y0, x1, y1))
        alpha = alpha * float(np.clip(cfg.opacity, 0.0, 1.0))

        # Statistics for the lighting match are measured on the confident core
        # of the garment, not on the feathered fringe.
        region = alpha > 0.45
        if not region.any():
            return frame_bgr, False

        frame_roi = frame_bgr[y0:y1, x0:x1].astype(np.float32)
        garment = self._exposure_match(frame_roi, garment, region)
        garment = self._shading(frame_roi, garment, region)
        np.clip(garment, 0.0, 255.0, out=garment)

        # Standard source-over alpha blend, in float to avoid rounding bands.
        a3 = alpha[:, :, None]
        composed = frame_roi * (1.0 - a3) + garment * a3

        out = frame_bgr.copy()
        out[y0:y1, x0:x1] = composed.astype(np.uint8)
        return out, True
