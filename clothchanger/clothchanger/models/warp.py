from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import WarpConfig
from .garment import Garment, GarmentType
from .poser import PoseResult
from .segmenter import SegResult


@dataclass
class Placement:
    quad: np.ndarray
    bbox: tuple[int, int, int, int]
    shoulder_px: float
    scale: float
    torso_len: float

    @property
    def valid(self) -> bool:
        return self.shoulder_px > 4.0 and self.quad.shape == (4, 2)


@dataclass
class WarpOutput:
    rgb: np.ndarray
    alpha: np.ndarray
    bbox: tuple[int, int, int, int]
    placement: Placement | None = None


class WarpEngine:
    """Silhouette-aware garment warping driven by pose anchors."""

    def __init__(self, config: WarpConfig | None = None) -> None:
        self.config = config or WarpConfig()
        self._last_placement: Placement | None = None

    @staticmethod
    def _pair(
        pose: PoseResult, a: str, b: str, fallback: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        pa = pose.point(a)
        pb = pose.point(b)
        if pa is not None and pb is not None:
            return (pa, pb, True) if pa[0] <= pb[0] else (pb, pa, True)
        if pa is None and pb is None:
            if fallback is None:
                return np.zeros(2, np.float32), np.zeros(2, np.float32), False
            return fallback, fallback.copy(), False
        known = pa if pa is not None else pb
        offset = pose.point("nose")
        span_x = 80.0
        if offset is not None:
            span_x = max(60.0, abs(known[0] - offset[0]) * 1.6)
        mirror_x = known[0] - span_x if pa is not None else known[0] + span_x
        guessed = np.array([mirror_x, known[1]], np.float32)
        order = (known, guessed) if known[0] <= guessed[0] else (guessed, known)
        return order[0], order[1], False

    def build_placement(
        self,
        pose: PoseResult,
        seg: SegResult,
        garment: Garment,
        frame_shape: tuple[int, int],
    ) -> Placement | None:
        cfg = self.config
        h, w = frame_shape[:2]

        sl, sr, _ = self._pair(pose, "left_shoulder", "right_shoulder", None)
        if float(np.linalg.norm(sr - sl)) < 8.0:
            return None
        shoulder_vec = sr - sl
        shoulder_px = float(np.linalg.norm(shoulder_vec))
        if shoulder_px < 12.0:
            return None
        shoulder_unit = shoulder_vec / shoulder_px
        shoulder_mid = (sl + sr) * 0.5

        default_hip = np.array(
            [shoulder_mid[0] - shoulder_px * 0.5, shoulder_mid[1] + shoulder_px * 1.15], np.float32
        )
        hl, hr, hips_real = self._pair(pose, "left_hip", "right_hip", default_hip)
        hip_px = float(np.linalg.norm(hr - hl))
        if hip_px < shoulder_px * 0.35:
            hip_px = shoulder_px * 1.05
            hl = np.array([shoulder_mid[0] - hip_px * 0.5, shoulder_mid[1] + shoulder_px * 1.15], np.float32)
            hr = np.array([shoulder_mid[0] + hip_px * 0.5, shoulder_mid[1] + shoulder_px * 1.15], np.float32)
            hips_real = False
        hip_unit = (hr - hl) / max(1e-6, hip_px)
        hip_mid = (hl + hr) * 0.5

        torso_vec = hip_mid - shoulder_mid
        torso_len = float(np.linalg.norm(torso_vec))
        if torso_len < shoulder_px * 0.3:
            torso_vec = np.array([0.0, shoulder_px * 1.15], np.float32)
            torso_len = float(np.linalg.norm(torso_vec))
        torso_unit = torso_vec / max(1e-6, torso_len)

        kl = pose.point("left_knee")
        kr = pose.point("right_knee")
        if kl is not None and kr is not None:
            leg_vec = ((kl + kr) * 0.5) - hip_mid
            leg_len = float(np.linalg.norm(leg_vec))
            leg_unit = leg_vec / max(1e-6, leg_len)
        else:
            leg_len = torso_len * 2.0
            leg_unit = torso_unit
        if leg_len < torso_len * 0.8:
            leg_len = torso_len * 2.0
            leg_unit = torso_unit

        is_lower = garment.type == GarmentType.LOWER
        if is_lower:
            ref_px = hip_px
            ref_mid = hip_mid
            ref_unit = hip_unit
            axis = leg_unit
            top_above = 0.35
        else:
            ref_px = shoulder_px
            ref_mid = shoulder_mid
            ref_unit = shoulder_unit
            axis = torso_unit
            top_above = 0.26 if garment.type in (GarmentType.DRESS, GarmentType.OUTER) else 0.22

        g_anchor = float(np.clip(garment.anchor_ratio, 0.0, 0.95))
        g_shoulder = max(8.0, float(garment.shoulder_width))
        natural_scale = (ref_px * (1.0 + cfg.shoulder_pad)) / g_shoulder
        scale = natural_scale * max(0.25, cfg.scale)

        anchor_row = int(np.clip(g_anchor * garment.height, 0, garment.height - 1))
        span = garment.ensure_span()[anchor_row]
        anchor_half = float((span[1] - span[0]) * 0.5) * scale
        if anchor_half < 4.0:
            anchor_half = max(4.0, garment.width * scale * 0.4)

        natural_h = garment.height * scale

        if garment.type == GarmentType.UPPER:
            below = torso_len * (1.0 + cfg.hem_overshoot)
        elif garment.type == GarmentType.OUTER:
            below = torso_len * (1.0 + cfg.hem_overshoot * 2.2)
        elif garment.type == GarmentType.LOWER:
            below = leg_len * 0.97
        else:
            below = leg_len * 0.95

        wanted_h = top_above * ref_px + below
        fit = float(np.clip(cfg.vertical_fit, 0.0, 1.0))
        total_h = natural_h + fit * (wanted_h - natural_h)
        total_h = max(total_h, natural_h * 0.35)

        top_center = ref_mid - axis * (top_above * ref_px)
        top_center = top_center + ref_unit * (cfg.offset_x * ref_px)
        top_center = top_center + axis * (cfg.offset_y * torso_len)
        hem_center = top_center + axis * total_h

        half_top = anchor_half + ref_px * cfg.shoulder_pad * 0.5
        half_bottom = half_top * (1.0 + cfg.sleeve_gain * 0.25)

        quad = np.zeros((4, 2), np.float32)
        quad[0] = top_center - ref_unit * half_top
        quad[1] = top_center + ref_unit * half_top
        quad[2] = hem_center + ref_unit * half_bottom
        quad[3] = hem_center - ref_unit * half_bottom

        pad_x = ref_px * 0.55
        pad_y = max(8.0, ref_px * 0.18)
        x0 = int(np.clip(np.min(quad[:, 0]) - pad_x, 0, w - 2))
        x1 = int(np.clip(np.max(quad[:, 0]) + pad_x, 1, w))
        y0 = int(np.clip(np.min(quad[:, 1]) - pad_y, 0, h - 2))
        y1 = int(np.clip(np.max(quad[:, 1]) + pad_y, 1, h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None

        placement = Placement(
            quad=quad,
            bbox=(x0, y0, x1, y1),
            shoulder_px=shoulder_px,
            scale=scale,
            torso_len=torso_len,
        )
        self._last_placement = placement
        return placement

    @staticmethod
    def _sample_span(span: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = span.shape[0]
        idx = np.clip(v * (rows - 1), 0.0, rows - 1.0)
        i0 = np.floor(idx).astype(np.int32)
        i1 = np.minimum(i0 + 1, rows - 1)
        frac = (idx - i0).astype(np.float32)
        left = span[i0, 0] * (1.0 - frac) + span[i1, 0] * frac
        right = span[i0, 1] * (1.0 - frac) + span[i1, 1] * frac
        return left, right

    def _row_silhouette(
        self, seg: SegResult, y0: int, y1: int, frame_width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = np.arange(y0, y1, dtype=np.int32)
        mask = seg.person_mask
        if mask.size == 0 or not mask.any():
            return (
                np.full(len(rows), -1.0, np.float32),
                np.full(len(rows), -1.0, np.float32),
            )
        band = mask[y0:y1] > 64
        left = np.full(len(rows), -1.0, np.float32)
        right = np.full(len(rows), -1.0, np.float32)
        any_row = band.any(axis=1)
        if any_row.any():
            lt = np.argmax(band, axis=1).astype(np.float32)
            rt = (band.shape[1] - 1 - np.argmax(band[:, ::-1], axis=1)).astype(np.float32)
            left[any_row] = lt[any_row]
            right[any_row] = rt[any_row]
        del frame_width
        return left, right

    def warp(
        self,
        garment: Garment,
        placement: Placement,
        seg: SegResult,
    ) -> WarpOutput | None:
        cfg = self.config
        x0, y0, x1, y1 = placement.bbox
        out_w = x1 - x0
        out_h = y1 - y0
        if out_w < 8 or out_h < 8:
            return None

        quad = placement.quad
        tl, tr, br, bl = quad[0], quad[1], quad[2], quad[3]

        y_top_quad = float(min(tl[1], tr[1]))
        y_bot_quad = float(max(bl[1], br[1]))
        span_y = max(1.0, y_bot_quad - y_top_quad)
        rows_img = np.arange(out_h, dtype=np.float32) + y0 + 0.5
        v = (rows_img - y_top_quad) / span_y
        v_col = v[:, None]

        left_p = (tl[0] + v * (bl[0] - tl[0]))[:, None]
        right_p = (tr[0] + v * (br[0] - tr[0]))[:, None]

        t = float(np.clip(cfg.silhouette_follow, 0.0, 1.0))
        if t > 0.0:
            sil_l, sil_r = self._row_silhouette(seg, y0, y1, out_w)
            sil_l = (sil_l - x0)[:, None]
            sil_r = (sil_r - x0)[:, None]
            have = (sil_l >= 0) & (sil_r >= 0)
            center = (left_p + right_p) * 0.5
            drift = placement.shoulder_px * 0.25
            center = np.clip(center, center[0] - drift, center[0] + drift)
            persp_half_l = np.maximum(center - left_p, 3.0)
            persp_half_r = np.maximum(right_p - center, 3.0)
            max_half = placement.shoulder_px * (1.0 + cfg.sleeve_gain) * 0.5
            sil_half_l = np.clip(center - sil_l, 0.0, max_half)
            sil_half_r = np.clip(sil_r - center, 0.0, max_half)
            half_l = np.where(have, (1.0 - t) * persp_half_l + t * sil_half_l, persp_half_l)
            half_r = np.where(have, (1.0 - t) * persp_half_r + t * sil_half_r, persp_half_r)
            left = center - np.maximum(half_l, 3.0)
            right = center + np.maximum(half_r, 3.0)
        else:
            left = left_p
            right = right_p

        span_l, span_r = self._sample_span(garment.ensure_span(), v)
        span_l = span_l[:, None]
        span_r = span_r[:, None]

        u = (np.arange(out_w, dtype=np.float32) + 0.5)[None, :] - left
        u = u / np.maximum(1e-3, (right - left))
        sx = span_l + u * (span_r - span_l)
        sy = v_col * (garment.height - 1)

        if cfg.wrinkle_strength > 0.0:
            amp = cfg.wrinkle_strength * placement.shoulder_px * 0.08
            freq = np.pi * 2.0 / max(6.0, cfg.wrinkle_scale * garment.width * 2.0)
            xs = np.linspace(0.0, float(max(1, garment.width - 1)), out_w, dtype=np.float32)[None, :]
            ys = sy[:, :1]
            fold = np.sin(xs * freq) * np.cos(ys * freq * 0.7)
            sx = sx + fold * amp
            sy = sy + np.sin(xs * freq * 0.5) * (amp * 0.35)

        sx = sx + cfg.offset_x * out_w * 0.35
        sy = sy + cfg.offset_y * garment.height * 0.35

        map_x = np.broadcast_to(sx, (out_h, out_w)).astype(np.float32)
        map_y = np.broadcast_to(sy, (out_h, out_w)).astype(np.float32)

        rgb = cv2.remap(
            garment.rgb,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        alpha = cv2.remap(
            garment.alpha,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        return WarpOutput(rgb=rgb, alpha=alpha, bbox=(x0, y0, x1, y1), placement=placement)
