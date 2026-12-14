"""Remove the clothing being replaced before the new garment is composited.

This stage runs between segmentation/pose and the warp, and it is what fixes the
"two shirts at once" artefact: without it the person's real shirt stays visible
at the neckline, on the shoulders, on the sleeves and wherever the new
silhouette is narrower than the old one.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import BlendConfig
from .garment import GarmentType
from .poser import PoseResult
from .segmenter import SegResult


class BodyOccluder:
    """Erases the original clothing over the region a new garment will cover.

    Compositing a garment on top of a frame leaves the person's real shirt visible
    at the neckline, shoulders, sleeves and wherever the new silhouette is
    narrower. This builds the body region the garment is replacing and flattens
    what was there (a wide low-pass of the frame) so the old clothing stops
    bleeding through the seams.
    """

    def __init__(self, config: BlendConfig | None = None) -> None:
        """Store the blend config (the ``occlude*`` settings belong to it)."""
        self.config = config or BlendConfig()

    @staticmethod
    def _ordered(pose: PoseResult, a: str, b: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return the pair ordered by x so "left"/"right" match image space."""
        pa = pose.point(a)
        pb = pose.point(b)
        if pa is None or pb is None:
            return pa, pb
        return (pa, pb) if pa[0] <= pb[0] else (pb, pa)

    def build_region(
        self,
        pose: PoseResult,
        seg: SegResult,
        garment_type: GarmentType,
        frame_shape: tuple[int, int],
    ) -> np.ndarray | None:
        """Build the 0/255 mask of body area the garment will cover.

        Returns None when the pose is too weak (shoulders missing or too small),
        when there is no person mask, or when the polygon ends up covering an
        implausible fraction of the frame - a wrong region is worse than none,
        because it would erase a piece of the person.

        The region is a trapezoid anchored on the shoulders and reaching down to
        the hips (upper garments) or to the knees/ankles (lower garments), with
        the arms added as thick lines for sleeves. It is then intersected with a
        slightly dilated person mask so it never spills onto the background.
        """
        h, w = frame_shape[:2]
        sl, sr = self._ordered(pose, "left_shoulder", "right_shoulder")
        if sl is None or sr is None:
            return None
        sh_px = float(np.linalg.norm(sr - sl))
        if sh_px < 24.0:
            return None

        shoulder_unit = (sr - sl) / sh_px
        shoulder_mid = (sl + sr) * 0.5
        hl, hr = self._ordered(pose, "left_hip", "right_hip")
        if hl is None or hr is None:
            # Synthesise hips one shoulder-width-and-a-bit below the shoulders.
            hl = sl + np.array([0.0, sh_px * 1.15], np.float32)
            hr = sr + np.array([0.0, sh_px * 1.15], np.float32)
        hip_mid = (hl + hr) * 0.5
        torso_vec = hip_mid - shoulder_mid
        torso_len = float(np.linalg.norm(torso_vec))
        if torso_len < sh_px * 0.3:
            torso_vec = np.array([0.0, sh_px * 1.15], np.float32)
            torso_len = sh_px * 1.15
        axis = torso_vec / max(1e-6, torso_len)

        is_lower = garment_type == GarmentType.LOWER
        long_body = garment_type in (GarmentType.DRESS, GarmentType.FULL, GarmentType.OUTER)
        # Lateral overshoot so the region reaches past the silhouette edges
        # (sleeves, the side of a jacket) instead of stopping inside them.
        out_unit = shoulder_unit * (sh_px * 0.22)

        if is_lower:
            hip_unit = shoulder_unit * (sh_px * 0.20)
            # Start above the hips so a waistband is covered too.
            top_l = hl - hip_unit - axis * (torso_len * 0.35)
            top_r = hr + hip_unit - axis * (torso_len * 0.35)
            kl = pose.point("left_knee")
            kr = pose.point("right_knee")
            if kl is not None and kr is not None:
                if kl[0] > kr[0]:
                    kl, kr = kr, kl
                bot_l = kl - hip_unit
                bot_r = kr + hip_unit
            else:
                bot_l = hl - hip_unit + axis * (torso_len * 1.15)
                bot_r = hr + hip_unit + axis * (torso_len * 1.15)
        else:
            # Shirts stop just below the hips, coats and dresses considerably lower.
            drop = torso_len * (0.42 if long_body else 0.10)
            # Start above the shoulders so the collar area is covered.
            top_l = sl - out_unit - axis * (sh_px * 0.30)
            top_r = sr + out_unit - axis * (sh_px * 0.30)
            bot_l = hl - out_unit + axis * drop
            bot_r = hr + out_unit + axis * drop

        polygon = np.array([top_l, top_r, bot_r, bot_l], np.float32)
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [polygon.astype(np.int32)], 255, cv2.LINE_AA)

        if not is_lower:
            # Arms are outside the torso trapezoid; draw them as thick segments
            # from shoulder to elbow so long sleeves are covered as well.
            arm_thickness = max(6, int(sh_px * 0.42))
            for shoulder, elbow in (
                (sl, pose.point("left_elbow")),
                (sr, pose.point("right_elbow")),
            ):
                if elbow is not None:
                    cv2.line(
                        region,
                        tuple(shoulder.astype(int)),
                        tuple(elbow.astype(int)),
                        255,
                        arm_thickness,
                        cv2.LINE_AA,
                    )

        person = seg.person_mask
        if person.size == 0 or not person.any():
            return None
        # Grow the person mask by ~10% of the shoulder width before intersecting:
        # the segmentation edge sits inside the outline, and flattening up to the
        # true edge is what removes the halo of the old clothing.
        grow = max(3, int(sh_px * 0.10) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
        body = cv2.dilate(person, kernel, iterations=1)
        region = cv2.bitwise_and(region, body)

        coverage = float((region > 0).mean())
        # Sanity band: a real torso is a few percent of the frame; anything under
        # 0.2% or over 75% means the pose was bad.
        if coverage < 0.002 or coverage > 0.75:
            return None
        return region

    def apply(self, frame_bgr: np.ndarray, region: np.ndarray) -> np.ndarray:
        """Flatten whatever clothing sits inside the region."""
        cfg = self.config
        amount = float(np.clip(cfg.occlude, 0.0, 1.0))
        if amount <= 0.0:
            return frame_bgr

        # Restrict the work to the region's bounding box; the mask itself is
        # usually a small part of the frame.
        rows = np.where((region > 0).any(axis=1))[0]
        cols = np.where((region > 0).any(axis=0))[0]
        if rows.size == 0 or cols.size == 0:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        y0 = max(0, int(rows[0]))
        y1 = min(h, int(rows[-1]) + 1)
        x0 = max(0, int(cols[0]))
        x1 = min(w, int(cols[-1]) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return frame_bgr

        roi = frame_bgr[y0:y1, x0:x1]
        mask = region[y0:y1, x0:x1]
        rh, rw = mask.shape[:2]

        # Wide low-pass on a downscaled copy: the flattened patch has to keep the
        # body's overall shading but lose every clothing detail.
        factor = max(1, int(min(rh, rw) / 80.0))
        if factor > 1:
            sw, sh = max(1, rw // factor), max(1, rh // factor)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small = roi
        # occlude_blur is a fraction of the patch size, so the blur looks the
        # same on a close-up and on a full-body shot.
        sigma = max(2.0, float(cfg.occlude_blur) * min(small.shape[:2]))
        flat_small = cv2.GaussianBlur(small, (0, 0), sigma)
        flat = cv2.resize(flat_small, (rw, rh), interpolation=cv2.INTER_LINEAR)

        # Feather the region edge, then scale by the occlude amount.
        feather = max(1, int(cfg.occlude_feather) | 1)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (feather, feather), 0) * amount
        soft = np.clip(soft, 0.0, 1.0)

        blended = roi.astype(np.float32) * (1.0 - soft[:, :, None]) + flat.astype(np.float32) * soft[:, :, None]
        out = frame_bgr.copy()
        out[y0:y1, x0:x1] = blended.astype(np.uint8)
        return out
