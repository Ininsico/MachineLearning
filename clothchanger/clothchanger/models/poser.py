"""Body keypoint estimation for garment placement.

:class:`PoseEstimator` produces a :class:`PoseResult` holding the 17 COCO body
keypoints in pixel coordinates. Those few points are what the whole placement
stage hangs on: shoulders and hips give the reference frame (width, axis,
torso length), knees/ankles give the length of a lower-body garment, and the
keypoint scores decide whether an anchor can be trusted at all.

Ultralytics YOLO-pose is the preferred backend, with a torchvision Keypoint
R-CNN fallback. Inference is optionally cropped to the person box so the model
sees the body at full resolution, and the results are optionally smoothed over
time to stop the garment from jittering frame to frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import ModelConfig
from .registry import ModelRegistry, has_module

COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Name -> index into the 17-keypoint COCO array.
KP = {name: i for i, name in enumerate(COCO_KEYPOINTS)}

# Bones drawn by `draw`, purely for the debug overlay.
SKELETON = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("nose", "left_shoulder"),
    ("nose", "right_shoulder"),
]


@dataclass
class PoseResult:
    """17 COCO keypoints (pixels), their confidence scores and the person box."""

    keypoints: np.ndarray = field(default_factory=lambda: np.zeros((17, 2), np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((17,), np.float32))
    box: np.ndarray = field(default_factory=lambda: np.zeros((4,), np.float32))

    def get(self, name: str) -> tuple[np.ndarray, float]:
        """Return the (x, y) point and its score for the named keypoint."""
        i = KP[name]
        return self.keypoints[i], float(self.scores[i])

    def visible(self, name: str, threshold: float = 0.3) -> bool:
        """True when the named keypoint scores at least ``threshold``."""
        _, score = self.get(name)
        return score >= threshold

    def point(self, name: str) -> np.ndarray | None:
        """Return the named keypoint, or None when it is not trustworthy.

        The 0.3 cutoff is the single definition of "visible" used throughout the
        placement code, so a missing ankle silently falls back to an estimate
        instead of pulling the garment to a hallucinated position.
        """
        pt, score = self.get(name)
        if score < 0.3:
            return None
        return pt

    def midpoint(self, a: str, b: str) -> np.ndarray | None:
        """Midpoint of two keypoints, tolerating one of them being missing."""
        pa = self.point(a)
        pb = self.point(b)
        if pa is None and pb is None:
            return None
        if pa is None:
            return pb
        if pb is None:
            return pa
        return (pa + pb) * 0.5

    @property
    def found(self) -> bool:
        """True when at least one keypoint is above the visibility cutoff."""
        return float(self.scores.max()) >= 0.3


class PoseEstimator:
    """COCO-17 body keypoints, Ultralytics YOLO-pose preferred."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        """Resolve the device and load a pose backend."""
        self.config = config or ModelConfig()
        self.registry = ModelRegistry()
        self.device = self.config.resolve_device()
        self.backend_name = "none"
        self._model = None
        self._torch = None
        self._smooth: np.ndarray | None = None
        self._smooth_scores: np.ndarray | None = None
        self._load()

    def _load(self) -> None:
        """Try Ultralytics first, then fall back to torchvision."""
        weights = self.registry.resolve_pose(self.config.pose_weights)
        if weights is None and self.config.prefer_ultralytics and has_module("ultralytics"):
            weights = self.registry.fetch_pose("yolo11n-pose.pt")
        if weights is not None and has_module("ultralytics"):
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(weights))
                self.backend_name = "ultralytics:" + weights.name
                self._model.to(self.device)
                return
            except Exception as exc:
                print(f"[poser] ultralytics load failed ({exc}); falling back to torchvision")
        self._load_torchvision()

    def _load_torchvision(self) -> None:
        """Load Keypoint R-CNN as the fallback pose backend."""
        try:
            import torch
            import torchvision

            self._torch = torch
            weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
            model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights)
            model.eval()
            model.to(self.device)
            self._model = model
            self.backend_name = "torchvision:keypointrcnn_resnet50_fpn"
        except Exception as exc:
            raise RuntimeError(
                "No pose backend available. Install ultralytics or torchvision."
            ) from exc

    def infer(
        self,
        frame_bgr: np.ndarray,
        person_box: np.ndarray | None = None,
        imgsz: int | None = None,
        roi_pad: float = 0.15,
    ) -> PoseResult:
        """Estimate keypoints, optionally zoomed to the detected person.

        Running pose on the whole frame letterboxes the person down to a small
        blob, which makes shoulder and hip keypoints sloppy and the garment
        wander. Cropping to the person box first gives the network the body at
        full input resolution.
        """
        crop_box = None
        if (
            person_box is not None
            and np.asarray(person_box).size == 4
            and self.backend_name.startswith("ultralytics")
        ):
            # Pad the person box outwards (roi_pad) so the crop keeps the whole
            # silhouette, then clamp it to the frame.
            h, w = frame_bgr.shape[:2]
            bx0, by0, bx1, by1 = (float(v) for v in person_box)
            pad_x = (bx1 - bx0) * roi_pad
            pad_y = (by1 - by0) * roi_pad
            cx0 = int(max(0, np.floor(bx0 - pad_x)))
            cy0 = int(max(0, np.floor(by0 - pad_y)))
            cx1 = int(min(w, np.ceil(bx1 + pad_x)))
            cy1 = int(min(h, np.ceil(by1 + pad_y)))
            # Skip degenerate crops: below ~48 px the model has nothing to work with.
            if (cx1 - cx0) >= 48 and (cy1 - cy0) >= 48:
                crop_box = (cx0, cy0, cx1, cy1)

        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            result = self._infer_ultralytics(frame_bgr[y0:y1, x0:x1], imgsz)
            if result.found:
                # Keypoints and box come back in crop coordinates; shift them
                # by the crop origin (both x and y for the box) into frame space.
                offset = np.array([x0, y0], np.float32)
                result.keypoints = result.keypoints + offset
                result.box = result.box + np.array([x0, y0, x0, y0], np.float32)
                return result
            # Nothing found in the crop - retry on the full frame before giving up.
            return self._infer_ultralytics(frame_bgr, imgsz)

        if self.backend_name.startswith("ultralytics"):
            return self._infer_ultralytics(frame_bgr, imgsz)
        return self._infer_torchvision(frame_bgr, person_box)

    def _infer_ultralytics(self, frame_bgr: np.ndarray, imgsz: int | None) -> PoseResult:
        """Run YOLO-pose for a single (highest-scoring) person."""
        result = self._model.predict(
            frame_bgr,
            imgsz=imgsz or self.config.pose_imgsz,
            conf=self.config.conf,
            iou=self.config.iou,
            max_det=1,
            verbose=False,
            device=self.device,
        )[0]

        if result.keypoints is None or len(result.keypoints) == 0:
            return PoseResult()

        xy = result.keypoints.xy.cpu().numpy()
        conf = result.keypoints.conf
        if conf is None:
            # Some exported models omit per-keypoint confidence; assume certain.
            scores = np.ones(xy[0].shape[0], np.float32)
        else:
            scores = conf.cpu().numpy()[0]

        box = np.zeros((4,), np.float32)
        if result.boxes is not None and len(result.boxes) > 0:
            box = result.boxes.xyxy.cpu().numpy()[0].astype(np.float32)

        return PoseResult(keypoints=xy[0].astype(np.float32), scores=scores.astype(np.float32), box=box)

    def _infer_torchvision(self, frame_bgr: np.ndarray, person_box: np.ndarray | None) -> PoseResult:
        """Run Keypoint R-CNN and pick the person that matches ``person_box``."""
        torch = self._torch
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        with torch.inference_mode():
            outputs = self._model([tensor])[0]

        scores = outputs["scores"].cpu().numpy()
        if len(scores) == 0:
            return PoseResult()

        idx = int(np.argmax(scores))
        if person_box is not None and person_box.size == 4:
            # Prefer geometric agreement with the segmentation box over raw score,
            # so pose and mask describe the same person.
            idx = int(self._match_by_iou(outputs["boxes"].cpu().numpy(), person_box))

        kp = outputs["keypoints"][idx].cpu().numpy()
        kp_scores = outputs["keypoints_scores"][idx].cpu().numpy()
        box = outputs["boxes"][idx].cpu().numpy().astype(np.float32)

        # Keypoint R-CNN scores are roughly in [-30, 30]; map them onto [0, 1] so
        # they mean the same thing as the YOLO confidences above.
        vis = (kp_scores + 30.0) / 60.0
        vis = np.clip(vis, 0.0, 1.0).astype(np.float32)

        return PoseResult(keypoints=kp.astype(np.float32), scores=vis, box=box)

    @staticmethod
    def _match_by_iou(boxes: np.ndarray, target: np.ndarray) -> int:
        """Index of the box in ``boxes`` with the highest IoU against ``target``."""
        x1 = np.maximum(boxes[:, 0], target[0])
        y1 = np.maximum(boxes[:, 1], target[1])
        x2 = np.minimum(boxes[:, 2], target[2])
        y2 = np.minimum(boxes[:, 3], target[3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        area_b = (target[2] - target[0]) * (target[3] - target[1])
        union = area_a + area_b - inter + 1e-6
        return int(np.argmax(inter / union))

    def smooth(self, result: PoseResult, alpha: float = 0.55) -> PoseResult:
        """Exponential moving average of the keypoints to reduce jitter.

        Only keypoints visible in *both* the previous and the current frame are
        blended (``alpha`` weights the previous frame, so a larger alpha means a
        calmer but lazier garment). Newly visible keypoints are taken as-is and
        keypoints that just dropped out keep their last known position, which is
        what stops the garment snapping when an arm briefly leaves the frame.
        """
        if not result.found:
            self._smooth = None
            self._smooth_scores = None
            return result

        if self._smooth is None or self._smooth.shape != result.keypoints.shape:
            self._smooth = result.keypoints.copy()
            self._smooth_scores = result.scores.copy()
            return result

        valid = result.scores >= 0.3
        prev_valid = self._smooth_scores >= 0.3
        blended = self._smooth.copy()
        both = valid & prev_valid
        blended[both] = alpha * self._smooth[both] + (1.0 - alpha) * result.keypoints[both]
        blended[valid & ~prev_valid] = result.keypoints[valid & ~prev_valid]
        blended[~valid] = self._smooth[~valid]

        self._smooth = blended
        # Carry a decayed confidence for lost keypoints (0.5) so they still count
        # as "known" next frame and can be re-blended when they reappear.
        self._smooth_scores = np.maximum(result.scores, prev_valid.astype(np.float32) * 0.5)

        return PoseResult(keypoints=blended, scores=result.scores.copy(), box=result.box)

    def reset(self) -> None:
        """Drop the smoothing history (call when the source or scene changes)."""
        self._smooth = None
        self._smooth_scores = None

    @staticmethod
    def draw(frame_bgr: np.ndarray, result: PoseResult, threshold: float = 0.3) -> np.ndarray:
        """Return a copy of ``frame_bgr`` with the skeleton drawn on it (debug aid)."""
        canvas = frame_bgr.copy()
        for a, b in SKELETON:
            pa, sa = result.get(a)
            pb, sb = result.get(b)
            if sa >= threshold and sb >= threshold:
                cv2.line(canvas, tuple(pa.astype(int)), tuple(pb.astype(int)), (0, 220, 255), 2, cv2.LINE_AA)
        for i, name in enumerate(COCO_KEYPOINTS):
            if result.scores[i] >= threshold:
                pt = tuple(result.keypoints[i].astype(int))
                # Highlight the anchors the garment placement cares about.
                color = (0, 0, 255) if "shoulder" in name or "hip" in name else (0, 255, 0)
                cv2.circle(canvas, pt, 4, color, -1, cv2.LINE_AA)
        return canvas
