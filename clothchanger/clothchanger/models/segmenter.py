from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import ModelConfig
from .registry import ModelRegistry, has_module


@dataclass
class SegResult:
    person_mask: np.ndarray
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))

    @property
    def found(self) -> bool:
        return self.person_mask.any()

    def primary_index(self) -> int:
        if len(self.boxes) == 0:
            return -1
        areas = (self.boxes[:, 2] - self.boxes[:, 0]) * (self.boxes[:, 3] - self.boxes[:, 1])
        return int(np.argmax(areas))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if num <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return (labels == best).astype(np.uint8) * 255


def _clean(mask: np.ndarray, kernel: int = 7) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return _largest_component(mask)


class PersonSegmenter:
    """Person segmentation with an Ultralytics backend and a torchvision fallback."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self.registry = ModelRegistry()
        self.device = self.config.resolve_device()
        self.backend_name = "none"
        self._model = None
        self._torch = None
        self._torchvision_ok = has_module("torchvision")
        self._load()

    def _load(self) -> None:
        weights = self.registry.resolve_seg(self.config.seg_weights)
        if weights is None and self.config.prefer_ultralytics and has_module("ultralytics"):
            weights = self.registry.fetch_seg("yolo11n-seg.pt")
        if weights is not None and has_module("ultralytics"):
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(weights))
                self.backend_name = "ultralytics:" + weights.name
                self._model.to(self.device)
                return
            except Exception as exc:
                print(f"[segmenter] ultralytics load failed ({exc}); falling back to torchvision")
        if self._torchvision_ok:
            self._load_torchvision()

    def _load_torchvision(self) -> None:
        try:
            import torch
            import torchvision

            self._torch = torch
            weights = torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=weights)
            model.eval()
            model.to(self.device)
            self._model = model
            self.backend_name = "torchvision:maskrcnn_resnet50_fpn"
        except Exception as exc:
            raise RuntimeError(
                "No person segmentation backend available. Install ultralytics or torchvision."
            ) from exc

    def infer(self, frame_bgr: np.ndarray) -> SegResult:
        if self.backend_name.startswith("ultralytics"):
            return self._infer_ultralytics(frame_bgr)
        return self._infer_torchvision(frame_bgr)

    def _infer_ultralytics(self, frame_bgr: np.ndarray) -> SegResult:
        result = self._model.predict(
            frame_bgr,
            imgsz=self.config.seg_imgsz,
            conf=self.config.conf,
            iou=self.config.iou,
            max_det=self.config.max_det,
            verbose=False,
            device=self.device,
            retina_masks=False,
        )[0]

        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        boxes: list[list[float]] = []
        scores: list[float] = []

        if result.boxes is not None and result.masks is not None and len(result.boxes) > 0:
            boxes_np = result.boxes.xyxy.cpu().numpy()
            cls_np = result.boxes.cls.cpu().numpy().astype(int)
            conf_np = result.boxes.conf.cpu().numpy()
            masks_np = result.masks.data.cpu().numpy()
            names = result.names or {}

            person_ids = {i for i, n in names.items() if str(n).lower() == "person"}
            if not person_ids and len(names) <= 1:
                person_ids = set(names.keys()) or {0}

            for i in range(len(boxes_np)):
                if int(cls_np[i]) not in person_ids:
                    continue
                m = masks_np[i]
                if m.shape[:2] != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                mask = np.maximum(mask, (m > 0.5).astype(np.uint8) * 255)
                boxes.append(boxes_np[i].tolist())
                scores.append(float(conf_np[i]))

        if mask.any():
            mask = _clean(mask)

        return SegResult(
            person_mask=mask,
            boxes=np.array(boxes, np.float32).reshape(-1, 4),
            scores=np.array(scores, np.float32),
        )

    def _infer_torchvision(self, frame_bgr: np.ndarray) -> SegResult:
        torch = self._torch
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        with torch.inference_mode():
            outputs = self._model([tensor])[0]

        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        boxes: list[list[float]] = []
        scores: list[float] = []

        labels = outputs.get("labels")
        if labels is None:
            return SegResult(person_mask=mask)
        labels_np = labels.cpu().numpy()
        keep = np.where(labels_np == 1)[0]
        masks = outputs["masks"].cpu().numpy()
        bx = outputs["boxes"].cpu().numpy()
        sc = outputs["scores"].cpu().numpy()

        for i in keep:
            if sc[i] < self.config.conf:
                continue
            m = masks[i, 0]
            resized = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = np.maximum(mask, (resized > 0.5).astype(np.uint8) * 255)
            boxes.append(bx[i].tolist())
            scores.append(float(sc[i]))

        if mask.any():
            mask = _clean(mask)

        result = SegResult(
            person_mask=mask,
            boxes=np.array(boxes, np.float32).reshape(-1, 4),
            scores=np.array(scores, np.float32),
        )
        if len(result.boxes) > 1:
            idx = result.primary_index()
            result.boxes = result.boxes[idx : idx + 1]
            result.scores = result.scores[idx : idx + 1]
        return result
