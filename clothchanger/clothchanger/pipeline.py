"""Single-frame try-on logic and the live capture/streaming runner.

Two objects live here:

* :class:`TryOnPipeline` -- the per-frame algorithm. It takes a BGR frame and
  runs segment -> pose -> (occlude) -> warp -> blend, returning the modified
  frame plus a :class:`FrameStats` record of what happened and how long each
  stage took.
* :class:`LiveRunner` -- the real-time shell around that algorithm. It owns the
  capture device on a background thread, feeds frames through the pipeline,
  renders the HUD, JPEG-encodes the result and publishes the newest encoded
  frame for the HTTP layer to serve.

The two are deliberately separate: the pipeline is stateless apart from the
per-frame caches it keeps for the `infer_every` optimisation, while all
mutable live state (device handle, counters, published JPEG) belongs to the
runner.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .models.blend import Blender
from .models.garment import GarmentLibrary
from .models.occlude import BodyOccluder
from .models.poser import PoseEstimator, PoseResult
from .models.registry import backend_report
from .models.segmenter import PersonSegmenter
from .models.warp import WarpEngine


@dataclass
class FrameStats:
    """Per-frame diagnostics, surfaced to the UI status panel and the HUD."""

    fps: float = 0.0
    capture_fps: float = 0.0
    infer_ms: float = 0.0
    warp_ms: float = 0.0
    blend_ms: float = 0.0
    occlude_ms: float = 0.0
    total_ms: float = 0.0
    frames: int = 0
    person: bool = False
    placed: bool = False
    garment: str | None = None
    reason: str = "starting"

    def to_dict(self) -> dict:
        """Return the stats as rounded JSON-friendly primitives."""
        return {
            "fps": round(self.fps, 1),
            "capture_fps": round(self.capture_fps, 1),
            "infer_ms": round(self.infer_ms, 1),
            "warp_ms": round(self.warp_ms, 1),
            "blend_ms": round(self.blend_ms, 1),
            "occlude_ms": round(self.occlude_ms, 1),
            "total_ms": round(self.total_ms, 1),
            "frames": self.frames,
            "person": self.person,
            "placed": self.placed,
            "garment": self.garment,
            "reason": self.reason,
        }


class TryOnPipeline:
    """Single-frame try-on: segment, pose, warp, blend."""

    def __init__(self, config: Config | None = None, library: GarmentLibrary | None = None):
        """Build the pipeline and load every model backend.

        Model loading happens eagerly here (segmenter, poser) because the
        pipeline is normally constructed once at process start; `warmup` then
        pays the first-inference cost before the UI goes live.
        """
        self.config = config or Config()
        self.library = library or GarmentLibrary(self.config.garment, self.config.garment_dir)
        self.segmenter = PersonSegmenter(self.config.model)
        self.poser = PoseEstimator(self.config.model)
        self.warper = WarpEngine(self.config.warp)
        self.blender = Blender(self.config.blend)
        self.occluder = BodyOccluder(self.config.blend)
        self._frame_index = 0
        self._last_seg = None
        self._last_pose = PoseResult()

    def describe(self) -> dict:
        """Report which backends and weights are actually in use."""
        report = backend_report(self.config.model)
        report["segmenter"] = self.segmenter.backend_name
        report["poser"] = self.poser.backend_name
        report["matting"] = "pending"
        return report

    def _imgsz(self) -> int:
        """Pick the segmentation input size for the current quality mode.

        `fast` uses the small size, `quality` the large one and `balanced` the
        midpoint. The result is snapped down to a multiple of 32 (the YOLO
        stride) and floored at 32 so the letterbox stays valid.
        """
        mode = (self.config.live.quality_mode or "balanced").lower()
        if mode == "fast":
            value = self.config.live.fast_imgsz
        elif mode == "quality":
            value = self.config.live.quality_imgsz
        else:
            value = (self.config.live.fast_imgsz + self.config.live.quality_imgsz) // 2
        return max(32, (int(value) // 32) * 32)

    def process(self, frame_bgr: np.ndarray, force_quality: bool = False) -> tuple[np.ndarray, FrameStats]:
        """Run one full try-on pass over ``frame_bgr``.

        Returns the frame to display (the input itself when the garment cannot
        be placed, so the caller can always show something) and the stats that
        explain the outcome through ``FrameStats.reason``.

        ``force_quality`` is used by the still-image CLI and the "reprocess"
        endpoint: it ignores the `infer_every` frame skipping and runs at the
        full quality resolution.
        """
        stats = FrameStats()
        t_start = time.perf_counter()

        cfg = self.config
        imgsz = self.config.live.quality_imgsz if force_quality else self._imgsz()
        every = 1 if force_quality else max(1, int(cfg.live.infer_every))
        run_infer = force_quality or (self._frame_index % every == 0)

        t0 = time.perf_counter()
        if run_infer:
            seg = self.segmenter.infer(frame_bgr)
            # Reuse the segmentation box to crop the pose model around the body;
            # it keeps shoulders/hips precise even when the person is small.
            pose = self.poser.infer(
                frame_bgr,
                person_box=seg.boxes[seg.primary_index()] if len(seg.boxes) else None,
                imgsz=imgsz,
            )
            if cfg.warp.temporal_smoothing > 0:
                pose = self.poser.smooth(pose, alpha=float(cfg.warp.temporal_smoothing))
            self._last_seg = seg
            self._last_pose = pose
        else:
            # Frame skipping: reuse the previous inference so warping still
            # tracks the last known pose on the in-between frames.
            seg = self._last_seg
            pose = self._last_pose
        stats.infer_ms = (time.perf_counter() - t0) * 1000.0
        self._frame_index += 1

        out = frame_bgr
        if seg is None or pose is None or not pose.found:
            stats.person = False
            stats.reason = "no person detected"
            stats.total_ms = (time.perf_counter() - t_start) * 1000.0
            return out, stats

        stats.person = True
        # Ask the library for the active garment already resized to the
        # configured working height (the library caches per-height copies).
        garment = self.library.active(height=cfg.garment.target_height)
        if garment is None:
            stats.reason = "no garment selected"
            stats.total_ms = (time.perf_counter() - t_start) * 1000.0
            return out, stats

        stats.garment = garment.name

        # Occlusion runs before warping: it flattens the clothing the new
        # garment will cover, so the original fabric cannot bleed through the
        # seams or the sleeves afterwards.
        t0 = time.perf_counter()
        region = None
        if cfg.blend.occlude > 0.0:
            region = self.occluder.build_region(pose, seg, garment.type, out.shape)
            if region is not None:
                out = self.occluder.apply(out, region)
        stats.occlude_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        placement = self.warper.build_placement(pose, seg, garment, out.shape)
        if placement is None:
            stats.reason = "body landmarks too small"
            stats.total_ms = (time.perf_counter() - t_start) * 1000.0
            return out, stats
        warp = self.warper.warp(garment, placement, seg)
        stats.warp_ms = (time.perf_counter() - t0) * 1000.0
        if warp is None:
            stats.reason = "garment would fall outside the frame"
            stats.total_ms = (time.perf_counter() - t_start) * 1000.0
            return out, stats

        t0 = time.perf_counter()
        out, painted = self.blender.blend(out, warp, seg)
        stats.blend_ms = (time.perf_counter() - t0) * 1000.0
        stats.placed = painted
        stats.reason = "wearing " + garment.name if painted else "garment not visible in frame"
        stats.total_ms = (time.perf_counter() - t_start) * 1000.0
        return out, stats

    def warmup(self) -> float:
        """One throwaway inference so the first real frame is not stalled by CUDA init."""
        blank = np.zeros((384, 384, 3), np.uint8)
        t0 = time.perf_counter()
        try:
            self.segmenter.infer(blank)
            self.poser.infer(blank, imgsz=self._imgsz())
        except Exception as exc:
            print(f"[pipeline] warmup skipped: {exc}")
        return (time.perf_counter() - t0) * 1000.0

    def reset_tracking(self) -> None:
        """Forget the cached pose/segmentation so a new source starts clean."""
        self.poser.reset()
        self._last_seg = None
        self._last_pose = PoseResult()
        self._frame_index = 0


class LiveRunner:
    """Owns the capture thread and publishes the newest processed JPEG."""

    def __init__(self, pipeline: TryOnPipeline):
        """Wrap ``pipeline``; no capture device is opened until `start`."""
        self.pipeline = pipeline
        self.config = pipeline.config
        self._capture = None
        self._thread: threading.Thread | None = None
        # _stop wakes the loop immediately on shutdown; _lock guards the single
        # published frame so the HTTP handlers can read it without tearing.
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._stats = FrameStats()
        self._source_label = ""
        self._error: str | None = None
        self._last_decode = 0.0
        self._last_frames = 0
        self._last_fps_time = time.time()
        self._fps = 0.0
        self._capture_frames = 0
        self._capture_fps = 0.0
        self._total_frames = 0
        self._static_frame: np.ndarray | None = None
        self._mirror = bool(self.config.live.mirror)
        self._enabled = True
        self._capture_ok = True
        self._hud = True
        self._snapshot_dir = Path(self.config.output_dir) / "snapshots"

    @property
    def running(self) -> bool:
        """True while the capture thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def error(self) -> str | None:
        """Last source-open failure message, or None."""
        return self._error

    def open_source(self, source: str | None = None) -> bool:
        """(Re)bind the capture source, stopping any running loop first.

        ``source`` overrides ``config.live.source`` for this call. Returns False
        and leaves `error` populated when the device/file cannot be opened.
        """
        self.stop()
        src = str(source if source is not None else self.config.live.source)
        self._source_label = src
        self._error = None
        self._static_frame = None
        self._capture = None
        if self._attach_source(src):
            return True
        self._error = f"cannot open source: {src}"
        return False

    def _attach_source(self, src: str) -> bool:
        """Bind the capture object (or a still frame) for `src`.

        ``demo``/``static``/``image`` synthesise a stand-in frame so the UI can
        be used without a camera; an image path becomes a single still frame
        that is republished forever; anything else is treated as a camera index,
        a video file or a stream URL.
        """
        if src.lower() in ("demo", "static", "image"):
            self._static_frame = self._make_demo_frame()
            self._source_label = "demo"
            return True

        path = Path(src)
        if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            # imdecode/fromfile instead of imread so non-ASCII paths work on Windows.
            still = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if still is not None:
                self._static_frame = still
                self._source_label = path.name
                return True

        if src.isdigit():
            # A numeric source is a camera index. Try the default backend first
            # and retry with DirectShow, which is what actually works for most
            # webcams on Windows.
            cap = cv2.VideoCapture(int(src))
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
        elif path.exists():
            cap = cv2.VideoCapture(str(path))
        else:
            cap = cv2.VideoCapture(src)

        if not cap.isOpened():
            cap.release()
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.live.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.live.height)
        if src.isdigit():
            cap.set(cv2.CAP_PROP_FPS, self.config.live.fps)
            try:
                # Keep only the newest frame in the driver queue: a stale buffer
                # is what makes a live stream lag behind the person.
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        self._capture = cap
        return True

    def _reopen_capture(self) -> bool:
        """Drop a wedged capture and try to take the device again."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None
        if self._static_frame is not None:
            return True
        label = self._source_label
        if not label:
            return False
        src = self.config.live.source if label == "demo" else label
        ok = self._attach_source(src)
        self._capture_ok = ok
        return ok

    def _make_demo_frame(self) -> np.ndarray:
        """Synthesise a simple standing figure for camera-less demos."""
        h, w = int(self.config.live.height), int(self.config.live.width)
        frame = np.full((h, w, 3), 235, np.uint8)
        cv2.rectangle(frame, (0, int(h * 0.72)), (w, h), (206, 206, 206), -1)
        cx = w // 2
        skin = (176, 196, 222)
        body = (120, 120, 128)
        # Head, torso, legs and arms are all placed as fractions of the frame
        # size so the stand-in looks the same at any resolution.
        cv2.circle(frame, (cx, int(h * 0.22)), int(h * 0.09), skin, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, int(h * 0.5)), (int(w * 0.11), int(h * 0.24)), 0, 0, 360, body, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, int(h * 0.94)), (int(w * 0.08), int(h * 0.26)), 0, 180, 360, (90, 90, 96), -1, cv2.LINE_AA)
        cv2.line(frame, (cx - int(w * 0.08), int(h * 0.32)), (cx - int(w * 0.16), int(h * 0.62)), skin, int(h * 0.05), cv2.LINE_AA)
        cv2.line(frame, (cx + int(w * 0.08), int(h * 0.32)), (cx + int(w * 0.16), int(h * 0.62)), skin, int(h * 0.05), cv2.LINE_AA)
        return frame

    def start(self) -> bool:
        """Open the source if needed and launch the capture thread.

        Returns False when no source could be opened. Calling `start` on an
        already-running runner is a no-op that reports success.
        """
        if self.running:
            return True
        if self._capture is None and self._static_frame is None:
            if not self.open_source():
                return False
        self._stop.clear()
        self.pipeline.reset_tracking()
        self._thread = threading.Thread(target=self._loop, name="clothchanger-live", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the loop to exit, join it, then release the capture device."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None

    def set_enabled(self, value: bool) -> None:
        """Pause/resume try-on processing; the stream keeps running either way."""
        self._enabled = bool(value)

    def set_mirror(self, value: bool) -> None:
        """Enable/disable horizontal flipping of captured frames."""
        self._mirror = bool(value)

    def set_hud(self, value: bool) -> None:
        """Enable/disable the burned-in status overlay."""
        self._hud = bool(value)

    def latest_jpeg(self) -> bytes | None:
        """Return the most recently published JPEG, or None before the first frame."""
        with self._lock:
            return self._jpeg

    def latest_frame(self) -> np.ndarray | None:
        """Decode the published JPEG back into a BGR frame."""
        jpeg = self.latest_jpeg()
        if jpeg is None:
            return None
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)

    def stats(self) -> dict:
        """Snapshot of the published stats plus the runner's own live state."""
        with self._lock:
            data = self._stats.to_dict()
        data["running"] = self.running
        data["source"] = self._source_label
        data["error"] = self._error
        data["enabled"] = self._enabled
        data["mirror"] = self._mirror
        data["capture_ok"] = self._capture_ok
        return data

    def _read_frame(self) -> tuple[bool, np.ndarray | None]:
        """Grab the next frame from the still image or the capture device.

        A still source is throttled to ``config.live.fps`` so it behaves like a
        camera instead of spinning the CPU at full speed.
        """
        if self._static_frame is not None:
            time.sleep(1.0 / max(1, self.config.live.fps))
            return True, self._static_frame.copy()
        if self._capture is None:
            return False, None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def _publish(self, frame: np.ndarray, stats: FrameStats) -> None:
        """JPEG-encode ``frame`` and swap it in as the current stream frame.

        Encoding happens outside the lock (it is the slow part); the lock is
        only held for the pointer swap so readers never block on cv2.
        """
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.live.jpeg_quality)]
        )
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()
            self._stats = stats
        self._last_decode = time.time()

    def _draw_hud(self, frame: np.ndarray, stats: FrameStats) -> np.ndarray:
        """Burn the fps/backend/reason overlay into the frame (in place)."""
        lines = [
            f"{stats.fps:.0f} FPS  ({stats.total_ms:.0f} ms)",
            f"{self.pipeline.segmenter.backend_name}",
            ("PAUSED" if not self._enabled else stats.reason),
        ]
        y = 26
        for line in lines:
            # Draw dark first, then white on top: readable over any background.
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24
        return frame

    def _loop(self) -> None:
        """Capture thread body: read, mirror, process, meter, publish.

        Runs until `_stop` is set. Read failures are expected when a camera is
        unplugged or busy, so they are counted and retried rather than fatal:
        the device is reopened on the first failure and then periodically, and
        the last good frame keeps being published so the browser stream does
        not go black.
        """
        fails = 0
        while not self._stop.is_set():
            ok, frame = self._read_frame()
            if not ok or frame is None:
                fails += 1
                if self._static_frame is None:
                    # Reopen on the first miss (fast recovery) and every 45th
                    # afterwards so a permanently missing device does not spin.
                    if fails == 1 or fails % 45 == 0:
                        self._reopen_capture()
                        self.pipeline.reset_tracking()
                    self._capture_ok = False
                if fails % 10 == 1:
                    stats = FrameStats()
                    stats.fps = self._fps
                    stats.frames = self._total_frames
                    stats.reason = (
                        f"no frames from {self._source_label!r} - retrying (attempt {fails})"
                    )
                    last = self._last_published()
                    if last is not None:
                        self._publish(last, stats)
                self._stop.wait(0.05)
                continue

            fails = 0
            self._capture_ok = True

            if self._mirror:
                frame = cv2.flip(frame, 1)

            if self._enabled:
                frame, stats = self.pipeline.process(frame)
            else:
                stats = FrameStats()
                stats.person = False
                stats.garment = None
                stats.reason = "paused"

            # FPS is recomputed once per elapsed second, separately for
            # published frames and for frames pulled off the capture device.
            now = time.time()
            self._last_frames += 1
            self._capture_frames += 1
            self._total_frames += 1
            elapsed = now - self._last_fps_time
            if elapsed >= 1.0:
                self._fps = self._last_frames / elapsed
                self._capture_fps = self._capture_frames / elapsed
                self._last_frames = 0
                self._capture_frames = 0
                self._last_fps_time = now
            stats.fps = self._fps
            stats.capture_fps = self._capture_fps
            stats.frames = self._total_frames

            if self._hud:
                frame = self._draw_hud(frame, stats)

            self._publish(frame, stats)

    def _last_published(self) -> np.ndarray | None:
        """Decode the current published JPEG (used to hold the stream on error)."""
        with self._lock:
            jpeg = self._jpeg
        if jpeg is None:
            return None
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)

    def snapshot(self, prefix: str = "snap") -> str | None:
        """Write the current frame as a high-quality JPEG under output/snapshots.

        Returns the path written, or None when no frame is available or the
        encode fails. The filename embeds a timestamp plus the milliseconds so
        repeated snapshots inside one second do not overwrite each other.
        """
        frame = self.latest_frame()
        if frame is None:
            return None
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = self._snapshot_dir / f"{prefix}-{stamp}-{int(time.time() * 1000) % 1000:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            return None
        buf.tofile(str(target))
        return str(target)
