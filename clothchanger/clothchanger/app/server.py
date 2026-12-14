"""FastAPI service that exposes the live try-on pipeline to the browser UI.

The app owns exactly one :class:`~clothchanger.pipeline.TryOnPipeline` and one
:class:`~clothchanger.pipeline.LiveRunner` (stored on ``app.state``), starts the
capture thread during startup and stops it on shutdown. Everything else here is
HTTP plumbing:

* ``/``                       the single-page UI (``app/static``),
* ``/api/stream``             the MJPEG stream the <img> tag points at,
* ``/api/frame.jpg``          one-shot snapshot of the streamed frame,
* ``/api/garments...``        upload/select/delete/preview garments,
* ``/api/params``             live tuning of the warp/blend/model settings,
* ``/api/live``               pause, mirror, quality, source and capture size,
* ``/api/sources``, ``/api/snapshot``, ``/api/reprocess``, ``/api/config/save``.

Settings edited here mutate the shared :class:`~clothchanger.config.Config`
in place, which is why a change takes effect on the next frame; they are only
written to disk when the client calls ``/api/config/save``.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..config import Config, load_config, save_config
from ..models.garment import GarmentType
from ..pipeline import LiveRunner, TryOnPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Which config keys the UI may change, and the range each one is clamped to.
# Anything not listed here is rejected by /api/params, so the UI can never push
# a nonsensical value (a negative feather, a 100x scale) into the pipeline.
EDITABLE = {
    "warp": {
        "scale": (0.4, 2.0),
        "offset_x": (-0.5, 0.5),
        "offset_y": (-0.4, 0.4),
        "shoulder_pad": (0.0, 0.35),
        "hem_overshoot": (0.0, 0.8),
        "sleeve_gain": (0.0, 1.2),
        "silhouette_follow": (0.0, 1.0),
        "vertical_fit": (0.0, 1.0),
        "wrinkle_strength": (0.0, 1.0),
        "wrinkle_scale": (0.01, 0.2),
        "temporal_smoothing": (0.0, 0.95),
    },
    "blend": {
        "opacity": (0.0, 1.0),
        "feather": (0, 41),
        "color_transfer": (0.0, 1.0),
        "shading_transfer": (0.0, 1.0),
        "shading_blur": (5, 151),
        "mask_erode": (0, 12),
        "occlude": (0.0, 1.0),
        "occlude_blur": (0.01, 0.25),
        "occlude_feather": (1, 61),
    },
    "model": {
        "conf": (0.05, 0.9),
        "iou": (0.1, 0.9),
    },
}

# Keys that must stay integers (an even Gaussian kernel size is invalid in OpenCV).
INT_FIELDS = {"feather", "shading_blur", "mask_erode", "occlude_feather"}


def _clamp_section(section: str, values: dict[str, Any]) -> dict[str, Any]:
    """Coerce and clamp one config section against :data:`EDITABLE`.

    Unknown keys and non-numeric values are dropped rather than rejected, so a
    partial or slightly malformed payload still applies its valid entries.
    Values are rounded for the fields that must be integers.
    """
    limits = EDITABLE.get(section, {})
    clean: dict[str, Any] = {}
    for key, value in values.items():
        if key not in limits:
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        low, high = limits[key]
        num = max(low, min(high, num))
        clean[key] = int(round(num)) if key in INT_FIELDS else float(num)
    return clean


def create_app(config: Config | None = None) -> FastAPI:
    """Build the FastAPI application around ``config`` (or the on-disk config).

    The pipeline and runner are created here, once, and shared by every request
    through ``app.state``. Models are loaded at construction time and warmed up
    in the startup hook so the first streamed frame is not a multi-second stall.
    """
    cfg = config or load_config()
    pipeline = TryOnPipeline(cfg)
    runner = LiveRunner(pipeline)

    app = FastAPI(title="ClothChanger", version="1.0.0")
    app.state.pipeline = pipeline
    app.state.runner = runner
    app.state.config = cfg

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.on_event("startup")
    def _startup() -> None:
        """Warm the models up, open the configured source and start capturing."""
        print("[clothchanger] warming up the models (one-off, so the first frame is instant)...")
        ms = pipeline.warmup()
        print(f"[clothchanger] warmup done in {ms / 1000:.1f}s; opening source {cfg.live.source!r}")
        if not runner.open_source(cfg.live.source):
            # Not fatal: the UI can pick another source through /api/live.
            print(f"[clothchanger] warning: {runner.error}")
        runner.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        """Stop the capture thread so the camera is released cleanly."""
        runner.stop()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        """Serve the single-page UI from ``app/static/index.html``."""
        page = STATIC_DIR / "index.html"
        if not page.exists():
            return HTMLResponse("<h1>ClothChanger</h1><p>UI assets missing.</p>", status_code=500)
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def status() -> dict:
        """Everything the UI polls: stats, backends, garments and current params."""
        garments = pipeline.library.list()
        return {
            "stats": runner.stats(),
            "backends": {
                **pipeline.describe(),
                "matting": getattr(pipeline.library, "matting_backend", "auto"),
            },
            "garments": garments,
            "active": pipeline.library.active_id,
            "live": {
                "quality_mode": cfg.live.quality_mode,
                "source": cfg.live.source,
                "width": cfg.live.width,
                "height": cfg.live.height,
            },
            "params": {
                "warp": asdict(cfg.warp),
                "blend": asdict(cfg.blend),
                "model": {
                    "conf": cfg.model.conf,
                    "iou": cfg.model.iou,
                },
            },
            "limits": EDITABLE,
        }

    @app.get("/api/stream")
    def stream(request: Request) -> StreamingResponse:
        """Stream the newest processed frame as multipart/x-mixed-replace MJPEG.

        Each part is the raw JPEG bytes plus a Content-Length header, which is
        what browsers expect from an MJPEG source. The loop is driven by the
        async sleep rather than by the capture thread: it simply re-reads
        ``runner.latest_jpeg()`` (a plain pointer swap under the runner's lock)
        at ``max_stream_fps``, so a slow client cannot stall the pipeline and
        the same frame is served to any number of viewers.
        """
        boundary = "clothchangerframe"

        async def generate():
            """Yield MJPEG parts until the client disconnects.

            Framing per part: boundary line, Content-Type, Content-Length, blank
            line, the JPEG bytes, then CRLF. The Content-Length is what lets a
            browser parse the concatenated JPEGs out of one endless response.
            """
            delay = 1.0 / max(1, cfg.live.max_stream_fps)
            while True:
                if await request.is_disconnected():
                    break
                jpeg = runner.latest_jpeg()
                if jpeg is not None:
                    yield (
                        b"--" + boundary.encode() + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                        + jpeg + b"\r\n"
                    )
                await asyncio.sleep(delay)
            # Closing boundary: tells the browser the stream ended normally.
            yield b"--" + boundary.encode() + b"--\r\n"

        return StreamingResponse(
            generate(),
            media_type=f"multipart/x-mixed-replace; boundary={boundary}",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
        )

    @app.get("/api/frame.jpg")
    def frame_jpg() -> Response:
        """Return the current frame as a single JPEG (503 before the first frame)."""
        jpeg = runner.latest_jpeg()
        if jpeg is None:
            raise HTTPException(status_code=503, detail="no frame available yet")
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/garments")
    def list_garments() -> dict:
        """List the loaded garments and the active selection."""
        return {"garments": pipeline.library.list(), "active": pipeline.library.active_id}

    @app.post("/api/garments")
    async def add_garment(
        request: Request,
        name: str = Query(default=""),
        type: str = Query(default=""),
        persist: bool = Query(default=True),
    ) -> dict:
        """Upload a garment photo as the raw request body.

        Matting is CPU-heavy, so it runs in a worker thread (``asyncio.to_thread``)
        to keep the event loop - and therefore the MJPEG stream - responsive.
        """
        data = await request.body()
        if not data:
            raise HTTPException(status_code=400, detail="empty body")
        # Fall back to a timestamped name so two anonymous uploads stay distinct.
        label = name or f"garment-{int(time.time())}"
        gtype = type or None
        try:
            garment = await asyncio.to_thread(
                pipeline.library.add_from_bytes, data, label, gtype, persist
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "garment": garment.to_dict(), "garments": pipeline.library.list()}

    @app.post("/api/garments/example")
    def add_example() -> dict:
        """Load the first bundled sample garment from ``assets/samples``."""
        from pathlib import Path as _Path

        examples = sorted((_Path(cfg.garment_dir).parent / "samples").glob("*.png"))
        if not examples:
            raise HTTPException(status_code=404, detail="no sample garments available")
        raw = np.fromfile(str(examples[0]), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        garment = pipeline.library.add_from_bytes(
            cv2.imencode(".png", image)[1].tobytes(), name=examples[0].stem, persist=False
        )
        return {"ok": True, "garment": garment.to_dict(), "garments": pipeline.library.list()}

    @app.post("/api/garments/{garment_id}/select")
    def select_garment(garment_id: str) -> dict:
        """Make ``garment_id`` the garment the pipeline wears."""
        if not pipeline.library.select(garment_id):
            raise HTTPException(status_code=404, detail="garment not found")
        return {"ok": True, "active": garment_id}

    @app.post("/api/garments/{garment_id}/type")
    def set_type(garment_id: str, type: str = Query(...)) -> dict:
        """Override the auto-detected garment type (upper/lower/dress/...)."""
        garment = pipeline.library.get(garment_id)
        if garment is None:
            raise HTTPException(status_code=404, detail="garment not found")
        garment.type = GarmentType.coerce(type, garment.type)
        return {"ok": True, "garment": garment.to_dict()}

    @app.delete("/api/garments/{garment_id}")
    def delete_garment(garment_id: str) -> dict:
        """Remove a garment, its cached copies and its persisted file."""
        if not pipeline.library.remove(garment_id):
            raise HTTPException(status_code=404, detail="garment not found")
        return {"ok": True, "garments": pipeline.library.list()}

    @app.get("/api/garments/{garment_id}/preview.png")
    def garment_preview(garment_id: str) -> Response:
        """Thumbnail of a garment (RGBA, downscaled to at most 240 px tall)."""
        garment = pipeline.library.get(garment_id)
        if garment is None:
            raise HTTPException(status_code=404, detail="garment not found")
        h, w = garment.rgba.shape[:2]
        scale = min(1.0, 240.0 / max(1, h))
        if scale < 1.0:
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            buf = cv2.resize(garment.rgba, size, interpolation=cv2.INTER_AREA)
        else:
            buf = garment.rgba
        ok, encoded = cv2.imencode(".png", buf)
        if not ok:
            raise HTTPException(status_code=500, detail="encode failed")
        return Response(content=encoded.tobytes(), media_type="image/png")

    @app.get("/api/garments/{garment_id}/flat.png")
    def garment_flat(garment_id: str) -> Response:
        """Garment composited over a light grey card (its alpha flattened to RGB)."""
        garment = pipeline.library.get(garment_id)
        if garment is None:
            raise HTTPException(status_code=404, detail="garment not found")
        h, w = garment.rgba.shape[:2]
        canvas = np.full((h, w, 3), 245, np.uint8)
        alpha = (garment.alpha.astype(np.float32) / 255.0)[:, :, None]
        canvas = (canvas * (1 - alpha) + garment.rgb * alpha).astype(np.uint8)
        ok, encoded = cv2.imencode(".png", canvas)
        if not ok:
            raise HTTPException(status_code=500, detail="encode failed")
        return Response(content=encoded.tobytes(), media_type="image/png")

    @app.post("/api/params")
    def update_params(payload: dict = Body(...)) -> dict:
        """Apply clamp-limited warp/blend/model changes to the live config."""
        applied: dict[str, Any] = {}
        for section in ("warp", "blend", "model"):
            values = payload.get(section)
            if not isinstance(values, dict):
                continue
            clean = _clamp_section(section, values)
            if not clean:
                continue
            target = getattr(cfg, section)
            # Only touch real dataclass fields so a typo in the payload is ignored.
            valid = {f.name for f in fields(target)}
            for key, value in clean.items():
                if key in valid:
                    setattr(target, key, value)
            applied[section] = clean
        return {"ok": True, "applied": applied}

    @app.post("/api/live")
    def update_live(payload: dict = Body(default={})) -> dict:
        """Pause/mirror/HUD, quality mode, source, capture size and garment height.

        Changing the source or the capture size requires tearing the capture
        device down and rebuilding it, which is done here (and the tracking
        history is reset because the scene changed).
        """
        restart = False
        if "enabled" in payload:
            runner.set_enabled(bool(payload["enabled"]))
        if "mirror" in payload:
            runner.set_mirror(bool(payload["mirror"]))
        if "hud" in payload:
            runner.set_hud(bool(payload["hud"]))
        if "quality_mode" in payload:
            mode = str(payload["quality_mode"]).lower()
            if mode in ("fast", "balanced", "quality"):
                cfg.live.quality_mode = mode
        if "infer_every" in payload:
            # Capped at 6: beyond that the pose is too stale to track a moving person.
            cfg.live.infer_every = max(1, min(6, int(payload["infer_every"])))
        if "source" in payload:
            cfg.live.source = str(payload["source"])
            restart = True
        if "capture_size" in payload:
            size = str(payload["capture_size"]).lower().replace(" ", "")
            table = {
                "640x480": (640, 480),
                "960x540": (960, 540),
                "1280x720": (1280, 720),
                "1920x1080": (1920, 1080),
            }
            if size in table:
                cfg.live.width, cfg.live.height = table[size]
                restart = True
        if "garment_height" in payload:
            cfg.garment.target_height = max(256, min(2048, int(payload["garment_height"])))

        if restart:
            ok = runner.open_source(cfg.live.source)
            if not ok:
                return JSONResponse({"ok": False, "error": runner.error}, status_code=400)
            pipeline.reset_tracking()
            runner.start()
        return {"ok": True, "stats": runner.stats()}

    @app.get("/api/sources")
    def sources() -> dict:
        """Probe camera indexes 0-3 and report the ones that deliver a frame.

        Opening and reading each device is the only reliable way to tell a real
        webcam from a virtual or busy one, so this does a full open/read/release
        cycle per index. It is synchronous and blocks the event loop for a few
        hundred milliseconds per missing device; the UI calls it on demand.
        """
        found = []
        for idx in range(4):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            opened = cap.isOpened()
            if opened:
                ok, _ = cap.read()
                if ok:
                    found.append(idx)
            cap.release()
        return {"cameras": found, "current": cfg.live.source}

    @app.post("/api/snapshot")
    def snapshot() -> dict:
        """Save the current frame to ``output/snapshots`` and return its path."""
        path = runner.snapshot()
        if path is None:
            raise HTTPException(status_code=503, detail="no frame to capture")
        return {"ok": True, "path": path}

    @app.post("/api/reprocess")
    async def reprocess() -> dict:
        """Re-run the latest frame at full quality and save it as a PNG.

        ``force_quality`` bypasses the frame skipping and uses the quality
        ``imgsz``; the live loop is paused for the duration so it cannot fight
        over the same pose state, and the render runs in a worker thread.
        """
        frame = runner.latest_frame()
        if frame is None:
            raise HTTPException(status_code=503, detail="no frame to process")
        if frame.shape[1] > 0 and cfg.live.mirror:
            frame = cv2.flip(frame, 1)
        runner.set_enabled(False)
        try:
            out, stats = await asyncio.to_thread(pipeline.process, frame, True)
        finally:
            runner.set_enabled(True)
        path = Path(cfg.output_dir) / "renders"
        path.mkdir(parents=True, exist_ok=True)
        target = path / f"render-{time.strftime('%Y%m%d-%H%M%S')}.png"
        ok, buf = cv2.imencode(".png", out)
        if ok:
            buf.tofile(str(target))
        return {"ok": True, "path": str(target), "stats": stats.to_dict()}

    @app.post("/api/config/save")
    def persist_config() -> dict:
        """Write the in-memory config (including UI edits) to ``config.json``."""
        path = save_config(cfg)
        return {"ok": True, "path": str(path)}

    return app


def main(host: str | None = None, port: int | None = None, config: Config | None = None) -> None:
    """Build the app and serve it with uvicorn until interrupted.

    ``host``/``port`` override the values in ``config.server``; both are used by
    the ``serve`` CLI command.
    """
    import uvicorn

    cfg = config or load_config()
    app = create_app(cfg)
    address = host or cfg.server.host
    number = port or cfg.server.port
    print(f"\n  ClothChanger live  ->  http://{address}:{number}\n")
    uvicorn.run(app, host=address, port=number, log_level="warning")


if __name__ == "__main__":
    main()
