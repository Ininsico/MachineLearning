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

INT_FIELDS = {"feather", "shading_blur", "mask_erode", "occlude_feather"}


def _clamp_section(section: str, values: dict[str, Any]) -> dict[str, Any]:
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
        print("[clothchanger] warming up the models (one-off, so the first frame is instant)...")
        ms = pipeline.warmup()
        print(f"[clothchanger] warmup done in {ms / 1000:.1f}s; opening source {cfg.live.source!r}")
        if not runner.open_source(cfg.live.source):
            print(f"[clothchanger] warning: {runner.error}")
        runner.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        runner.stop()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        page = STATIC_DIR / "index.html"
        if not page.exists():
            return HTMLResponse("<h1>ClothChanger</h1><p>UI assets missing.</p>", status_code=500)
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def status() -> dict:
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
        boundary = "clothchangerframe"

        async def generate():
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
            yield b"--" + boundary.encode() + b"--\r\n"

        return StreamingResponse(
            generate(),
            media_type=f"multipart/x-mixed-replace; boundary={boundary}",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
        )

    @app.get("/api/frame.jpg")
    def frame_jpg() -> Response:
        jpeg = runner.latest_jpeg()
        if jpeg is None:
            raise HTTPException(status_code=503, detail="no frame available yet")
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/garments")
    def list_garments() -> dict:
        return {"garments": pipeline.library.list(), "active": pipeline.library.active_id}

    @app.post("/api/garments")
    async def add_garment(
        request: Request,
        name: str = Query(default=""),
        type: str = Query(default=""),
        persist: bool = Query(default=True),
    ) -> dict:
        data = await request.body()
        if not data:
            raise HTTPException(status_code=400, detail="empty body")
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
        if not pipeline.library.select(garment_id):
            raise HTTPException(status_code=404, detail="garment not found")
        return {"ok": True, "active": garment_id}

    @app.post("/api/garments/{garment_id}/type")
    def set_type(garment_id: str, type: str = Query(...)) -> dict:
        garment = pipeline.library.get(garment_id)
        if garment is None:
            raise HTTPException(status_code=404, detail="garment not found")
        garment.type = GarmentType.coerce(type, garment.type)
        return {"ok": True, "garment": garment.to_dict()}

    @app.delete("/api/garments/{garment_id}")
    def delete_garment(garment_id: str) -> dict:
        if not pipeline.library.remove(garment_id):
            raise HTTPException(status_code=404, detail="garment not found")
        return {"ok": True, "garments": pipeline.library.list()}

    @app.get("/api/garments/{garment_id}/preview.png")
    def garment_preview(garment_id: str) -> Response:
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
        applied: dict[str, Any] = {}
        for section in ("warp", "blend", "model"):
            values = payload.get(section)
            if not isinstance(values, dict):
                continue
            clean = _clamp_section(section, values)
            if not clean:
                continue
            target = getattr(cfg, section)
            valid = {f.name for f in fields(target)}
            for key, value in clean.items():
                if key in valid:
                    setattr(target, key, value)
            applied[section] = clean
        return {"ok": True, "applied": applied}

    @app.post("/api/live")
    def update_live(payload: dict = Body(default={})) -> dict:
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
        path = runner.snapshot()
        if path is None:
            raise HTTPException(status_code=503, detail="no frame to capture")
        return {"ok": True, "path": path}

    @app.post("/api/reprocess")
    async def reprocess() -> dict:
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
        path = save_config(cfg)
        return {"ok": True, "path": str(path)}

    return app


def main(host: str | None = None, port: int | None = None, config: Config | None = None) -> None:
    import uvicorn

    cfg = config or load_config()
    app = create_app(cfg)
    address = host or cfg.server.host
    number = port or cfg.server.port
    print(f"\n  ClothChanger live  ->  http://{address}:{number}\n")
    uvicorn.run(app, host=address, port=number, log_level="warning")


if __name__ == "__main__":
    main()
