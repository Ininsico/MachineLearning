"""Live CITE-Net leaf-health server.

Run from the repository root:
    python server/app.py
Then open http://127.0.0.1:5000
"""
from __future__ import annotations

import base64
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from citenet import CLASSES, CITENet, preprocess  # noqa: E402
from paths import MODEL, RESULTS, TEST_DIR  # noqa: E402

torch.set_num_threads(8)
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

_MODEL = CITENet(num_classes=len(CLASSES))
_MODEL.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True), strict=True)
_MODEL.eval()

_DISPLAY_SIZE = 360


class GradCAM:
    """Grad-CAM on the last residual block, using the activation tensor directly."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        layer.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self.activations = output

    def compute(self, logits: torch.Tensor, class_idx: int) -> np.ndarray:
        grads = torch.autograd.grad(logits[0, class_idx], self.activations)[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))[0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()


_GRADCAM = GradCAM(_MODEL, _MODEL.layer4)


def _data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _overlay(image: Image.Image, cam: np.ndarray) -> Image.Image:
    base = np.asarray(image.convert("RGB").resize((96, 96), Image.LANCZOS), np.float32) / 255.0
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((96, 96), Image.BILINEAR)
    v = np.asarray(cam_img, np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0, 1)
    heat = np.stack([r, g, b], axis=-1)
    blended = np.clip(0.55 * base + 0.45 * heat, 0, 1)
    return Image.fromarray((blended * 255).astype(np.uint8)).resize(
        (_DISPLAY_SIZE, _DISPLAY_SIZE), Image.LANCZOS
    )


def predict_image(image: Image.Image, source: str = "upload") -> dict:
    image = image.convert("RGB")
    start = time.perf_counter()
    x = preprocess([image])
    logits = _MODEL(x)
    probs = torch.softmax(logits, dim=1)[0].detach().numpy()
    idx = int(np.argmax(probs))
    cam = _GRADCAM.compute(logits, idx)
    latency = (time.perf_counter() - start) * 1000.0
    order = np.argsort(-probs)
    return {
        "prediction": CLASSES[idx],
        "confidence": float(probs[idx]),
        "probabilities": [
            {"label": CLASSES[i], "probability": float(probs[i])} for i in order
        ],
        "image": _data_url(image.resize((_DISPLAY_SIZE, _DISPLAY_SIZE), Image.LANCZOS)),
        "gradcam": _data_url(_overlay(image, cam)),
        "latency_ms": round(latency, 1),
        "source": source,
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL.name, "classes": CLASSES})


@app.get("/api/metrics")
def metrics():
    path = RESULTS / "metrics.json"
    if path.exists():
        return jsonify(json.loads(path.read_text()))
    return jsonify({"note": "run src/evaluate.py to generate results/metrics.json"})


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "no file in request"}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "empty filename"}), 400
    try:
        image = Image.open(file.stream)
        image.load()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"cannot read image: {exc}"}), 400
    return jsonify(predict_image(image, source=file.filename))


@app.get("/api/sample")
def sample():
    images = sorted((TEST_DIR / "test").glob("*.png"))
    if not images:
        return jsonify({"error": "no sample images installed"}), 404
    path = random.choice(images)
    with Image.open(path) as image:
        return jsonify(predict_image(image, source=f"held-out test image: {path.name}"))


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "file too large (max 8 MB)"}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
