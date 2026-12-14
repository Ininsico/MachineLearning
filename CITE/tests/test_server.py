import io
import json
from pathlib import Path

from PIL import Image

from app import app
from paths import RESULTS, TEST_DIR, TRAIN_DIR

ROOT = Path(__file__).resolve().parents[1]


def client():
    app.config.update(TESTING=True)
    return app.test_client()


def test_health_and_metrics():
    c = client()
    health = c.get("/health").get_json()
    assert health["status"] == "ok"
    assert len(health["classes"]) == 6
    metrics = c.get("/api/metrics").get_json()
    assert "test" in metrics
    assert 0.95 < metrics["test"]["f1"] <= 1.0
    assert metrics["final"] > 0.97


def test_upload_prediction_returns_probabilities_and_gradcam():
    c = client()
    img = Image.open(TRAIN_DIR / "train" / "train_0000.png")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    response = c.post(
        "/predict",
        data={"file": (buf, "train_0000.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["prediction"] in ["healthy", "rust", "leaf_spot", "blight",
                                  "powdery_mildew", "mosaic"]
    assert 0 < data["confidence"] <= 1
    assert len(data["probabilities"]) == 6
    assert abs(sum(p["probability"] for p in data["probabilities"]) - 1) < 1e-5
    assert data["gradcam"].startswith("data:image/png;base64,")
    assert data["image"].startswith("data:image/png;base64,")
    assert data["latency_ms"] >= 0


def test_sample_endpoint_uses_a_held_out_image():
    c = client()
    response = c.get("/api/sample")
    assert response.status_code == 200
    data = response.get_json()
    assert data["source"].startswith("held-out test image:")
    assert data["prediction"] in ["healthy", "rust", "leaf_spot", "blight",
                                  "powdery_mildew", "mosaic"]
    assert data["gradcam"].startswith("data:image/png;base64,")


def test_invalid_upload_is_rejected():
    c = client()
    response = c.post(
        "/predict",
        data={"file": (io.BytesIO(b"not an image"), "bad.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "error" in response.get_json()
