# 08 — Live server and Grad-CAM

## Run

```bash
pip install -r requirements.txt
python server/app.py
```

Open <http://127.0.0.1:5000>. The server loads `CITE_model.pt` once at startup.

![Server UI](../results/figures/server_ui.png)

## What it does

* Drag-and-drop or file-picker upload (PNG/JPG, max 8 MB).
* Converts to RGB and runs the supplied `preprocess()` unchanged.
* Forward pass with `CITENet(num_classes=6)` in `eval()` mode.
* Returns the predicted class, confidence, all six probabilities, and a Grad-CAM overlay.
* `Try a held-out test image` picks a random image from `data/test_private/test` and predicts it. The
  true label is **not** returned or displayed.
* The footer reads macro test F1, train F1, gap and FINAL from `results/metrics.json`.

## Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/` | — | HTML UI |
| GET | `/health` | — | `{status, model, classes}` |
| GET | `/api/metrics` | — | contents of `results/metrics.json` |
| POST | `/predict` | multipart `file` | prediction + probabilities + Grad-CAM |
| GET | `/api/sample` | — | prediction for a random held-out test image |

Example response:

```json
{
  "prediction": "rust",
  "confidence": 0.9597,
  "probabilities": [
    {"label": "rust", "probability": 0.9597},
    {"label": "leaf_spot", "probability": 0.0128}
  ],
  "image": "data:image/png;base64,...",
  "gradcam": "data:image/png;base64,...",
  "latency_ms": 34.0,
  "source": "train_0000.png"
}
```

## Grad-CAM

The hook captures the output of `layer4`, shape `(1, 256, 6, 6)`. For predicted class `c`:

```
α_k = (1/Z) Σ_{i,j} ∂ y^c / ∂ A^k_{ij}        # global-average-pooled gradients
L    = ReLU( Σ_k α_k · A^k )                  # class activation map, 6×6
L    = (L − min L) / (max L − min L + 1e-8)   # normalise to [0, 1]
```

`L` is resized to 96×96 and blended with the image: `0.55·image + 0.45·jet(L)`. Warmer colours are
regions that increased the predicted score. The figure below shows one correctly classified test image
per class:

![Grad-CAM grid](../results/figures/gradcam_grid.png)

This is a diagnostic view, not a segmentation mask: Grad-CAM is coarse (6×6) and class-discriminative,
not object-accurate.

## Latency

Measured on the submission machine (CPU, 8 threads):

| Request | Latency |
|---|---:|
| First prediction after model load | ~160 ms |
| Warm prediction (including Grad-CAM) | **12–34 ms** |
| Random held-out sample | ~13 ms |

## Files

```
server/
├── app.py                 # Flask app, model loading, Grad-CAM
├── templates/index.html   # UI
├── static/style.css       # dark theme, responsive layout
├── static/app.js          # drag/drop, fetch, probability bars
└── README.md
```

## Limits and safety

* Upload cap 8 MB (`MAX_CONTENT_LENGTH`).
* The server binds to `127.0.0.1` only.
* It never returns the test label; `data/test_private/` is used only to sample an image.
* Model inference is CPU-only and process-local; no external calls.
