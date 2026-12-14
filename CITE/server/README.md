# CITE leaf-health server

A small Flask app that loads `CITE_model.pt` once and serves real-time CPU inference.

## Run

From the repository root:

```bash
pip install -r requirements.txt
python server/app.py
```

Open <http://127.0.0.1:5000>.

## What it does

* accepts a PNG/JPG upload (drag-and-drop or file picker, max 8 MB);
* runs the supplied `preprocess()` + `CITENet(num_classes=6)` unchanged;
* returns the predicted class, confidence, all six class probabilities and a **Grad-CAM** heatmap;
* `Try a held-out test image` runs a random image from `data/test_private/test` (never trained on);
* reads the metric strip from `results/metrics.json`.

Tested on this machine: `data/train/train_0000.png` → `rust` at 96.0% in ~17 ms (warm); the first
request after model load is ~160 ms.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | UI |
| GET | `/health` | model status and class list |
| GET | `/api/metrics` | the contents of `results/metrics.json` |
| POST | `/predict` | multipart `file`; returns prediction + probabilities + Grad-CAM |
| GET | `/api/sample` | prediction for a random held-out test image |

## Grad-CAM

The heatmap is computed from the last residual block (`layer4`). The gradient of the predicted class
with respect to that activation is globally averaged to channel weights, multiplied back, ReLU'd and
normalised. Warmer colours are regions that increased the predicted class score. This is a diagnostic
view, not a segmentation mask.

## Notes

* CPU only; `torch.set_num_threads(8)`.
* The model and class order are fixed by the participant kit.
* The server is for demonstration; the official scorer is `judges/CITE_AIML_Judges_Kit/evaluate.py`
  (not bundled in the submission).
