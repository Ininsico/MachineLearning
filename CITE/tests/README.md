# Tests

Run from the repository root:

```bash
python -m pytest tests -q
```

Expected: **19 passed**.

## What is covered

| File | Checks |
|---|---|
| `test_model.py` | model strict-loads into `CITENet(6)`; parameter count 1.8–2.2M; no NaN/Inf in the state dict; fixed `preprocess()` shape/range; deterministic eval forward; held-out accuracy on a stratified 150-image sample; notebook code cells compile and save the model; fixed split is disjoint and stratified |
| `test_audit.py` | no exact train/test duplicates; no perceptual pair >0.99; split overlap 0; 432/108 sizes; class counts match the problem statement; supplied code/weights flags; image geometry |
| `test_metrics.py` | recomputes precision, recall, F1 and train F1 from `CITE_model.pt` and matches `results/metrics.json` to 1e-6; checks the score formula, gap, penalty and final; SWA is the best candidate; audit fields present |
| `test_server.py` | `/health`, `/api/metrics`, `/predict` upload (6 probabilities summing to 1 + Grad-CAM data URL), `/api/sample`, invalid upload rejected with 400 |
| `test_audit.py` + `test_model.py` | notebook validity and data integrity are part of the same suite |

## Notes

* `test_metrics.py` loads all 900 test images and all 540 train images once per session; the whole suite
  takes ~15–20 s on the submission CPU.
* The server test imports the Flask app directly and uses the test client; no port is opened.
* The tests are the guard against stale reported numbers: if `CITE_model.pt` is replaced, the metric
  test fails unless the reports are regenerated.
