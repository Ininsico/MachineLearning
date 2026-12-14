# 01 — Problem, classes and scoring

## Goal

Fine-tune the supplied **CITE-Net** (a ~2M-parameter residual CNN pre-trained on synthetic textures) to
classify 96×96 leaf photos into six classes:

| Class | Training photos | Test photos |
|---|---:|---:|
| `healthy` | 150 | 150 |
| `rust` | 110 | 150 |
| `leaf_spot` | 90 | 150 |
| `blight` | 75 | 150 |
| `powdery_mildew` | 65 | 150 |
| `mosaic` | 50 | 150 |
| **Total** | **540** | **900** |

The training set is intentionally imbalanced. The hidden test is balanced and was photographed with a
different camera (different light, white balance, background, blur and noise).

## Scoring

The official scorer computes **macro** precision, recall and F1 on the 900 test images:

```
test score = (macro precision + macro recall + macro F1) / 3
gap        = train F1 − test F1
penalty    = 0.5 × max(0, gap − 0.03)
FINAL      = test score − penalty
```

The first 3 points of gap are free. A model that memorises the training set raises `train F1` but pays
0.5× the excess gap. This is why the report focuses on the train/test gap as well as raw accuracy.

## Hard rules respected

* **CPU only.** No GPU, no cloud GPU. The code uses `torch.set_num_threads(8)`.
* **Architecture unchanged.** `CITENet` in `src/citenet.py` is the supplied file, byte-for-byte.
* **`preprocess()` unchanged.** Resize to 96×96, RGB, `pixel/255`, normalise with mean 0.5 and std 0.25.
* **Only supplied training photos.** No external images, no hand-labelling, no test labels in training.
* **One final model.** `CITE_model.pt`, a strict `CITENet(num_classes=6)` state dict.

## Deliverables

| File | Description |
|---|---|
| `CITE_model.pt` | final 6-class state dict, strict-loadable by `CITENet(num_classes=6)` |
| `CITE_notebook.ipynb` | end-to-end training code, last cell saves the SWA model |
| `CITE_report.md` | one-page overfitting/diagnosis report |
| `learning_curves.png` | required learning-curve figure |
| `results/` | full metrics, audit, comparison, figures, candidate checkpoints |
| `server/` | live upload + Grad-CAM demo |
| `tests/` | 19 automated checks |
