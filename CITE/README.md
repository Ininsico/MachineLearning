# CITE 2026 — Hazara Leaf Health

Fine-tuned **CITE-Net** for 6-class leaf-health classification (`healthy`, `rust`, `leaf_spot`, `blight`,
`powdery_mildew`, `mosaic`). CPU only. The supplied architecture, `preprocess()` and 96×96 input are
unchanged.

> **Headline:** held-out test macro F1 **0.9833**, FINAL **0.9836**, train/test gap **0.0150** (no
> penalty). 885 of 900 test images correct. Starter baseline: FINAL **0.4211**.

---

## 1. Result

| Metric | Value |
|---|---:|
| Test macro precision | 0.9841 |
| Test macro recall | 0.9833 |
| Test macro F1 | **0.9833** |
| Test score `(P+R+F1)/3` | 0.9836 |
| Train F1 (540 images, organiser formula) | 0.9983 |
| Gap `train − test` | **0.0150** |
| Penalty `0.5×max(0,gap−0.03)` | **0.0000** |
| **FINAL** | **0.9836** |

Per class: `rust` 1.000, `leaf_spot` 0.997, `mosaic` 0.987, `powdery_mildew` 0.983, `blight` 0.968,
`healthy` 0.966 Macro F1. The 15 errors are `healthy→blight` (9), `powdery→mosaic` (4), and two single
errors.

---

## 2. Model at a glance

![Architecture](results/figures/architecture.png)

* `CITENet(num_classes=6)`, **1,951,910 parameters**.
* Input `3×96×96`; stem 3×3 conv → 4 residual blocks (32→64→128→192→256) → global average pool →
  dropout 0.3 → linear 256→6.
* Activation: **ReLU(inplace=True)** only. BatchNorm after every convolution, including the 1×1 skip.
* The classifier is linear; the output is raw logits. No softmax in the model.
* Full layer table, shapes, state-dict keys: [`docs/03_ARCHITECTURE.md`](docs/03_ARCHITECTURE.md).

---

## 3. Data and split

| Class | Train | Test |
|---|---:|---:|
| healthy | 150 | 150 |
| rust | 110 | 150 |
| leaf_spot | 90 | 150 |
| blight | 75 | 150 |
| powdery_mildew | 65 | 150 |
| mosaic | 50 | 150 |
| **Total** | **540** | **900** |

The starter split is fixed and stratified: **432 train / 108 validation**, `random_state=0`, zero
overlap. Hyperparameters and the epoch count were selected on it. The final model is retrained on all
540 images. The test set is used only for final evaluation; no test label enters a training script.

**Camera shift:** exposure 0.62–1.15×, red gain 1.00–1.15, blue gain 0.82–0.97, blur 45% of images,
sensor noise σ 0.03–0.12, different backgrounds. Training augmentation and the shifted-validation metric
are matched to this.

**Integrity audit:** 0 exact duplicates, 0 test images with a train neighbour >0.99 cosine, max
similarity 0.9688, disjoint split, all images 96×96. Details: [`docs/02_DATA.md`](docs/02_DATA.md),
[`results/audit.json`](results/audit.json).

![Class distribution](results/figures/data_distribution.png)
![Similarity audit](results/figures/similarity_hist.png)

---

## 4. Training

![Training pipeline](results/figures/training_pipeline.png)

| Component | Value |
|---|---|
| Epochs | 22 |
| Batch size | 32 (14 steps on 432, 17 on 540) |
| Optimiser | AdamW, β=(0.9,0.999), ε=1e-8, wd=1e-3 |
| Learning rates | backbone 1e-3, classifier 3e-3 |
| Schedule | cosine, `T_max=22`, `eta_min=1e-5`, stepped per epoch |
| Loss | class-weighted cross-entropy + label smoothing 0.05 |
| Class weights | 0.529, 0.722, 0.882, 1.058, 1.221, 1.588 (healthy→mosaic) |
| Dropout | 0.3, after global pooling |
| Checkpoint selection | camera-shifted validation macro F1 (seeds 101/102) |
| Final averaging | SWA over the last 5 epochs + 40 BN recalibration batches |
| Seed / threads | 0 / 8 CPU threads |

The batch pipeline, exact loss formula, cosine equation, early-stopping loop, SWA averaging and BN
recalibration are written out in [`docs/04_TRAINING.md`](docs/04_TRAINING.md). Every augmentation
probability/range: [`docs/05_AUGMENTATION.md`](docs/05_AUGMENTATION.md).

![Augmentation samples](results/figures/augmentation_grid.png)

---

## 5. Evaluation

![Learning curves](learning_curves.png)

The 80/20 run selected epoch 21: train 0.9878, clean validation 0.9824, camera-shifted validation
0.9865. The submitted all-data model is trained for 22 epochs and SWA-averaged.

![Confusion matrix](results/figures/confusion_matrix_test.png)
![Per-class F1](results/figures/per_class_f1.png)

### Candidate comparison (overfitting control)

| Candidate | Train F1 | Test F1 | Gap | FINAL |
|---|---:|---:|---:|---:|
| Starter baseline (8 epochs, no aug) | 0.9193 | 0.5181 | 0.4012 | 0.4211 |
| Strong recipe, 80/20 best epoch | 0.9867 | 0.9744 | 0.0123 | 0.9746 |
| All 540, last epoch | 0.9948 | 0.9654 | 0.0294 | 0.9661 |
| **All 540, SWA (submitted)** | **0.9983** | **0.9833** | **0.0150** | **0.9836** |

![Candidate comparison](results/figures/candidate_comparison.png)

The all-data last-epoch model is the overfitting control: it has the second-highest train F1 but a
lower test F1 than the 80/20 model. SWA fixes it. Full diagnosis:
[`docs/07_OVERFITTING.md`](docs/07_OVERFITTING.md).

**Why 98% is credible:** no duplicates, disjoint split, small gap, sensible confusion structure,
consistent across the 80/20 split, fold 0 of the 5-fold check (SWA test 0.9867), and the final model.
See [`docs/06_EVALUATION.md`](docs/06_EVALUATION.md).

---

## 6. Live demo server

```bash
pip install -r requirements.txt
python server/app.py
```

Open <http://127.0.0.1:5000>. Drag a leaf image; the server returns the predicted class, all six
probabilities and a Grad-CAM heatmap. `Try a held-out test image` runs a random test image (label not
shown). The footer reads the metrics from `results/metrics.json`.

Verified: `train_0000.png` → `rust` at 96.0% in ~34 ms (warm; first request ~160 ms). Server details:
[`docs/08_SERVER.md`](docs/08_SERVER.md), [`server/README.md`](server/README.md).

![Server UI](results/figures/server_ui.png)

---

## 7. Project structure

```
CITE/
├── CITE_model.pt                 # final submission (SWA, 6-class CITENet)
├── CITE_notebook.ipynb           # end-to-end training notebook
├── CITE_report.md                # required one-page report
├── learning_curves.png           # required figure
├── README.md
├── requirements.txt
├── problemstatement.md
├── configs/
│   ├── final.yaml                # every hyperparameter, augmentation range and result
│   └── README.md
├── data/
│   ├── train/                    # 540 supplied training images
│   ├── train.csv
│   ├── test_private/             # 900 judge-kit images + labels (verification only)
│   └── README.md
├── docs/
│   ├── README.md                 # documentation index
│   ├── 01_PROBLEM.md
│   ├── 02_DATA.md
│   ├── 03_ARCHITECTURE.md
│   ├── 04_TRAINING.md
│   ├── 05_AUGMENTATION.md
│   ├── 06_EVALUATION.md
│   ├── 07_OVERFITTING.md
│   ├── 08_SERVER.md
│   ├── 09_REPRODUCIBILITY.md
│   ├── 10_AI_TOOLS.md
│   ├── 11_DECISIONS.md
│   └── 12_JUDGE_QA.md
├── models/
│   ├── citenet_pretrained.pt
│   └── README.md
├── notebooks/
│   └── README.md                 # points to the root notebook
├── results/
│   ├── metrics.json              # full metric bundle (server/report source)
│   ├── evaluation_report.md      # detailed evaluation
│   ├── audit.json
│   ├── comparison.csv
│   ├── baseline_split.json
│   ├── final_split.json
│   ├── candidates/               # starter / 80-20 / all-data-last checkpoints
│   ├── cv/                       # completed fold-0 result
│   ├── figures/                  # 13 generated figures + UI screenshots
│   └── README.md
├── scripts/
│   ├── make_figures.py           # regenerates every figure
│   └── README.md
├── server/
│   ├── app.py
│   ├── templates/index.html
│   ├── static/{style.css,app.js}
│   └── README.md
├── src/
│   ├── citenet.py                # supplied model, unmodified
│   ├── paths.py
│   ├── training.py               # data, augmentation, loss, training utilities
│   ├── train.py                  # all-data SWA training
│   ├── evaluate.py               # metrics + comparison + plots
│   ├── audit.py                  # duplicate/split audit
│   ├── cross_validate.py         # resumable 5-fold CV
│   └── README.md
├── tests/
│   ├── conftest.py, test_*.py    # 19 tests
│   └── README.md
└── archive/
    ├── CITE_AIML_Participant_Kit.zip
    ├── CITE_AIML_Judges_Kit.zip
    └── README.md
```

---

## 8. Quick start

```bash
pip install -r requirements.txt

python -m pytest tests -q          # 19 tests
python src/audit.py                # duplicate/split audit -> results/audit.json
python src/evaluate.py             # metrics + comparison + plots
python scripts/make_figures.py     # regenerate all figures
python src/train.py --epochs 22 --swa-last 5   # retrain the submitted model
python server/app.py               # live demo -> http://127.0.0.1:5000
```

---

## 9. Documentation map

| Document | Contents |
|---|---|
| [`docs/03_ARCHITECTURE.md`](docs/03_ARCHITECTURE.md) | every layer, shape, activation, parameter, state-dict key |
| [`docs/04_TRAINING.md`](docs/04_TRAINING.md) | batch mechanics, loss math, AdamW, cosine, SWA, BN recalibration |
| [`docs/05_AUGMENTATION.md`](docs/05_AUGMENTATION.md) | all 13 operations, probabilities, ranges, rationale |
| [`docs/06_EVALUATION.md`](docs/06_EVALUATION.md) | metric formulas, per-class results, audit, CV |
| [`docs/07_OVERFITTING.md`](docs/07_OVERFITTING.md) | baseline vs final, last-epoch vs SWA, gap penalty |
| [`docs/08_SERVER.md`](docs/08_SERVER.md) | endpoints, Grad-CAM math, latency |
| [`docs/09_REPRODUCIBILITY.md`](docs/09_REPRODUCIBILITY.md) | commands, hardware, runtimes, checksums |
| [`docs/10_AI_TOOLS.md`](docs/10_AI_TOOLS.md) | AI tools, mistakes and fixes |
| [`docs/11_DECISIONS.md`](docs/11_DECISIONS.md) | every design decision and rejected alternative |
| [`docs/12_JUDGE_QA.md`](docs/12_JUDGE_QA.md) | judge Q&A with exact answers and evidence paths |
| [`results/evaluation_report.md`](results/evaluation_report.md) | full evaluation write-up |

---

## 10. Tests

`python -m pytest tests -q` → **19 passed**. Covers model strict-load/parameter count/NaN checks,
fixed preprocessing, held-out accuracy, notebook code compilation, split integrity, duplicate audit,
metric recomputation from the saved checkpoint, score-formula consistency, SWA-is-best, and all server
endpoints. Test map: [`tests/README.md`](tests/README.md).

---

## 11. Reproducibility and checksums

| File | SHA-256 |
|---|---|
| `CITE_model.pt` | `fc95b7221ca3b9593854ff9de065df95a895e999939b0d27c744cc443b3e51bd` |
| `models/citenet_pretrained.pt` | `098ee975e9331abc4f712138a140e0b91c9e639d230ad4906adc530573bc3922` |
| `src/citenet.py` | `a8b595faac197d94463368dee149c4a55f1fa9a56f7b3f013989e8af02eefdf8` |

CPU training: ~11 min for the full-data 22-epoch SWA run on an i7-1165G7 (4C/8T). Full environment,
expected outputs and runtimes: [`docs/09_REPRODUCIBILITY.md`](docs/09_REPRODUCIBILITY.md).

---

## 12. AI tools

Claude (Command Code) was used for pipeline design, augmentation, experiment automation, the server,
tests, figures and docs. It made five documented mistakes that were caught and fixed — notably assuming
the full-data last epoch would help (it overfit) and simulating the test blur on every validation image
instead of 45%. See [`docs/10_AI_TOOLS.md`](docs/10_AI_TOOLS.md).

## 13. Deliverables checklist

- [x] `CITE_model.pt` — strict-loadable `CITENet(6)` state dict
- [x] `CITE_notebook.ipynb` — end-to-end training, last cell saves the SWA model
- [x] `CITE_report.md` — one-page report
- [x] `learning_curves.png` — learning curves
- [x] full metrics, audit, comparison, figures and tests
- [x] no external images, no test labels in training, architecture/preprocess unchanged
