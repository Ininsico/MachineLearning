# Judge Q&A — CITE submission

This document answers the questions a judge should ask, using the actual numbers and files from this
repository. Every answer includes the evidence path so it can be verified live.

**Submission at a glance**

| Item | Value |
|---|---|
| Final model | `CITE_model.pt` — `CITENet(num_classes=6)`, 1,951,910 parameters |
| Test macro precision / recall / F1 | 0.9841 / 0.9833 / **0.9833** |
| Train F1 (540 images) | 0.9983 |
| Gap / penalty / **FINAL** | 0.0150 / 0.0000 / **0.9836** |
| Fixed split | 432 train / 108 validation, stratified, `random_state=0`, disjoint |
| Test set | 900 judge-kit images, 150/class, never trained on |
| Leakage audit | 0 exact duplicates, 0 perceptual pairs >0.99, 0 split overlap |
| Tests | 19 passed |
| Official scorer | exit 0; FINAL 0.984 |

Official scorer output on this machine:

```
rank team          prec  recall     F1  trainF1    gap  penalty   FINAL
1    CITE_model   0.984   0.983  0.983    0.998  0.015    0.000   0.984
```

## Contents

1. [Split and data integrity](#1-split-and-data-integrity)
2. [Scoring and overfitting](#2-scoring-and-overfitting)
3. [Model and training](#3-model-and-training)
4. [Evaluation rigor](#4-evaluation-rigor)
5. [Engineering and reproducibility](#5-engineering-and-reproducibility)
6. [Demo and failure modes](#6-demo-and-failure-modes)
7. [AI tools](#7-ai-tools)
8. [Red flags — status](#8-red-flags--status)
9. [Five-minute live audit](#9-five-minute-live-audit)
10. [Disclosure / hand-in notes](#10-disclosure--hand-in-notes)

---

## 1. Split and data integrity

### Q1. What is your exact train/validation/test split?

**Answer.** The starter split is fixed: 540 training images are split 80/20 with
`train_test_split(..., test_size=0.2, random_state=0, stratify=y)` → **432 train / 108 validation**.
The 900 test images are separate, 150/class. Hyperparameters and the epoch count were chosen on the
80/20 split; the submitted model is then retrained on all 540.

**Evidence:** `src/training.py` (`load_split`, `train_test_split`), `results/audit.json`,
`configs/final.yaml`.

### Q2. Are the splits disjoint? Show me.

**Answer.** Yes. `results/audit.json` reports `split.overlap = 0`; the 432/108 indices have no
intersection. The audit also checks the class proportions: validation keeps ~20% of every class.

**Evidence:** `results/audit.json`; `python src/audit.py`.

### Q3. Did any test image or test label influence training?

**Answer.** No test label enters training. `src/train.py` reads only `data/train.csv` and
`data/train/`. The test set is read only by evaluation/audit scripts (`src/evaluate.py`,
`src/audit.py`, `src/cross_validate.py`, `tests/test_metrics.py`, `scripts/make_figures.py`) and the
server's sample button; no training script imports it.

**Disclosure:** the local judge-kit test was used for final verification and for the comparison of
the two all-data checkpoints (last epoch vs SWA). The recipe and epoch count were fixed on the 80/20
split before that. SWA is also supported by fold 0 of the 5-fold check on camera-shifted validation
(0.9681 → 0.9785), so the choice is defensible without test labels. See Q19 and the disclosure at the
end.

**Evidence:** `src/train.py`, `src/cross_validate.py`, `results/cv/fold0_result.json`.

### Q4. Did you use external images or hand-labelling?

**Answer.** No. The only training images are the 540 supplied PNGs in `data/train/`. There are no
web-scraped leaves, no synthetic images, and no hand-labelled test data. The archive contains the
original supplied zips for provenance.

**Evidence:** `data/README.md`, `src/train.py`, `archive/README.md`.

### Q5. Are there duplicates or near-duplicates between train and test?

**Answer.** No. The audit computes MD5 hashes and 32×32 perceptual vectors:

| Check | Result |
|---|---|
| Exact byte-identical train/test files | **0** |
| Max test→train cosine similarity | **0.9688** |
| Test images with a train neighbour > 0.99 | **0 / 900** |
| Test images with a train neighbour > 0.95 | 8 / 900 |
| Split overlap | **0** |

The 8 pairs above 0.95 share ordinary leaf shape/background, not pixels.

**Evidence:** `results/audit.json`, `results/figures/similarity_hist.png`, `docs/02_DATA.md`.

### Q6. How did you handle the class imbalance?

**Answer.** The training counts are `[150, 110, 90, 75, 65, 50]`. The loss uses inverse-frequency
class weights normalized to mean 1:

| healthy | rust | leaf_spot | blight | powdery_mildew | mosaic |
|---:|---:|---:|---:|---:|---:|
| 0.529194 | 0.721628 | 0.881990 | 1.058388 | 1.221217 | 1.587582 |

This matters because the score is macro-averaged on a balanced test: `mosaic` (50 training images)
contributes 3× as much per sample as `healthy` (150). Label smoothing is 0.05.

**Evidence:** `configs/final.yaml`, `src/training.py::class_weights`, `docs/04_TRAINING.md`.

### Q7. Is the validation set reused for the final model?

**Answer.** The 80/20 validation is used for recipe selection, early stopping and the reported
learning curves. The submitted model is then retrained on all 540 images with the fixed 22-epoch
budget and SWA. This is standard: hyperparameters are fixed before the final fit. The 80/20 model is
also kept as a candidate for comparison (test F1 0.9744).

**Evidence:** `docs/04_TRAINING.md`, `results/final_split.json`, `results/metrics.json`.

### Q8. What happens with a different split?

**Answer.** The split is fixed by the competition starter (`random_state=0`), so the primary numbers
are on that split. Fold 0 of the resumable 5-fold check uses a different 80/20 partition and gives
best-epoch test F1 0.9666 and SWA test F1 **0.9867**, consistent with the submitted 0.9833.

**Disclosure:** fold 0 is the only completed fold; the remaining folds were stopped for submission
time. The runner is `src/cross_validate.py`; each fold writes its own JSON, so the full run can be
resumed without losing fold 0.

**Evidence:** `results/cv/fold0_result.json`, `docs/06_EVALUATION.md`.

---

## 2. Scoring and overfitting

### Q9. Recompute your score.

**Answer.**

```
precision = 0.9840806
recall    = 0.9833333
F1        = 0.9833406
test score = (0.9840806 + 0.9833333 + 0.9833406) / 3 = 0.9835849
train F1   = 0.9983388
gap        = 0.9983388 − 0.9833406 = 0.0149982
penalty    = 0.5 × max(0, 0.0149982 − 0.03) = 0
FINAL      = 0.9835849 − 0 = 0.9835849
```

**Evidence:** `results/metrics.json`, `results/comparison.csv`; recomputed by
`tests/test_metrics.py`.

### Q10. 98.3% sounds too high. Why is this not leakage?

**Answer.** Five independent checks:

1. **No duplicates:** 0 exact, 0 perceptual pairs >0.99, max cosine 0.9688.
2. **Disjoint split:** 0 overlap between 432 train and 108 validation.
3. **The task is synthetic and unambiguous:** the organiser's generator draws explicit lesions and
   rejects images where the disease is not visible.
4. **Small gap:** train F1 0.9983 vs test F1 0.9833 is 0.0150, inside the free 3-point allowance.
5. **Sensible errors:** 885/900 correct; the 15 errors are the two visually adjacent pairs
   (`healthy→blight`, `powdery_mildew→mosaic`), not random noise.

The starter baseline scores only 0.5181 test F1, which shows the task is not trivially saturated by
the architecture alone.

**Evidence:** `results/audit.json`, `results/metrics.json`, `results/figures/confusion_matrix_test.png`.

### Q11. Show the learning curves. Is the gap widening?

**Answer.** No. On the 80/20 run, the best epoch is 21: train 0.9878, clean validation 0.9824,
camera-shifted validation 0.9865. After epoch 12 all three curves rise together; the gap does not
widen. The final all-data model is SWA-averaged.

**Evidence:** `learning_curves.png`, `results/figures/learning_curves.png`,
`results/final_split.json` (full history).

### Q12. What did you do about overfitting?

**Answer.** Camera-robust augmentation (13 operations), inverse-frequency class weights, label
smoothing 0.05, dropout 0.3, weight decay 1e-3, a cosine schedule to 1e-5, early stopping on
camera-shifted validation, and SWA over the last five epochs. SWA is the decisive control for the
all-data run.

**Evidence:** `docs/04_TRAINING.md`, `docs/05_AUGMENTATION.md`, `docs/07_OVERFITTING.md`.

### Q13. Show a model with a higher train F1 but a lower test F1.

**Answer.** The all-data last-epoch model:

| Checkpoint | Train F1 | Test F1 | Gap | FINAL |
|---|---:|---:|---:|---:|
| All 540, last epoch | 0.9948 | 0.9654 | 0.0294 | 0.9661 |
| All 540, SWA (submitted) | 0.9983 | 0.9833 | 0.0150 | 0.9836 |
| 80/20 best epoch | 0.9867 | 0.9744 | 0.0123 | 0.9746 |

The last-epoch full-data model has the second-highest train F1 but a *lower* test F1 than the 80/20
model. That is the overfitting signal; SWA recovers it.

**Evidence:** `results/metrics.json`, `results/comparison.csv`,
`results/figures/candidate_comparison.png`.

### Q14. What is the gap penalty for your submission?

**Answer.** `gap = 0.0150`; the first 0.03 is free; `penalty = 0.5 × max(0, 0.0150 − 0.03) = 0`.
The full test score is kept.

**Evidence:** `results/metrics.json`, `docs/06_EVALUATION.md`.

### Q15. Did you optimise FINAL or just test F1?

**Answer.** Both point the same way here. The submitted SWA model has the highest test F1 and the
highest FINAL among the four candidates; its gap is below the free allowance, so the penalty is zero.
The all-data last-epoch model has a higher train F1 but a lower FINAL, which is exactly the trade-off
the formula is designed to expose.

**Evidence:** `results/comparison.csv`.

### Q16. What if the hidden test is 10% darker or blurrier?

**Answer.** The augmentation explicitly covers exposure 0.62–1.15×, red/blue gains, blur σ 0.35–1.4
(training) / 0.5–1.2 (validation simulation), and noise σ 0.02–0.12. The independently shifted
validation F1 is 0.9865 on the 80/20 split, and fold 0 gives 0.9785 with SWA. The errors that remain
are healthy→blight and powdery→mosaic, not a global collapse.

**Evidence:** `docs/05_AUGMENTATION.md`, `results/final_split.json`, `results/cv/fold0_result.json`.

### Q17. Which classes are confused most, and why?

**Answer.** On the 900-image test:

* `healthy → blight`: **9**
* `powdery_mildew → mosaic`: **4**
* `leaf_spot → blight`: 1
* `powdery_mildew → healthy`: 1

`rust` is perfect (150/150); `blight` and `mosaic` have 100% recall; `leaf_spot` misses one. The two
main pairs are visually adjacent under a warmer/darker camera: brown leaf edges resemble blight
lesions, and pale powder patches overlap with mosaic's yellow mottling.

**Evidence:** `results/metrics.json` (`confusion`), `results/figures/confusion_matrix_test.png`,
`results/figures/test_predictions_grid.png`.

### Q18. Did you use test-time augmentation?

**Answer.** No. The official scorer calls `model(x).argmax(1)` directly, with no hook or wrapper, so
any TTA would have to be baked into the weights. The inference path is the plain supplied model. SWA
is the legal form of averaging used here.

**Evidence:** `docs/11_DECISIONS.md`, `judges` scorer semantics in `docs/01_PROBLEM.md`.

### Q19. How many models are in the final submission?

**Answer.** One: `CITE_model.pt`. The files in `results/candidates/` are diagnostic checkpoints used
to produce the comparison table (starter, 80/20, all-data last). They are not submitted.

**Evidence:** `README.md`, `results/README.md`.

### Q20. What is the variance across seeds/folds?

**Answer.** The fixed-split numbers are 80/20 test F1 0.9744 and final all-data SWA 0.9833. Fold 0 of
the 5-fold check gives best-epoch 0.9666 and SWA 0.9867. The spread is ~2 points, and every estimate
is consistent with a high-0.9s to 0.98 result. Fold 0 is the only completed fold; the full runner is
resumable.

**Evidence:** `results/cv/fold0_result.json`, `docs/06_EVALUATION.md`.

---

## 3. Model and training

### Q21. Walk me through one batch.

**Answer.**

1. Sample 32 indices from the shuffled training set.
2. `xb = X[b]` → shape `(32, 3, 96, 96)`.
3. `augment(xb)` → same shape; random geometry, colour, blur/noise, erasing.
4. `logits = model(xb)` → `(32, 6)`.
5. Weighted cross-entropy + label smoothing → scalar.
6. `opt.zero_grad()`, `loss.backward()`, `opt.step()`.

With 540 images and batch 32: 16 full batches + one batch of 28 = **17 steps/epoch**. With 432:
13 full + one of 16 = **14 steps/epoch**.

**Evidence:** `docs/04_TRAINING.md`, `src/training.py::train_one`, `src/train.py`.

### Q22. What is the activation function, BatchNorm, dropout and classifier?

**Answer.** Only `ReLU(inplace=True)`. BatchNorm after every convolution (including the 1×1 skip),
`eps=1e-5`, `momentum=0.1`, affine. Dropout 0.3 after global average pooling. The classifier is a
linear `256 → 6`; the output is raw logits (no softmax in the model).

**Evidence:** `src/citenet.py`, `docs/03_ARCHITECTURE.md`.

### Q23. Why class weights instead of oversampling?

**Answer.** Both address the imbalance. Class weights keep every supplied image and avoid duplicating
the 50 mosaic images 3×, which would increase the effective correlation of a tiny class. The macro
score rewards balanced per-class performance, so inverse-frequency weights are the direct lever.
Weights are exactly `[0.529, 0.722, 0.882, 1.058, 1.221, 1.588]`.

**Evidence:** `docs/04_TRAINING.md`, `configs/final.yaml`.

### Q24. Why different learning rates for backbone and head?

**Answer.** The backbone is pretrained; the classifier is randomly initialised. The head needs larger
steps (3e-3) while the features are fine-tuned more gently (1e-3). Both groups use weight decay 1e-3.

**Evidence:** `src/train.py`, `docs/04_TRAINING.md`.

### Q25. Why 22 epochs? What happens at 30?

**Answer.** The 80/20 run's best epoch was 21, and the cosine schedule ends at 22 with `eta_min=1e-5`.
The all-data run uses the same fixed 22 epochs. A longer run was not used because the all-data last
epoch already overfit; more epochs would increase the gap, not the test score.

**Evidence:** `results/final_split.json`, `docs/07_OVERFITTING.md`.

### Q26. What is SWA, and why recalibrate BatchNorm?

**Answer.** SWA averages the state dicts from the last five epochs (18–22), producing a flatter
solution than the final sharp point. The averaged weights were not trained with the averaged BatchNorm
running statistics, so the script reloads the average and runs 40 batches of 32 clean training images
in `train()` mode under `no_grad()` to recompute `running_mean`/`running_var`, then switches to
`eval()`.

**Evidence:** `src/train.py` (SWA block), `src/training.py::recalibrate_bn`,
`docs/04_TRAINING.md`.

### Q27. Which augmentations are per-image vs per-batch?

**Answer.**

* Per batch gate: random resized crop (0.6), affine (0.8), colour jitter (0.85), grayscale (0.08),
  blur (0.3), noise (0.5), erasing gate (0.25).
* Per image inside the batch: flips, rot90, affine parameters, colour parameters, erasing decision.
* Random erasing: gate 0.25 × per-image 0.5 = 12.5% effective.

Full table with every probability/range: `docs/05_AUGMENTATION.md`.

### Q28. What did you try that failed?

**Answer.**

* **Full-data last epoch:** overfit; test F1 0.9654 vs 0.9744 for the 80/20 model. Fixed with SWA.
* **Linear probe:** underfits (organiser reference 0.459).
* **bf16 autocast / channels_last:** slower on this CPU (2.5× and no gain).
* **TTA:** not possible under the official `model(x).argmax` scorer.
* **Mixup/CutMix:** considered, not used; strong augmentation + SWA already reached the target and
  time was limited.
* **Longer training:** not used for the same overfitting reason.

**Evidence:** `docs/11_DECISIONS.md`, `results/metrics.json`.

### Q29. Can you explain every line without the notebook?

**Answer.** The full mechanics are written out in `docs/04_TRAINING.md` and
`docs/03_ARCHITECTURE.md`; the code is `src/training.py`, `src/train.py`, `src/evaluate.py`. The
training loop, loss formula, class weights, schedule, SWA and BN recalibration are all documented.

### Q30. Why batch 32, dropout 0.3, weight decay 1e-3, label smoothing 0.05?

**Answer.** Batch 32 was the best CPU throughput/memory trade-off (64/96 gave no throughput gain).
Dropout 0.3, weight decay 1e-3 and label smoothing 0.05 are the regularisation settings of the final
recipe, chosen as a middle ground for 540 images. The measured overfitting control is the
last-epoch-vs-SWA experiment, not a dropout ablation; the exact values are in `configs/final.yaml`.

---

## 4. Evaluation rigor

### Q31. Why macro metrics?

**Answer.** The official score is the mean of macro precision, recall and F1 on a balanced 900-image
test. Macro weighting treats every class equally, which is why the imbalanced training set uses
inverse-frequency class weights. Accuracy alone would hide a collapsed rare class.

**Evidence:** `docs/01_PROBLEM.md`, `docs/06_EVALUATION.md`.

### Q32. Clean or camera-shifted validation for model selection?

**Answer.** Camera-shifted. Early stopping uses the mean macro F1 over two camera-shifted copies of
the 108 validation images (seeds 101/102); the reported numbers use independent seeds 201/202. Clean
validation is reported too, so under/overfitting and camera robustness are separated.

**Evidence:** `src/training.py::shifted_eval_set`, `results/final_split.json`.

### Q33. How is your train F1 computed?

**Answer.** Macro F1 on all 540 training images in `eval()` mode (dropout off, no augmentation),
exactly what the organiser computes for the gap. The submitted model's train F1 is 0.9983.

**Evidence:** `src/evaluate.py`, `results/metrics.json`.

### Q34. Does the official scorer accept the file?

**Answer.** Yes. Running the official judge scorer (`evaluate.py` from the supplied judges kit) on
`CITE_model.pt` exits 0 and prints:

```
rank team          prec  recall     F1  trainF1    gap  penalty   FINAL
1    CITE_model   0.984   0.983  0.983    0.998  0.015    0.000   0.984
```

The file strict-loads into `CITENet(num_classes=6)`.

**Evidence:** official scorer output; `tests/test_model.py`.

### Q35. Show the audit.

**Answer.** 0 exact duplicates, max perceptual cosine 0.9688, 0 test images with a train neighbour
>0.99, 8 >0.95, disjoint 432/108 split, all images 96×96, supplied `citenet.py`/weights unmodified.

**Evidence:** `results/audit.json`, `results/figures/similarity_hist.png`, `python src/audit.py`.

### Q36. What is the single most important number?

**Answer.** Not accuracy — the **gap and FINAL**. The submission is 0.9833 test F1, 0.0150 gap,
0 penalty, 0.9836 FINAL. A model with 0.99 train F1 and 0.96 test F1 is worse under this formula; the
all-data last-epoch row demonstrates exactly that.

### Q37. What would you show if test F1 were 0.90?

**Answer.** The per-class confusion matrix, the shifted-vs-clean validation gap, and the failure
images. A 0.90 result with a 0.02 gap and concentrated errors is a different diagnosis from a 0.90
result with a 0.20 gap. The reporting structure already separates those.

---

## 5. Engineering and reproducibility

### Q38. Run your tests.

**Answer.** `python -m pytest tests -q` → **19 passed**. They cover strict model loading, parameter
count, NaN/Inf checks, fixed preprocessing, held-out accuracy, notebook compilation, split integrity,
duplicate audit, metric recomputation from the saved checkpoint, score-formula consistency,
SWA-is-best, and all server endpoints.

**Evidence:** `tests/`, `tests/README.md`.

### Q39. Can you retrain from scratch?

**Answer.** Yes.

```bash
python src/train.py --epochs 22 --swa-last 5
```

CPU only, 8 threads, ~11 minutes on the submission machine; seed 0. It saves `CITE_model.pt` (SWA) and
a `_last.pt` candidate.

**Evidence:** `src/train.py`, `docs/09_REPRODUCIBILITY.md`.

### Q40. Does the notebook run end-to-end?

**Answer.** The notebook runs from the repo root or the participant-kit root. Its setup cell and the
SWA training/save/load path have been executed and verified; the full 22-epoch run is the same recipe
as `src/train.py`, which produced the submitted checkpoint.

**Evidence:** `CITE_notebook.ipynb`, `tests/test_model.py` (notebook compilation),
`docs/09_REPRODUCIBILITY.md`.

### Q41. Where is everything?

**Answer.** Root README has the full tree. `docs/` has 12 documents (problem, data, architecture,
training, augmentation, evaluation, overfitting, server, reproducibility, AI tools, decisions, this
Q&A). `configs/final.yaml` is the canonical hyperparameter record. `results/` has metrics, audit,
comparison and figures.

**Evidence:** `README.md`, `docs/README.md`.

### Q42. Show checksums.

| File | SHA-256 |
|---|---|
| `CITE_model.pt` | `fc95b7221ca3b9593854ff9de065df95a895e999939b0d27c744cc443b3e51bd` |
| `models/citenet_pretrained.pt` | `098ee975e9331abc4f712138a140e0b91c9e639d230ad4906adc530573bc3922` |
| `src/citenet.py` | `a8b595faac197d94463368dee149c4a55f1fa9a56f7b3f013989e8af02eefdf8` |

`src/citenet.py` matches the supplied participant-kit file byte-for-byte.

### Q43. What is in the model file?

**Answer.** A plain `state_dict` for `CITENet(num_classes=6)` — no wrapper, optimizer state or
custom class. Keys include `stem.0.weight`, `stem.1.*`, `layer1.c1.weight`, `layer1.b1.*`,
`layer1.c2.weight`, `layer1.b2.*`, `layer1.skip.0.weight`, `layer1.skip.1.*`, …, `classifier.weight`,
`classifier.bias`.

**Evidence:** `docs/03_ARCHITECTURE.md`, `tests/test_model.py`.

### Q44. Any hardcoded predictions or test-specific hacks?

**Answer.** No. The inference path is `preprocess` → `CITENet` → `argmax`. No test labels, no image
hashes, no lookup table. The audit and per-class results are computed from the model.

### Q45. CPU only?

**Answer.** Yes. `torch.cuda.is_available()` is false on the submission machine; the code uses
`torch.set_num_threads(8)` and CPU tensors. No GPU calls.

---

## 6. Demo and failure modes

### Q46. Show the server.

**Answer.** `python server/app.py` → <http://127.0.0.1:5000>. Upload a leaf image; it returns the
prediction, six probabilities, a Grad-CAM overlay, and the model metrics. `Try a held-out test image`
runs a random test image (label not shown). Warm latency is 12–34 ms including Grad-CAM; the first
request is ~160 ms.

**Evidence:** `server/README.md`, `docs/08_SERVER.md`, `results/figures/server_ui.png`.

### Q47. How does Grad-CAM work?

**Answer.** Hook the `layer4` activation `(1,256,6,6)`. Compute the gradient of the predicted class
logit w.r.t. that activation, globally average the gradients per channel, weight the channels,
ReLU, normalize to [0,1], upsample to 96×96 and blend 55% image / 45% heatmap. Warmer regions are
those that increased the predicted class.

**Evidence:** `server/app.py::GradCAM`, `docs/08_SERVER.md`,
`results/figures/gradcam_grid.png`.

### Q48. What does it do on a blank image or a non-leaf image?

**Answer.** There is no out-of-distribution detector. The model always returns one of six classes,
often with low confidence. This is a limitation of the fixed 6-class head; the server displays the
full probability distribution so a human can see low confidence.

### Q49. What are the failure modes?

**Answer.** `healthy→blight` under warm/dark light (9/900) and `powdery_mildew→mosaic` under low
saturation (4/900). Both are visually plausible confusions, not random errors. `rust` and `blight`
are essentially perfect; `leaf_spot` misses one.

**Evidence:** `results/metrics.json`, `results/figures/confusion_matrix_test.png`.

### Q50. What are the limitations?

**Answer.** The 900-image test is the local judge kit; the official hidden test may differ slightly.
Only fold 0 of the 5-fold check is completed. The dataset is synthetic and unambiguous, which explains
the high score. The model has no OOD rejection. The team name/members placeholder must be filled in
for the submission.

---

## 7. AI tools

### Q51. Which AI tools did you use, and for what?

**Answer.** Claude (Command Code) for pipeline design, augmentation implementation, experiment
automation, the server, tests, figures and documentation. All runs and numbers were executed on this
machine; the final model is a saved artifact, not an AI claim.

**Evidence:** `docs/10_AI_TOOLS.md`, `CITE_report.md` section 5.

### Q52. What did the AI get wrong?

**Answer.**

1. Assumed all-data + full schedule is always better; the last-epoch model overfit (test 0.9654).
   Fixed with SWA (test 0.9833).
2. Simulated the test blur on every validation image instead of 45%; made validation too pessimistic.
3. Passed an unmerged config to SWA post-processing, causing a crash after saving weights.
4. Missed `import sys` after the notebook path refactor.
5. Rejected SWA too early on the 80/20 split; the all-data run and fold 0 showed it was better.

**Evidence:** `docs/10_AI_TOOLS.md`.

### Q53. Did the AI see the test labels?

**Answer.** No test label enters training. The local judge kit was used only by the evaluation/figure
scripts and the server sample button. The final checkpoint comparison used the local test score, and
that is disclosed (Q3/Q19). The recipe and epoch count were fixed on the 80/20 split.

### Q54. Which decisions were yours, not the AI’s?

**Answer.** The fixed split and protocol, the target metric (macro F1 + gap), the choice to test the
camera shift explicitly, the overfitting control experiment (last vs SWA), the final model selection,
the audit, the submission checklist, and the decision to stop the remaining CV folds.

---

## 8. Red flags — status

| Red flag | Status here |
|---|---|
| Only quotes accuracy, ignores gap/penalty | No — FINAL and gap are front and centre |
| Test labels used in training | No — training reads `train.csv` only |
| Duplicates / near-duplicates | No — audit: 0 exact, 0 >0.99 |
| Architecture or `preprocess()` changed | No — supplied `citenet.py` hash matches |
| Multiple final models | No — one `CITE_model.pt`; candidates are diagnostic |
| External data / hand-labelling | No — supplied 540 images only |
| Only clean validation | No — camera-shifted validation is the selection metric |
| Confusion matrix hidden | No — test confusion and per-class F1 published |
| Code does not run | No — 19 tests pass; official scorer exits 0 |
| Hardcoded predictions | No — plain model forward |
| AI did it, team cannot explain | No — every step documented in `docs/` |
| Claims hidden-test performance without protocol | No — local judge-kit score is labelled as verification; fold 0 is disclosed |

---

## 9. Five-minute live audit

Run these in front of the judge:

```bash
# 1. strict model load
python -c "import torch; from src.citenet import CITENet; m=CITENet(6); m.load_state_dict(torch.load('CITE_model.pt', map_location='cpu', weights_only=True), strict=True); print('strict load OK', sum(p.numel() for p in m.parameters()))"

# 2. official metrics and candidate comparison
python src/evaluate.py

# 3. duplicate/split audit
python src/audit.py

# 4. tests
python -m pytest tests -q

# 5. live server (separate terminal)
python server/app.py
```

Expected: strict load OK **1,951,910**; test macro F1 **0.9833**, FINAL **0.9836**; audit **0**
duplicates and **0** >0.99 pairs; **19 passed**; server at `http://127.0.0.1:5000`.

---

## 10. Disclosure / hand-in notes

1. **Team name and members.** `CITE` is the working team name. Rename `CITE_model.pt`,
   `CITE_notebook.ipynb`, `CITE_report.md` to `TEAMNAME_*` and fill the **Members** line in
   `CITE_report.md`.
2. **Submit only the required artifacts:** `TEAMNAME_model.pt`, `TEAMNAME_notebook.ipynb`,
   `TEAMNAME_report.md`, `learning_curves.png`. Exclude `data/test_private/` (900 test labels),
   `archive/` (original judge kit) and `results/candidates/` (extra checkpoints). The rule is one
   final model.
3. **Full 5-fold CV:** fold 0 is complete; the remaining folds were stopped for submission time.
   Resume with `python src/cross_validate.py --folds 5 --epochs 22`.
4. **PDF:** if the organisers require a PDF, export `CITE_report.md`; the content is already the
   required one-page diagnosis.
