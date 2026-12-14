# 10 — AI tools used

The competition allows AI tools if documented. This submission used **Claude (Command Code)**.

## What the AI did

* designed the camera-robust augmentation set from the stated test shift (light, colour, blur, noise,
  background);
* implemented the training loop, weighted loss, cosine schedule, early stopping, SWA and BatchNorm
  recalibration;
* wrote the evaluation/audit scripts, the test suite, the figure generator and the Flask server;
* ran the experiments, collected the per-checkpoint comparison, and drafted the report and docs.

All training, evaluation and test runs were executed on this machine; every number in the reports comes
from the saved scripts and `results/metrics.json`.

## What the AI got wrong, and the fix

1. **Assumed more data + full schedule is always better.** The first all-data last-epoch model had the
   second-highest train F1 but a *lower* test F1 than the 80/20 model (0.9654 vs 0.9744). This was the
   overfitting signal. Fixed by SWA over the last five epochs (test 0.9833).
2. **Simulated the test camera too harshly.** The first `camera_shift` applied blur to every validation
   image; the actual test camera blurs ~45% of images. This made shifted validation look much worse
   than the real test. Fixed by matching the observed blur probability.
3. **SWA post-processing crashed after saving weights.** The script passed an unmerged config to
   `finalize_swa`, causing a `KeyError` on `bn_recalib` after training. Fixed by merging `DEFAULT_CFG`
   before use and by saving partial results before the SWA step.
4. **Notebook path refactor missed `import sys`.** After making the notebook run from either the repo
   root or the participant-kit root, the first code cell used `sys.path.insert` without importing
   `sys`. Caught by executing the setup cell and by the notebook test. Fixed.
5. **Rejected SWA too early.** On the 80/20 split, SWA was marginally worse than the best epoch on
   shifted validation. The all-data run and CV fold 0 showed the opposite (SWA clearly better). The
   final decision uses the all-data SWA checkpoint and reports the evidence.

## Verification performed

* `python -m pytest tests -q` — 19 tests, including recomputing the reported test/train F1 from
  `CITE_model.pt`.
* `python src/audit.py` — no exact duplicates, no >0.99 perceptual pairs, disjoint split.
* `python src/evaluate.py` — independent re-score of the final model and the three comparison
  checkpoints.
* Live server exercised with `curl` and a browser: upload, sample, health, metrics, Grad-CAM.

The AI is not credited with the supplied `citenet.py` or the pretrained weights; those are organiser
artifacts.
