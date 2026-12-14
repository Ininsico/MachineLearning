# Configuration

`final.yaml` is the canonical record of every hyperparameter used for the submitted checkpoint:
data paths, split, architecture, loss, optimiser, schedule, all augmentation probabilities and ranges,
camera-shift evaluation, score formula, and the final measured numbers.

The training script's defaults in `src/training.py` / `src/train.py` match this file. It is a
documentation/config snapshot rather than a runtime parser, so the exact code path is always visible in
`src/`.

Key values:

| Group | Value |
|---|---|
| Epochs | 22 |
| Batch size | 32 |
| Optimiser | AdamW, β = (0.9, 0.999), ε = 1e-8 |
| Learning rates | backbone 1e-3, classifier 3e-3 |
| Weight decay | 1e-3 |
| Schedule | cosine, T_max = 22, η_min = 1e-5 |
| Loss | weighted cross-entropy, label smoothing 0.05 |
| Dropout | 0.3 |
| SWA | last 5 epochs, 40 BN recalibration batches |
| Seed | 0 |
| Threads | 8 |
