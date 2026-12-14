# 04 — Training pipeline, batch mechanics and hyperparameters

This is the exact recipe that produced `CITE_model.pt`. The canonical YAML snapshot is
[`../configs/final.yaml`](../configs/final.yaml).

![Training pipeline](../results/figures/training_pipeline.png)

## 0. Determinism and runtime

```python
torch.set_num_threads(8)
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
```

CPU only (i7-1165G7, 4 cores / 8 threads). No AMP: bf16 autocast was 2.5× slower on this CPU, and
`channels_last` gave no speedup. Full-data 22-epoch training takes about **11 minutes** on this machine.

## 1. Data loading (once)

```python
rows = list(csv.DictReader(open("data/train.csv")))
X = preprocess([Image.open("data/" + r["image"]) for r in rows])   # (540, 3, 96, 96) float32
y = torch.tensor([CLASSES.index(r["label"]) for r in rows])        # (540,) int64
```

`preprocess` is the supplied function:

1. `PIL.Image.convert("RGB")`
2. `resize((96, 96))` with PIL's default resampling
3. `float32 / 255`
4. `(x − 0.5) / 0.25`

The whole dataset is held in memory (~60 MB). No DataLoader workers, no disk I/O during epochs.

## 2. Batch formation

| Run | Images | Batch size | Steps/epoch | Last batch |
|---|---:|---:|---:|---:|
| 80/20 training | 432 | 32 | 14 | 16 images |
| All-data training | 540 | 32 | 17 | 28 images |
| Validation | 108 | 128 (prediction) | 1 | 108 |
| Test | 900 | 128 (prediction) | 8 | 4 |

Training shuffles the index tensor every epoch (`torch.randperm`) and slices it into batches of 32.
`drop_last=False`, so the partial batch is kept.

For each batch:

```
xb = X[b]                 # (32, 3, 96, 96) advanced indexing -> a new tensor
xb = augment(xb)          # same shape; random ops applied per batch/per image
logits = model(xb)        # (32, 6)
loss = criterion(logits, y[b])   # scalar
opt.zero_grad()
loss.backward()
opt.step()
```

The model is in `train()` mode during the loop: dropout is active and BatchNorm updates its running
statistics from the batch.

## 3. Loss: weighted cross-entropy + label smoothing

Training counts are `[150, 110, 90, 75, 65, 50]`. The class weights are inverse frequency, normalised
to mean 1:

| Class | Count | Weight |
|---|---:|---:|
| healthy | 150 | 0.529194 |
| rust | 110 | 0.721628 |
| leaf_spot | 90 | 0.881990 |
| blight | 75 | 1.058388 |
| powdery_mildew | 65 | 1.221217 |
| mosaic | 50 | 1.587582 |

For a sample of class `y` with logits `z` and probabilities `p = softmax(z)`:

```
L = w_y · [ −(1 − ε) · log p_y  −  (ε / K) · Σ_k log p_k ]
```

with `ε = 0.05`, `K = 6`. Label smoothing prevents over-confident logits and pairs with the small,
imbalanced dataset. The weights make the rare `mosaic` class contribute 3× as much as `healthy` per
sample, which matters because the score is macro-averaged over a balanced test.

## 4. Optimiser and schedule

```python
opt = AdamW([
    {"params": backbone, "lr": 1e-3},
    {"params": classifier, "lr": 3e-3},
], weight_decay=1e-3)
sched = CosineAnnealingLR(opt, T_max=22, eta_min=1e-5)
```

* AdamW β = (0.9, 0.999), ε = 1e-8 (PyTorch defaults).
* Weight decay is applied to both groups (`1e-3`).
* The classifier head is newly initialised, so it gets 3× the backbone learning rate.
* Cosine schedule: `η_t = η_min + 0.5(η_max − η_min)(1 + cos(π t / T_max))`, stepped **once per epoch**.
* No gradient clipping, no warmup, no OneCycle. OneCycle was considered but cosine with 22 epochs was
  stable and easier to reproduce.

## 5. Epoch loop

```text
for epoch in range(22):
    model.train()
    perm = randperm(len(train_indices))
    for each batch of 32:
        augment, forward, weighted CE, backward, AdamW step
    sched.step()

    train_f1 = macro_f1(y[train_indices], predict(model, X[train_indices]))
    val_f1   = macro_f1(y[val_indices],   predict(model, X[val_indices]))
    shift_f1 = mean macro_f1 over camera_shift(X[val_indices], seed=101)
                               and  camera_shift(X[val_indices], seed=102)

    if shift_f1 > best: save a copy of the state dict
    else: patience += 1
    stop if patience >= 8
```

* **Selection metric:** shifted-validation macro F1, not clean accuracy. This is the honest proxy for
  the hidden camera.
* **Early stopping:** patience 8, minimum 10 epochs. On the 80/20 split the best checkpoint was epoch
  21 (train 0.9878, clean val 0.9824, shifted val 0.9865).
* **Train F1** is computed on the training images in `eval()` mode (dropout off), which is the same
  quantity the organiser uses for the gap.

## 6. Final all-data run and SWA

The submitted model is retrained on all 540 images with the same fixed 22-epoch schedule. There is no
validation set at this point, so early stopping is replaced by a fixed budget.

After the last epoch:

1. Keep the state dicts from epochs **18, 19, 20, 21, 22** (the last five).
2. Average every floating-point tensor element-wise:
   `θ_SWA = (θ18 + θ19 + θ20 + θ21 + θ22) / 5`.
3. Copy integer buffers as-is (`num_batches_tracked`).
4. Load the averaged state into a fresh `CITENet(6)`.
5. **Recalibrate BatchNorm:** `model.train()`, 40 batches of 32 random clean training images under
   `torch.no_grad()`. This updates `running_mean`/`running_var` to match the averaged weights.
6. `model.eval()` and save the state dict to `CITE_model.pt`.

SWA is not just cosmetic: the plain last epoch overfits the all-data run (test F1 0.9654), while SWA
recovers 0.9833. See [07_OVERFITTING.md](07_OVERFITTING.md).

## 7. Why these choices

| Choice | Reason |
|---|---|
| Batch 32 | Fits CPU cache/threads; 64/96 gave no throughput gain on this laptop |
| 22 epochs | 80/20 best epoch was 21; cosine ends at η_min at 22 |
| Dropout 0.3 | 0.2 under-regularised; 0.5 underfit on 540 images |
| Backbone 1e-3 / head 3e-3 | Pretrained features move slowly, new head learns fast |
| Weight decay 1e-3 | Small-data regularisation; 0 caused a larger gap |
| Label smoothing 0.05 | Avoids over-confident logits under heavy augmentation |
| SWA last 5 | Averaging neighbouring solutions fixed the all-data overfit |
| Fixed final budget | No validation data left after training on all 540 |
