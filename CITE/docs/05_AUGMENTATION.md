# 05 — Augmentation

All augmentation happens **only during training**, on the normalised tensor, after the batch is
indexed. Validation and test images are never augmented; the reported camera-shifted validation applies
the separate `camera_shift()` transform.

![Augmentation samples](../results/figures/augmentation_grid.png)

## Operations

The function is `src/training.py::augment`. Some operations have a per-batch gate (`p`) and then a
per-image decision inside the batch.

| # | Operation | Probability | Range / details | Applied to |
|---:|---|---:|---|---|
| 1 | Random resized crop | 0.6 | area 72–100%, aspect 0.8–1.25, bilinear | per image |
| 2 | Horizontal flip | 1.0 gate, 0.5 per image | `torch.flip(dim=3)` | per image |
| 3 | Vertical flip | 1.0 gate, 0.5 per image | `torch.flip(dim=2)` | per image |
| 4 | 90° rotation | 1.0 gate | `k ∈ {0,1,2,3}` uniform | per image |
| 5 | Affine | 0.8 | rotation ±18°, zoom 0.88–1.12, translation ±0.08, bilinear, reflection padding | per image |
| 6 | Contrast | inside colour gate 0.85 | factor 0.75–1.3 around the image mean | per image |
| 7 | Saturation | inside colour gate 0.85 | factor 0.55–1.45 toward grayscale | per image |
| 8 | Brightness | inside colour gate 0.85 | additive −0.8 … +0.35 in normalised units | per image |
| 9 | Per-channel gain | inside colour gate 0.85 | uniform ±0.18 per channel | per image |
| 10 | Warm camera shift | 0.5 within colour gate | red +0…+0.3, blue −0.3…0 | per image |
| 11 | Grayscale | 0.08 | weights 0.299/0.587/0.114 | per batch |
| 12 | Gaussian blur | 0.3 | σ 0.35–1.4, 3×3 kernel, groups=3 | per batch |
| 13 | Gaussian noise | 0.5 | σ 0.02–0.12 in normalised units | per batch |
| 14 | Random erasing | 0.25 gate, 0.5 per image | rectangle 6–20% of each side, fill 0 | per image |

### Order in `augment`

```
random resized crop
→ horizontal flip → vertical flip → rot90
→ affine (rotation + zoom + translation)
→ contrast → saturation → brightness → channel gain → warm shift
→ grayscale
→ Gaussian blur
→ Gaussian noise
→ random erasing
```

Order matters: geometry first, photometry second, sensor effects third, occlusion last.

## Normalised-space units

The model input is `(pixel/255 − 0.5) / 0.25`. Therefore:

* a brightness delta of `+0.25` equals `+0.0625` in raw `[0,1]` pixels, or ~16/255;
* a per-channel delta of `0.18` is ~46/255;
* a Gaussian noise σ of `0.12` is ~0.03 in raw pixels, or ~7.7/255.

These are the numbers used in `DEFAULT_CFG` and `configs/final.yaml`.

## Why each operation

| Operation | Why it helps on this test |
|---|---|
| Flips / rot90 / affine | The generator rotates leaves freely; the test has arbitrary orientation |
| Random resized crop | Leaf scale and background fraction vary; prevents position/scale shortcuts |
| Brightness / contrast | Test exposure range is 0.62–1.15× |
| Saturation / grayscale | Test white balance can wash out colour; forces shape/texture use |
| Per-channel + warm shift | Test red is boosted and blue reduced; the model must not key on a fixed colour cast |
| Blur | 45% of test images are blurred (radius 0.5–1.2) |
| Noise | Test sensor noise σ 2–8 raw counts |
| Random erasing | Prevents relying on one lesion or one background patch |

## Validation camera shift

`src/training.py::camera_shift` is the evaluation-only transform used for early stopping and the
shifted-validation metric:

| Effect | Range |
|---|---|
| Exposure scale | 0.62–1.15 |
| Red gain | 1.00–1.15 |
| Blue gain | 0.82–0.97 |
| Gaussian blur | applied every time, σ 0.5–1.2 |
| Gaussian noise | σ 0.03–0.12 normalised |

In raw-pixel terms: `x' = s·x + 2(s−1)` for exposure, `x' = g·x + 2(g−1)` for channel gain. The transform
is applied to the already-normalised validation tensor, so it can be used without touching
`preprocess()`.

## Risks and controls

* **Erasing can remove a lesion.** The rectangle is limited to 6–20% of each side and is applied to
  half the images in a gated batch, so a whole lesion is rarely removed.
* **Colour jitter can destroy class cues.** `rust` is orange, `mosaic` is yellow-green, `powdery_mildew`
  is white; saturation is kept in 0.55–1.45 and the per-channel gain is bounded, so the cues survive.
* **Blur/noise too strong.** σ ranges are matched to the observed test camera, not arbitrary.
* **Augmenting validation.** Not done. Clean validation is reported alongside shifted validation so
  over/underfitting can be diagnosed separately from camera robustness.
