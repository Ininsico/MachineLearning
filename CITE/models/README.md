# Models

## Files

| File | Description |
|---|---|
| `citenet_pretrained.pt` | organiser-provided pretrained CITE-Net state dict (~7.8 MB) |

The final model is at the repository root: [`../CITE_model.pt`](../CITE_model.pt).

## Final model

* `CITENet(num_classes=6)`, 1,951,910 parameters.
* Trained on all 540 supplied images, 22 epochs, camera-robust augmentation, class-weighted loss,
  cosine schedule, SWA over the last 5 epochs, BN recalibration.
* Held-out test: macro F1 **0.9833**, train F1 0.9983, gap 0.0150, FINAL **0.9836**.

Load exactly as the organiser does:

```python
import torch
from citenet import CITENet

model = CITENet(num_classes=6)
model.load_state_dict(torch.load("../CITE_model.pt", map_location="cpu", weights_only=True), strict=True)
model.eval()
```

## Pretrained backbone

`load_pretrained(path, num_classes=6, dropout=0.3)` loads the backbone, drops the 12-class classifier,
and attaches a new 6-class head. The assertion in the supplied function verifies that only the
classifier keys are missing.

## Checksums

| File | SHA-256 |
|---|---|
| `CITE_model.pt` | `fc95b7221ca3b9593854ff9de065df95a895e999939b0d27c744cc443b3e51bd` |
| `citenet_pretrained.pt` | `098ee975e9331abc4f712138a140e0b91c9e639d230ad4906adc530573bc3922` |

See [`../docs/03_ARCHITECTURE.md`](../docs/03_ARCHITECTURE.md) for the layer table and state-dict keys.
