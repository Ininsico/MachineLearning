# 03 — Architecture

`src/citenet.py` is the supplied architecture, unchanged. It is a small residual CNN with four
stride-2 residual blocks, global average pooling and a linear 6-class head.

![Architecture](../results/figures/architecture.png)

## Layer-by-layer

Input: `(N, 3, 96, 96)`, float32, normalised.

| Stage | Operation | Output shape | Parameters |
|---|---|---:|---:|
| `stem` | `Conv2d(3, 32, 3×3, stride 1, pad 1, bias=False)` → `BatchNorm2d(32)` → `ReLU(inplace)` | `(N, 32, 96, 96)` | 928 |
| `layer1` | `Block(32 → 64)` | `(N, 64, 48, 48)` | 57,728 |
| `layer2` | `Block(64 → 128)` | `(N, 128, 24, 24)` | 230,144 |
| `layer3` | `Block(128 → 192)` | `(N, 192, 12, 12)` | 578,688 |
| `layer4` | `Block(192 → 256)` | `(N, 256, 6, 6)` | 1,082,880 |
| `pool` | `AdaptiveAvgPool2d(1)` → flatten | `(N, 256)` | 0 |
| `dropout` | `Dropout(p=0.3)` (training only) | `(N, 256)` | 0 |
| `classifier` | `Linear(256, 6)` | `(N, 6)` logits | 1,542 |
| **Total** | | | **1,951,910** |

## Residual block

Each `Block(cin, cout)` is:

```
x ──► Conv3×3 stride 2, bias=False ──► BN ──► ReLU ──┐
 │                                                   │
 │                                                   ▼
 │                                          Conv3×3 stride 1 ──► BN
 │                                                   │
 └──► Conv1×1 stride 2, bias=False ──► BN ────────────┘
                                                     │
                                                     ▼
                                              add skip ──► ReLU
```

Important details:

* **Activation:** only `ReLU(inplace=True)`. There is no GELU/SiLU, no activation on the skip branch,
  and no activation after the final linear layer. The output is raw logits.
* **BatchNorm:** `eps=1e-5`, `momentum=0.1`, `affine=True`, running statistics are tracked. BN is
  applied after every convolution, including the 1×1 skip convolution.
* **Skip connection:** a 1×1 stride-2 convolution (plus BN) projects `cin` to `cout`, so the addition
  has matching shapes. The addition is followed by ReLU.
* **Bias:** every convolution has `bias=False`; BN's affine `β` supplies the bias.
* **Downsampling:** the first 3×3 convolution in each block has stride 2; the second has stride 1. The
  skip path also has stride 2.
* **Dropout:** p=0.3, only after global pooling. Dropout has no parameters and is not in the state dict.
* **Classifier:** linear, no softmax. The official evaluator does `argmax` on logits; the server applies
  softmax for display.

## Parameter count

```
stem          928
layer1     57,728
layer2    230,144
layer3    578,688
layer4  1,082,880
classifier  1,542
-----------------
total   1,951,910   (~2M)
```

## Loading and saving

The organiser loads the file exactly like this:

```python
from citenet import CITENet
model = CITENet(num_classes=6)
model.load_state_dict(torch.load("CITE_model.pt", map_location="cpu", weights_only=True), strict=True)
```

`CITE_model.pt` contains the standard `state_dict` keys, for example:

```
stem.0.weight
stem.1.weight, stem.1.bias, stem.1.running_mean, stem.1.running_var, stem.1.num_batches_tracked
layer1.c1.weight, layer1.b1.*, layer1.c2.weight, layer1.b2.*,
layer1.skip.0.weight, layer1.skip.1.*
...
classifier.weight, classifier.bias
```

No custom classes, no wrapped dict, no optimizer state. The model is in `eval()` mode for inference;
dropout is disabled and BN uses its running statistics.
