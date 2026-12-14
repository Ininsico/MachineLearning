"""citenet.py - the provided pre-trained model (CITE-Net) and its fixed preprocessing.

CITE-Net is a small residual CNN (about 2 million parameters) pre-trained by the organisers
on 12,000 synthetic texture images (spots, stripes, rings, patches, cracks ...).
It runs comfortably on a CPU.

Use:
    from citenet import CITENet, load_pretrained, preprocess, CLASSES
    model = load_pretrained("citenet_pretrained.pt", num_classes=len(CLASSES))   # new 6-class head
    x = preprocess(pil_images)            # (N, 3, 96, 96) float tensor
    logits = model(x)

Rules: keep this architecture and this preprocess(). The organiser's evaluate.py builds
CITENet(num_classes=6) and loads your saved state_dict, so do not rename or add layers.
(Dropout is not saved in the weights, so you may change the dropout value while training.)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

CLASSES = ["healthy", "rust", "leaf_spot", "blight", "powdery_mildew", "mosaic"]
IMG_SIZE = 96
MEAN = (0.5, 0.5, 0.5)
STD = (0.25, 0.25, 0.25)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, 2, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, 2, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.b2(self.c2(self.act(self.b1(self.c1(x))))) + self.skip(x))


class CITENet(nn.Module):
    def __init__(self, num_classes=6, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.layer1 = Block(32, 64)
        self.layer2 = Block(64, 128)
        self.layer3 = Block(128, 192)
        self.layer4 = Block(192, 256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, num_classes)

    def features(self, x):
        return self.pool(self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))).flatten(1)

    def forward(self, x):
        return self.classifier(self.dropout(self.features(x)))


def load_pretrained(path, num_classes=6, dropout=0.2):
    """Load the pre-trained backbone and attach a NEW, randomly initialised classifier head."""
    model = CITENet(num_classes=num_classes, dropout=dropout)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert all(k.startswith("classifier.") for k in missing) and not unexpected, (missing, unexpected)
    return model


def preprocess(images):
    """PIL images (or HxWx3 uint8 arrays) -> normalised float tensor (N, 3, 96, 96). Fixed for everyone."""
    arrs = []
    for im in images:
        if not isinstance(im, np.ndarray):
            im = np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        arrs.append(im.astype(np.float32) / 255.0)
    x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)
    return (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
