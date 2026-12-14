import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from citenet import CLASSES, CITENet, preprocess
from paths import MODEL, TEST_CSV, TEST_DIR, TRAIN_CSV, TRAIN_DIR

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    model = CITENet(num_classes=len(CLASSES))
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, state


def test_model_loads_strictly_with_official_architecture():
    model, state = load_model()
    assert isinstance(model, CITENet)
    expected = CITENet(num_classes=6).state_dict().keys()
    assert set(state.keys()) == set(expected)
    n = sum(p.numel() for p in model.parameters())
    assert 1_800_000 < n < 2_200_000, n


def test_state_has_no_nan_or_inf():
    _, state = load_model()
    for key, value in state.items():
        if value.is_floating_point():
            assert torch.isfinite(value).all(), key


def test_preprocess_is_fixed_shape_and_range():
    images = [
        Image.new("RGB", (96, 96), (120, 80, 40)),
        Image.new("RGB", (320, 180), (0, 0, 0)),
    ]
    x = preprocess(images)
    assert tuple(x.shape) == (2, 3, 96, 96)
    assert x.dtype == torch.float32
    assert float(x.min()) >= -2.01 and float(x.max()) <= 2.01


def test_forward_is_deterministic_in_eval_mode():
    model, _ = load_model()
    x = preprocess([Image.open(TRAIN_DIR / "train" / "train_0000.png")])
    with torch.no_grad():
        a = model(x)
        b = model(x)
    assert a.shape == (1, 6)
    assert torch.allclose(a, b, atol=1e-6)
    assert torch.isfinite(a).all()


def test_held_out_accuracy_on_stratified_sample():
    rows = list(csv.DictReader(open(TEST_CSV)))
    by_class = {c: [] for c in CLASSES}
    for r in rows:
        by_class[r["label"]].append(r)
    selected = []
    for c in CLASSES:
        selected.extend(by_class[c][:25])  # 150 images total
    x = preprocess([Image.open(TEST_DIR / r["image"]) for r in selected])
    y = np.array([CLASSES.index(r["label"]) for r in selected])
    model, _ = load_model()
    with torch.no_grad():
        pred = torch.cat([model(x[i:i + 128]).argmax(1) for i in range(0, len(x), 128)]).numpy()
    score = f1_score(y, pred, average="macro")
    assert score > 0.95, score


def test_notebook_is_valid_and_saves_the_model():
    nb_path = ROOT / "CITE_notebook.ipynb"
    nb = json.load(open(nb_path, encoding="utf-8"))
    code_cells = [c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                  for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for i, source in enumerate(code_cells):
        compile(source, f"notebook-cell-{i}", "exec")
    assert any("torch.save(" in s for s in code_cells)
    assert any("CITE_model.pt" in s for s in code_cells)
    assert any("load_pretrained" in s for s in code_cells)
    assert any("preprocess(" in s for s in code_cells)


def test_fixed_split_is_disjoint_and_stratified():
    rows = list(csv.DictReader(open(TRAIN_CSV)))
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    tr, va = train_test_split(np.arange(len(y)), test_size=0.2, random_state=0, stratify=y)
    assert len(tr) == 432 and len(va) == 108
    assert len(set(tr.tolist()) & set(va.tolist())) == 0
    for c in range(len(CLASSES)):
        frac = (y[va] == c).mean() / (y == c).mean()
        assert 0.9 < frac < 1.1, (c, frac)
