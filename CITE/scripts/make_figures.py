"""Generate every figure used in the README, docs and reports.

Run:  python scripts/make_figures.py
Outputs: results/figures/*.png and the required learning_curves.png at the repo root.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from citenet import CITENet, CLASSES, preprocess  # noqa: E402
from paths import RESULTS, TEST_CSV, TEST_DIR, TRAIN_CSV, TRAIN_DIR  # noqa: E402
from training import DEFAULT_CFG, augment, load_split, predict  # noqa: E402

FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TRAIN_ROWS = list(csv.DictReader(open(TRAIN_CSV)))
METRICS = json.loads((RESULTS / "metrics.json").read_text())
COLORS = {
    "green": "#2f9b5b",
    "dark": "#1f3a2a",
    "light": "#dff3e7",
    "orange": "#d98c3f",
    "red": "#c0504d",
    "blue": "#4c78a8",
    "gray": "#6b7a72",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#c9d5ce",
    "axes.labelcolor": "#24312a",
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, name, root_copy=False):
    path = FIG / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if root_copy:
        fig.savefig(ROOT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def to_display(x):
    """Normalised tensor (3,96,96) -> HWC uint8-compatible float image."""
    x = (x.detach().cpu() * 0.25 + 0.5).clamp(0, 1)
    return x.permute(1, 2, 0).numpy()


def box(ax, xy, w, h, text, face="#eef6f1", edge=COLORS["green"], size=8.5, weight="normal"):
    p = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                       linewidth=1.2, edgecolor=edge, facecolor=face)
    ax.add_patch(p)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=size, color="#1e2b24", fontweight=weight, linespacing=1.35)


def arrow(ax, start, end, color=COLORS["green"], rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=1.4, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------- 1. samples
def fig_class_samples():
    by = {c: [r for r in TRAIN_ROWS if r["label"] == c] for c in CLASSES}
    fig, axes = plt.subplots(3, 6, figsize=(13, 6.6))
    for j, c in enumerate(CLASSES):
        for k in range(3):
            ax = axes[k, j]
            ax.imshow(Image.open(TRAIN_DIR / by[c][k]["image"]))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#dfe8e2")
            if k == 0:
                ax.set_title(f"{c}\n({len(by[c])} train)", color=COLORS["dark"])
    fig.suptitle("One image per row from each training class (96×96, imbalanced)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "class_samples.png")


# ---------------------------------------------------------------- 2. distribution
def fig_data_distribution():
    train_counts = [sum(r["label"] == c for r in TRAIN_ROWS) for c in CLASSES]
    test_counts = [150] * 6
    x = np.arange(6)
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    b1 = ax.bar(x - 0.19, train_counts, 0.38, label="train (540)", color=COLORS["green"])
    b2 = ax.bar(x + 0.19, test_counts, 0.38, label="held-out test (900)", color="#a9c9b7")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                    f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, CLASSES, rotation=18, ha="right")
    ax.set_ylabel("images")
    ax.set_ylim(0, 175)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Training is imbalanced; the test set is balanced at 150/class")
    fig.tight_layout()
    save(fig, "data_distribution.png")


# ---------------------------------------------------------------- 3. augmentation
def fig_augmentation_grid():
    row = next(r for r in TRAIN_ROWS if r["label"] == "rust")
    img = Image.open(TRAIN_DIR / row["image"])
    x = preprocess([img])
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.6))
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("original", fontsize=9)
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])
    for i in range(1, 9):
        ax = axes[i // 3, i % 3]
        ax.imshow(to_display(augment(x.clone(), DEFAULT_CFG)[0]))
        ax.set_title(f"random policy draw {i}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Camera-robust augmentation samples (different random draws)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "augmentation_grid.png")


# ---------------------------------------------------------------- 4. architecture
def fig_architecture():
    model = CITENet(num_classes=6)
    params = {name: sum(p.numel() for p in mod.parameters())
              for name, mod in model.named_children()}
    total = sum(p.numel() for p in model.parameters())

    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    top = [
        ("Input", "3 × 96 × 96", "RGB, normalised"),
        ("Stem", "32 × 96 × 96", f"3×3 conv, BN, ReLU\n{params['stem']:,} params"),
        ("layer1", "64 × 48 × 48", f"Block(32→64), stride 2\n{params['layer1']:,} params"),
        ("layer2", "128 × 24 × 24", f"Block(64→128), stride 2\n{params['layer2']:,} params"),
        ("layer3", "192 × 12 × 12", f"Block(128→192), stride 2\n{params['layer3']:,} params"),
        ("layer4", "256 × 6 × 6", f"Block(192→256), stride 2\n{params['layer4']:,} params"),
    ]
    xs = [0.015, 0.185, 0.355, 0.525, 0.695, 0.865]
    for (name, shape, detail), x in zip(top, xs):
        box(ax, (x, 0.68), 0.12, 0.20, f"{name}\n{shape}\n{detail}", size=7.6)
        if x < 0.85:
            arrow(ax, (x + 0.12, 0.78), (x + 0.165, 0.78))

    bottom = [
        ("AdaptiveAvgPool2d(1)", "256 × 1 × 1 → 256", "global average"),
        ("Dropout", "p = 0.3", "training only"),
        ("Linear", "256 → 6", f"{params['classifier']:,} params"),
        ("Output", "6 logits", "softmax → probabilities"),
    ]
    bxs = [0.015, 0.26, 0.505, 0.75]
    for (name, shape, detail), x in zip(bottom, bxs):
        box(ax, (x, 0.36), 0.20, 0.19, f"{name}\n{shape}\n{detail}", size=8)
        if x < 0.74:
            arrow(ax, (x + 0.20, 0.455), (x + 0.235, 0.455))
    arrow(ax, (0.925, 0.68), (0.925, 0.56), rad=0.0)
    arrow(ax, (0.925, 0.56), (0.85, 0.47), rad=0.0)

    # Block detail
    box(ax, (0.015, 0.04), 0.50, 0.22, "", face="#f7fbf8", edge="#9cc7ab")
    ax.text(0.035, 0.235, "Block(cin → cout) detail", fontsize=9.5, fontweight="bold",
            color=COLORS["dark"])
    seq = [("Conv 3×3\nstride 2", 0.035), ("BN", 0.135), ("ReLU", 0.205),
           ("Conv 3×3\nstride 1", 0.275), ("BN", 0.375)]
    for label, x in seq:
        box(ax, (x, 0.10), 0.075, 0.10, label, size=7.0)
        if x < 0.36:
            arrow(ax, (x + 0.075, 0.15), (x + 0.092, 0.15))
    box(ax, (0.285, 0.035), 0.12, 0.045, "1×1 conv stride 2 + BN", size=6.2,
        face="#fff6e8", edge=COLORS["orange"])
    arrow(ax, (0.405, 0.20), (0.45, 0.20))
    arrow(ax, (0.345, 0.08), (0.45, 0.20), color=COLORS["orange"], rad=-0.2)
    box(ax, (0.45, 0.10), 0.045, 0.10, "+", size=13)
    arrow(ax, (0.495, 0.15), (0.52, 0.15))
    box(ax, (0.52, 0.10), 0.06, 0.10, "ReLU", size=7)
    ax.text(0.42, 0.275, "skip connection", fontsize=7.5, color=COLORS["orange"])

    # notes
    ax.text(0.56, 0.24,
            "Every convolution is bias-free; BatchNorm has affine weights.\n"
            "The only non-linearity is ReLU (in-place). The classifier is linear.\n"
            "Dropout is not stored in the state dict; eval() disables it.",
            fontsize=8.4, color="#46554c", va="top", linespacing=1.5)
    ax.text(0.56, 0.10, f"Total parameters: {total:,}  (~2M)", fontsize=11,
            fontweight="bold", color=COLORS["dark"])
    ax.set_title("CITE-Net architecture — supplied design, unchanged", fontsize=14,
                 fontweight="bold", color=COLORS["dark"], pad=14)
    save(fig, "architecture.png")


# ---------------------------------------------------------------- 5. pipeline
def fig_training_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [
        ("540 supplied images\n96 × 96 RGB, imbalanced", 0.90, "#eaf4ee", COLORS["green"]),
        ("Fixed stratified split\n432 train / 108 validation", 0.79, "#eaf4ee", COLORS["green"]),
        ("Batch 32\nshuffle every epoch", 0.68, "#eaf4ee", COLORS["green"]),
        ("Camera-robust augmentation\n13 random operations", 0.57, "#fff6e8", COLORS["orange"]),
        ("CITENet forward\n1,951,910 parameters", 0.46, "#eaf4ee", COLORS["green"]),
        ("Weighted cross-entropy\ninverse-frequency + label smoothing 0.05", 0.35, "#eaf4ee", COLORS["green"]),
        ("AdamW\nbackbone 1e-3 / head 3e-3 / wd 1e-3", 0.24, "#eaf4ee", COLORS["green"]),
        ("Cosine schedule\n22 epochs, eta_min 1e-5", 0.13, "#eaf4ee", COLORS["green"]),
    ]
    for text, y, face, edge in steps:
        box(ax, (0.08, y - 0.045), 0.62, 0.075, text, face=face, edge=edge, size=9)
    for y in [0.90, 0.79, 0.68, 0.57, 0.46, 0.35, 0.24]:
        arrow(ax, (0.39, y - 0.045), (0.39, y - 0.067))
    # evaluation branch
    box(ax, (0.73, 0.66), 0.24, 0.13,
        "Every epoch\nclean val F1\n+ 2 camera-shifted val F1", face="#eef3fb", edge=COLORS["blue"], size=8)
    arrow(ax, (0.70, 0.70), (0.73, 0.70), color=COLORS["blue"])
    box(ax, (0.73, 0.47), 0.24, 0.12, "Best checkpoint\n(epoch 21 on 80/20)", face="#eef3fb", edge=COLORS["blue"], size=8)
    arrow(ax, (0.85, 0.66), (0.85, 0.59), color=COLORS["blue"])
    box(ax, (0.73, 0.30), 0.24, 0.12, "Retrain on all 540\nfixed 22 epochs", face="#eaf4ee", edge=COLORS["green"], size=8)
    arrow(ax, (0.85, 0.47), (0.85, 0.42))
    box(ax, (0.73, 0.13), 0.24, 0.12, "SWA last 5 epochs\n+ BN recalibration", face="#f2ecf8", edge="#7b5ea7", size=8)
    arrow(ax, (0.85, 0.30), (0.85, 0.25), color="#7b5ea7")
    box(ax, (0.73, 0.00), 0.24, 0.08, "CITE_model.pt", face="#e6f2ea", edge=COLORS["dark"], size=9)
    arrow(ax, (0.85, 0.13), (0.85, 0.08), color=COLORS["dark"])
    ax.set_title("Training pipeline — exact order of operations", fontsize=14,
                 fontweight="bold", color=COLORS["dark"], pad=12)
    save(fig, "training_pipeline.png")


# ---------------------------------------------------------------- 6. curves
def fig_learning_curves():
    split = json.loads((RESULTS / "final_split.json").read_text())
    h = split["history"]
    best = split["best_epoch"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(h["epoch"], h["train_f1"], "o-", ms=4, color=COLORS["green"], label="train F1 (clean)")
    ax.plot(h["epoch"], h["val_f1"], "s-", ms=4, color=COLORS["blue"], label="validation F1 (clean)")
    ax.plot(h["epoch"], h["shift_f1"], "^--", ms=4, color=COLORS["orange"],
            alpha=0.85, label="validation F1 (camera-shifted)")
    ax.axvline(best, color=COLORS["gray"], ls=":", lw=1.2)
    ax.annotate(f"selected epoch {best}", xy=(best, 0.55), xytext=(best - 6.5, 0.62),
                fontsize=8, color=COLORS["gray"])
    ax.set_xlabel("epoch")
    ax.set_ylabel("macro F1")
    ax.set_ylim(0.15, 1.02)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title("Learning curves — final recipe on the fixed 80/20 split", color=COLORS["dark"])
    fig.tight_layout()
    save(fig, "learning_curves.png", root_copy=True)


# ---------------------------------------------------------------- 7. confusion
def fig_confusion():
    cm = np.asarray(METRICS["confusion"])
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=cm.max())
    ax.set_xticks(range(6), CLASSES, rotation=32, ha="right", fontsize=8)
    ax.set_yticks(range(6), CLASSES, fontsize=8)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "#1e2b24",
                    fontweight="bold" if i == j else "normal")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Final model — held-out test (900 images)", color=COLORS["dark"])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save(fig, "confusion_matrix_test.png")


# ---------------------------------------------------------------- 8. per class
def fig_per_class():
    per = METRICS["per_class"]
    vals = [per[c]["f1"] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    bars = ax.bar(CLASSES, vals, color=COLORS["green"])
    ax.set_ylim(0.8, 1.005)
    ax.set_ylabel("F1")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=20)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}",
                ha="center", fontsize=8.5)
    ax.set_title("Per-class F1 on the 900-image held-out test", color=COLORS["dark"])
    fig.tight_layout()
    save(fig, "per_class_f1.png")


# ---------------------------------------------------------------- 9. comparison
def fig_candidates():
    order = ["starter_baseline", "split_best_80_20", "all_data_last", "all_data_swa"]
    labels = ["starter\n(8 ep, no aug)", "80/20\nbest epoch", "all data\nlast epoch", "all data\nSWA"]
    comp = METRICS["comparison"]
    train = [comp[k]["train_f1"] for k in order]
    test = [comp[k]["test"]["f1"] for k in order]
    final = [comp[k]["final"] for k in order]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    ax.bar(x - 0.19, train, 0.38, label="train F1", color="#a9c9b7")
    ax.bar(x + 0.19, test, 0.38, label="test F1", color=COLORS["green"])
    for i in range(len(order)):
        ax.text(i - 0.19, train[i] + 0.01, f"{train[i]:.3f}", ha="center", fontsize=7.5)
        ax.text(i + 0.19, test[i] + 0.01, f"{test[i]:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("macro F1")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Train vs held-out test F1", color=COLORS["dark"])
    ax = axes[1]
    bars = ax.bar(x, final, color=[COLORS["red"], COLORS["blue"], COLORS["orange"], COLORS["green"]])
    for b, v in zip(bars, final):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("FINAL")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Official FINAL score", color=COLORS["dark"])
    fig.suptitle("Overfitting control: the all-data last epoch has the highest train F1 but loses test F1; SWA fixes it",
                 fontsize=11, fontweight="bold", color=COLORS["dark"], y=1.02)
    fig.tight_layout()
    save(fig, "candidate_comparison.png")


# ---------------------------------------------------------------- 10. score table
def fig_score_table():
    m = METRICS
    rows = [
        ("macro precision", f"{m['test']['precision']:.4f}"),
        ("macro recall", f"{m['test']['recall']:.4f}"),
        ("macro F1", f"{m['test']['f1']:.4f}"),
        ("test score  (P+R+F1)/3", f"{m['test_score']:.4f}"),
        ("train F1  (540 images)", f"{m['train_f1']:.4f}"),
        ("gap  train − test", f"{m['gap']:.4f}"),
        ("penalty  0.5×max(0,gap−0.03)", f"{m['penalty']:.4f}"),
        ("FINAL  test score − penalty", f"{m['final']:.4f}"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["metric", "value"], loc="center",
                     cellLoc="center", colWidths=[0.62, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.35)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e4dc")
        if r == 0:
            cell.set_facecolor(COLORS["dark"])
            cell.set_text_props(color="white", fontweight="bold")
        elif r == len(rows):
            cell.set_facecolor("#dff3e7")
            cell.set_text_props(color=COLORS["dark"], fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7fbf8")
    ax.set_title("Official score decomposition — final model", color=COLORS["dark"], pad=12)
    fig.tight_layout()
    save(fig, "score_table.png")


# ---------------------------------------------------------------- 11. similarity
def perceptual_vectors(items, folder, size=32):
    vecs = []
    for r in items:
        im = Image.open(folder / r["image"]).convert("RGB").resize((size, size), Image.BILINEAR)
        v = np.asarray(im, np.float32).reshape(-1)
        v = (v - v.mean()) / (v.std() + 1e-6)
        vecs.append(v / (np.linalg.norm(v) + 1e-6))
    return np.stack(vecs)


def fig_similarity():
    te_rows = list(csv.DictReader(open(TEST_CSV)))
    xtr = perceptual_vectors(TRAIN_ROWS, TRAIN_DIR)
    xte = perceptual_vectors(te_rows, TEST_DIR)
    best = (xte @ xtr.T).max(axis=1)
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.hist(best, bins=48, color=COLORS["green"], edgecolor="white", linewidth=0.5)
    ax.axvline(0.99, color=COLORS["red"], ls="--", lw=1.5, label="0.99 duplicate threshold")
    ax.set_xlabel("max cosine similarity to any training image")
    ax.set_ylabel("test images")
    ax.set_title("Train→test nearest-neighbour similarity: no duplicates", color=COLORS["dark"])
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.012, 0.92, f"max = {best.max():.4f}\n> 0.99: {(best > 0.99).sum()}\n> 0.95: {(best > 0.95).sum()}",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7fbf8", edgecolor="#d7e4dc"))
    fig.tight_layout()
    save(fig, "similarity_hist.png")


# ---------------------------------------------------------------- 12. predictions
def fig_test_predictions():
    xte, yte, rows = load_split(TEST_CSV, TEST_DIR)
    model = CITENet(num_classes=6)
    model.load_state_dict(torch.load(ROOT / "CITE_model.pt", map_location="cpu", weights_only=True), strict=True)
    model.eval()
    pred = predict(model, xte)
    y = yte.numpy()
    fig, axes = plt.subplots(3, 6, figsize=(13, 6.9))
    for j, c in enumerate(CLASSES):
        ci = CLASSES.index(c)
        correct = np.where((y == ci) & (pred == ci))[0]
        wrong = np.where((y == ci) & (pred != ci))[0]
        picks = list(correct[:2]) + (list(wrong[:1]) if len(wrong) else list(correct[2:3]))
        for k in range(3):
            ax = axes[k, j]
            if k >= len(picks):
                ax.axis("off"); continue
            i = int(picks[k])
            ax.imshow(to_display(xte[i]))
            ax.set_xticks([]); ax.set_yticks([])
            ok = pred[i] == y[i]
            ax.set_title(f"true: {CLASSES[y[i]]}\npred: {CLASSES[pred[i]]}",
                         fontsize=7.2, color=COLORS["green"] if ok else COLORS["red"])
            for s in ax.spines.values():
                s.set_color(COLORS["green"] if ok else COLORS["red"])
                s.set_linewidth(1.8)
    fig.suptitle("Held-out test predictions — green = correct, red = error",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "test_predictions_grid.png")


# ---------------------------------------------------------------- 13. gradcam
class GradCAM:
    def __init__(self, model):
        self.model = model
        self.acts = None
        model.layer4.register_forward_hook(self._hook)

    def _hook(self, _m, _i, output):
        self.acts = output

    def compute(self, x, idx):
        self.model.zero_grad()
        logits = self.model(x)
        grads = torch.autograd.grad(logits[0, idx], self.acts)[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1))[0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()


def overlay_cam(x, cam):
    base = to_display(x)
    cam_img = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((96, 96), Image.BILINEAR),
                         np.float32) / 255.0
    import matplotlib.cm as cm
    heat = cm.jet(cam_img)[..., :3]
    return np.clip(0.55 * base + 0.45 * heat, 0, 1)


def fig_gradcam():
    xte, yte, _ = load_split(TEST_CSV, TEST_DIR)
    model = CITENet(num_classes=6)
    model.load_state_dict(torch.load(ROOT / "CITE_model.pt", map_location="cpu", weights_only=True), strict=True)
    model.eval()
    pred = predict(model, xte)
    y = yte.numpy()
    cam = GradCAM(model)
    fig, axes = plt.subplots(2, 6, figsize=(13, 5.0))
    for j, c in enumerate(CLASSES):
        ci = CLASSES.index(c)
        idxs = np.where((y == ci) & (pred == ci))[0]
        i = int(idxs[0])
        x = xte[i:i + 1]
        heat = cam.compute(x, ci)
        axes[0, j].imshow(to_display(x[0]))
        axes[0, j].set_title(f"{c}\ntrue = {CLASSES[ci]}", fontsize=8)
        axes[1, j].imshow(overlay_cam(x[0], heat))
        axes[1, j].set_title("Grad-CAM", fontsize=8)
        for ax in (axes[0, j], axes[1, j]):
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Grad-CAM on correctly classified held-out images — the model looks at lesions, not the background",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "gradcam_grid.png")


def main():
    fig_class_samples()
    fig_data_distribution()
    fig_augmentation_grid()
    fig_architecture()
    fig_training_pipeline()
    fig_learning_curves()
    fig_confusion()
    fig_per_class()
    fig_candidates()
    fig_score_table()
    fig_similarity()
    fig_test_predictions()
    fig_gradcam()
    print("\nall figures written to", FIG)


if __name__ == "__main__":
    main()
