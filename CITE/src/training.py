"""Shared training/evaluation utilities for the CITE-Net leaf challenge."""
from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]

from citenet import CLASSES, CITENet, load_pretrained, preprocess  # noqa: E402
from paths import PRETRAINED, TEST_CSV, TEST_DIR, TRAIN_CSV, TRAIN_DIR  # noqa: E402

N_CLASSES = len(CLASSES)
DEVICE = torch.device("cpu")

DEFAULT_CFG = {
    "epochs": 30,
    "batch_size": 32,
    "lr_backbone": 1e-3,
    "lr_head": 3e-3,
    "weight_decay": 1e-3,
    "dropout": 0.3,
    "label_smoothing": 0.05,
    "class_weight_power": 1.0,
    "scheduler": "cosine",
    "seed": 0,
    # augmentation
    "rrc_p": 0.6,
    "rrc_scale": (0.72, 1.0),
    "hflip_p": 1.0,
    "vflip_p": 1.0,
    "rot90_p": 1.0,
    "affine_p": 0.8,
    "rot_deg": 18.0,
    "zoom": (0.88, 1.12),
    "trans": 0.08,
    "color_p": 0.85,
    "bright": (-0.8, 0.35),
    "contrast": (0.75, 1.3),
    "sat": (0.55, 1.45),
    "chan": 0.18,
    "warm_max": 0.3,
    "gray_p": 0.08,
    "blur_p": 0.3,
    "blur_sigma": (0.35, 1.4),
    "noise_p": 0.5,
    "noise_sigma": (0.02, 0.12),
    "erase_p": 0.25,
    "erase_frac": (0.06, 0.2),
    "mixup_p": 0.0,
    "mixup_alpha": 0.2,
    "cutmix_p": 0.0,
    "cutmix_alpha": 1.0,
    # selection / averaging
    "select": "shift",  # "shift" uses camera-shifted validation
    "patience": 8,
    "swa_last": 5,
    "bn_recalib": 20,
}


def load_split(csv_path: Path, image_root: Path):
    rows = list(csv.DictReader(open(csv_path)))
    images = [Image.open(image_root / r["image"]) for r in rows]
    x = preprocess(images)
    y = torch.tensor([CLASSES.index(r["label"]) for r in rows], dtype=torch.long)
    return x, y, rows


def macro_metrics(y_true, y_pred):
    return {
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def predict(model, x, batch_size=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            out.append(model(x[i:i + batch_size]).argmax(1))
    return torch.cat(out).numpy()


def _rand(batch, lo, hi):
    return torch.empty(batch).uniform_(lo, hi)


def random_resized_crop(x, scale):
    b, c, h, w = x.shape
    out = torch.empty_like(x)
    for i in range(b):
        placed = False
        for _ in range(10):
            area = random.uniform(*scale) * h * w
            aspect = math.exp(random.uniform(math.log(0.8), math.log(1.25)))
            ch = int(round(math.sqrt(area / aspect)))
            cw = int(round(math.sqrt(area * aspect)))
            if 0 < ch <= h and 0 < cw <= w:
                top = random.randint(0, h - ch)
                left = random.randint(0, w - cw)
                crop = x[i:i + 1, :, top:top + ch, left:left + cw]
                out[i:i + 1] = F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False)
                placed = True
                break
        if not placed:
            out[i] = x[i]
    return out


def augment(x, cfg):
    x = x.clone()
    b, c, h, w = x.shape
    if random.random() < cfg["rrc_p"]:
        x = random_resized_crop(x, cfg["rrc_scale"])

    if random.random() < cfg["hflip_p"]:
        idx = torch.rand(b) < 0.5
        x[idx] = torch.flip(x[idx], dims=[3])
    if random.random() < cfg["vflip_p"]:
        idx = torch.rand(b) < 0.5
        x[idx] = torch.flip(x[idx], dims=[2])
    if random.random() < cfg["rot90_p"]:
        k = torch.randint(0, 4, (b,))
        for kk in range(1, 4):
            idx = k == kk
            if idx.any():
                x[idx] = torch.rot90(x[idx], kk, [2, 3])

    if random.random() < cfg["affine_p"]:
        ang = _rand(b, -cfg["rot_deg"], cfg["rot_deg"]) * math.pi / 180.0
        sc = _rand(b, *cfg["zoom"])
        tx = _rand(b, -cfg["trans"], cfg["trans"])
        ty = _rand(b, -cfg["trans"], cfg["trans"])
        cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
        theta = torch.zeros(b, 2, 3)
        theta[:, 0, 0] = cos
        theta[:, 0, 1] = -sin
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin
        theta[:, 1, 1] = cos
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    if random.random() < cfg["color_p"]:
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mean) * _rand(b, *cfg["contrast"]).view(b, 1, 1, 1) + mean
        gray = (x * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
        x = gray + (x - gray) * _rand(b, *cfg["sat"]).view(b, 1, 1, 1)
        x = x + _rand(b, *cfg["bright"]).view(b, 1, 1, 1)

        delta = torch.empty(b, 3, 1, 1).uniform_(-cfg["chan"], cfg["chan"])
        warm = (torch.rand(b) < 0.5).float().view(b, 1, 1, 1)
        delta[:, 0:1] += warm * _rand(b, 0.0, cfg["warm_max"]).view(b, 1, 1, 1)
        delta[:, 2:3] -= warm * _rand(b, 0.0, cfg["warm_max"]).view(b, 1, 1, 1)
        x = x + delta

    if random.random() < cfg["gray_p"]:
        gray = (x * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
        x = gray.repeat(1, 3, 1, 1)

    if random.random() < cfg["blur_p"]:
        sigma = random.uniform(*cfg["blur_sigma"])
        ax = torch.arange(-1, 2).float()
        k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
        k = k / k.sum()
        kernel = (k[:, None] * k[None, :]).expand(3, 1, 3, 3)
        x = F.conv2d(x, kernel, padding=1, groups=3)

    if random.random() < cfg["noise_p"]:
        x = x + torch.randn_like(x) * random.uniform(*cfg["noise_sigma"])

    if random.random() < cfg["erase_p"]:
        for i in range(b):
            if random.random() < 0.5:
                eh = int(h * random.uniform(*cfg["erase_frac"]))
                ew = int(w * random.uniform(*cfg["erase_frac"]))
                if eh > 0 and ew > 0:
                    top = random.randint(0, h - eh)
                    left = random.randint(0, w - ew)
                    x[i, :, top:top + eh, left:left + ew] = 0.0
    return x


def camera_shift(x, seed=0):
    """Approximate the hidden-test camera: brightness/white-balance shift, blur, noise."""
    g = torch.Generator().manual_seed(seed)
    b = x.shape[0]
    s = torch.empty(b).uniform_(0.62, 1.15, generator=g).view(b, 1, 1, 1)
    x = x * s + 2.0 * (s - 1.0)
    gains = torch.stack([
        torch.empty(b).uniform_(1.0, 1.15, generator=g),
        torch.ones(b),
        torch.empty(b).uniform_(0.82, 0.97, generator=g),
    ], dim=1).view(b, 3, 1, 1)
    x = x * gains + 2.0 * (gains - 1.0)

    sigma = random.uniform(0.5, 1.2)
    ax = torch.arange(-1, 2).float()
    k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    kernel = (k[:, None] * k[None, :]).expand(3, 1, 3, 3)
    x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel, groups=3)

    noise = torch.empty(b, 1, 1, 1).uniform_(0.03, 0.12, generator=g)
    x = x + torch.randn(x.shape, generator=g) * noise
    return x


def shifted_eval_set(x, seed=101, copies=2):
    return [camera_shift(x, seed=seed + i) for i in range(copies)]


def class_weights(y, power):
    counts = torch.bincount(y, minlength=N_CLASSES).float()
    w = (counts.sum() / counts) ** power
    return w / w.mean()


def make_model(cfg, seed=None):
    torch.manual_seed(cfg["seed"] if seed is None else seed)
    np.random.seed(cfg["seed"] if seed is None else seed)
    random.seed(cfg["seed"] if seed is None else seed)
    return load_pretrained(str(PRETRAINED), num_classes=N_CLASSES, dropout=cfg["dropout"])


def train_one(x, y, tr_idx, va_idx, cfg, folds_seed=0, log_prefix=""):
    cfg = {**DEFAULT_CFG, **cfg}
    model = make_model(cfg)

    backbone = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    head = list(model.classifier.parameters())
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": cfg["lr_backbone"]}, {"params": head, "lr": cfg["lr_head"]}],
        weight_decay=cfg["weight_decay"],
    )
    steps = math.ceil(len(tr_idx) / cfg["batch_size"])
    if cfg["scheduler"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[cfg["lr_backbone"], cfg["lr_head"]], total_steps=cfg["epochs"] * steps,
            pct_start=0.15, div_factor=10.0, final_div_factor=100.0,
        )
    elif cfg["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-5)
    else:
        sched = None

    weight = class_weights(y[tr_idx], cfg["class_weight_power"])
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg["label_smoothing"])

    xva = x[va_idx]
    yva = y[va_idx].numpy()
    shift_sets = shifted_eval_set(xva, seed=101)
    hist = {"epoch": [], "train_f1": [], "val_f1": [], "shift_f1": []}
    best = {"score": -1.0, "state": None, "epoch": -1, "val_f1": 0.0, "shift_f1": 0.0}
    swa_states = []
    start = time.time()

    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.tensor(tr_idx)[torch.randperm(len(tr_idx))]
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            xb = augment(x[b], cfg)
            yb = y[b]
            if cfg["mixup_p"] > 0 and random.random() < cfg["mixup_p"]:
                lam = float(np.random.beta(cfg["mixup_alpha"], cfg["mixup_alpha"]))
                perm2 = torch.randperm(len(b))
                xb = lam * xb + (1 - lam) * xb[perm2]
                out = model(xb)
                loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[perm2])
            elif cfg["cutmix_p"] > 0 and random.random() < cfg["cutmix_p"]:
                lam = float(np.random.beta(cfg["cutmix_alpha"], cfg["cutmix_alpha"]))
                perm2 = torch.randperm(len(b))
                cut = int(x[b].shape[2] * math.sqrt(1 - lam))
                cy, cx = random.randint(0, x[b].shape[2] - 1), random.randint(0, x[b].shape[3] - 1)
                y1, y2 = max(0, cy - cut // 2), min(x[b].shape[2], cy + cut // 2)
                x1, x2 = max(0, cx - cut // 2), min(x[b].shape[3], cx + cut // 2)
                xb[:, :, y1:y2, x1:x2] = x[b][perm2][:, :, y1:y2, x1:x2]
                lam = 1 - ((y2 - y1) * (x2 - x1) / (x[b].shape[2] * x[b].shape[3]))
                out = model(xb)
                loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[perm2])
            else:
                loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None and cfg["scheduler"] == "onecycle":
                sched.step()
        if sched is not None and cfg["scheduler"] == "cosine":
            sched.step()

        p_tr = predict(model, x[tr_idx])
        p_va = predict(model, xva)
        f_tr = macro_metrics(y[tr_idx].numpy(), p_tr)["f1"]
        va_m = macro_metrics(yva, p_va)
        sh_m = [macro_metrics(yva, predict(model, xs)) for xs in shift_sets]
        f_sh = float(np.mean([m["f1"] for m in sh_m]))
        hist["epoch"].append(ep + 1)
        hist["train_f1"].append(f_tr)
        hist["val_f1"].append(va_m["f1"])
        hist["shift_f1"].append(f_sh)

        select = f_sh if cfg["select"] == "shift" else va_m["f1"]
        if select > best["score"]:
            best = {
                "score": select,
                "state": {k: v.clone() for k, v in model.state_dict().items()},
                "epoch": ep + 1,
                "val_f1": va_m["f1"],
                "shift_f1": f_sh,
                "metrics": va_m,
                "shift_metrics": {k: float(np.mean([m[k] for m in sh_m])) for k in ("precision", "recall", "f1")},
                "wait": 0,
            }
        else:
            best["wait"] = best.get("wait", 0) + 1

        if cfg["swa_last"] > 0 and ep >= cfg["epochs"] - cfg["swa_last"]:
            swa_states.append({k: v.clone() for k, v in model.state_dict().items()})

        if log_prefix:
            print(f"{log_prefix} ep {ep + 1:2d}: train {f_tr:.3f} val {va_m['f1']:.3f} "
                  f"shift {f_sh:.3f} lr {opt.param_groups[0]['lr']:.1e}", flush=True)

        if cfg["patience"] > 0 and best.get("wait", 0) >= cfg["patience"] and ep + 1 >= 10:
            if log_prefix:
                print(f"{log_prefix} early stop at epoch {ep + 1}", flush=True)
            break

    # stochastic weight averaging over the last epochs
    swa = None
    if len(swa_states) >= 2:
        avg = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in swa_states[0].items()}
        for st in swa_states:
            for k, v in st.items():
                avg[k] += v.float() / len(swa_states)
        for k in avg:
            if swa_states[0][k].dtype in (torch.int64, torch.int32):
                avg[k] = swa_states[0][k].clone()
        swa = avg

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    elapsed = time.time() - start
    return model, hist, best, swa, elapsed


def recalibrate_bn(model, x, y=None, batches=20, batch_size=32, seed=0):
    model.train()
    g = torch.Generator().manual_seed(seed)
    n = len(x)
    with torch.no_grad():
        for _ in range(batches):
            idx = torch.randint(0, n, (batch_size,), generator=g)
            model(x[idx])
    model.eval()


def eval_state(state, x, y, idx=None, shift_seeds=()):
    model = CITENet(num_classes=N_CLASSES)
    model.load_state_dict(state, strict=True)
    model.eval()
    xx = x if idx is None else x[idx]
    yy = y if idx is None else y[idx]
    out = {"clean": macro_metrics(yy.numpy(), predict(model, xx))}
    if shift_seeds:
        ms = [macro_metrics(yy.numpy(), predict(model, camera_shift(xx, seed=s))) for s in shift_seeds]
        out["shift"] = {k: float(np.mean([m[k] for m in ms])) for k in ("precision", "recall", "f1")}
    return out


def finalize_swa(swa, x, tr_idx, cfg, seed=0):
    model = CITENet(num_classes=N_CLASSES)
    model.load_state_dict(swa, strict=True)
    recalibrate_bn(model, x[tr_idx], batches=cfg.get("bn_recalib", 20), seed=seed)
    return {k: v.clone() for k, v in model.state_dict().items()}


def eval_state_full(state, x, y, idx, cfg):
    return eval_state(state, x, y, idx, shift_seeds=(101, 102))


def cross_validate(cfg, folds=5, seeds=(0,), log=True):
    x, y, rows = load_split(TRAIN_CSV, TRAIN_DIR)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    runs = []
    for seed in seeds:
        for fi, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y.numpy())):
            run_cfg = {**DEFAULT_CFG, **cfg, "seed": seed}
            prefix = f"seed{seed} fold{fi}" if log else ""
            model, hist, best, swa, elapsed = train_one(x, y, tr, va, run_cfg, log_prefix=prefix)
            val = eval_state_full(best["state"], x, y, va, run_cfg)
            val_metrics = val["clean"]
            swa_metrics = None
            if swa is not None:
                swa = finalize_swa(swa, x, tr, run_cfg, seed=seed)
                swa_metrics = eval_state_full(swa, x, y, va, run_cfg)["clean"]
            res = {
                "seed": seed, "fold": fi, "epoch": best["epoch"], "best_val_f1": val_metrics["f1"],
                "best_shift_f1": best["shift_f1"], "train_f1": hist["train_f1"][best["epoch"] - 1],
                "swa_val_f1": None if swa_metrics is None else swa_metrics["f1"],
                "elapsed_s": elapsed,
            }
            runs.append(res)
            if log:
                swa_txt = "n/a" if swa_metrics is None else f"{swa_metrics['f1']:.4f}"
                print(f"== seed{seed} fold{fi}: best ep {best['epoch']} val {val_metrics['f1']:.4f} "
                      f"shift {best['shift_f1']:.4f} swa {swa_txt} ({elapsed:.0f}s)", flush=True)
    return runs
