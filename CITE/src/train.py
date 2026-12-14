import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(8)

from training import (
    CITENet, DEFAULT_CFG, N_CLASSES, PRETRAINED, TRAIN_CSV, TRAIN_DIR, augment,
    class_weights, load_split, macro_metrics, predict, recalibrate_bn,
)
from citenet import load_pretrained

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "training"
RUNS.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--swa-last", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--out", type=str, default=str(ROOT / "CITE_model.pt"))
    ap.add_argument("--tag", type=str, default="final")
    args = ap.parse_args()

    cfg = {**DEFAULT_CFG, "epochs": args.epochs, "seed": args.seed,
           "swa_last": args.swa_last, "dropout": args.dropout, "patience": 0}
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    x, y, _ = load_split(TRAIN_CSV, TRAIN_DIR)
    model = load_pretrained(str(PRETRAINED), num_classes=N_CLASSES, dropout=cfg["dropout"])

    backbone = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    head = list(model.classifier.parameters())
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": cfg["lr_backbone"]}, {"params": head, "lr": cfg["lr_head"]}],
        weight_decay=cfg["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-5)
    crit = nn.CrossEntropyLoss(
        weight=class_weights(y, cfg["class_weight_power"]),
        label_smoothing=cfg["label_smoothing"],
    )

    hist = {"epoch": [], "loss": [], "train_f1": []}
    swa_states = []
    n = len(y)
    start = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n)
        total, seen = 0.0, 0
        for i in range(0, n, cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            xb = augment(x[b], cfg)
            loss = crit(model(xb), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
            seen += len(b)
        sched.step()
        f_tr = macro_metrics(y.numpy(), predict(model, x))["f1"]
        hist["epoch"].append(ep + 1)
        hist["loss"].append(total / seen)
        hist["train_f1"].append(f_tr)
        print(f"{args.tag} ep {ep + 1:2d}: loss {total / seen:.4f} train F1 {f_tr:.4f} "
              f"lr {opt.param_groups[0]['lr']:.1e}", flush=True)
        if ep >= cfg["epochs"] - cfg["swa_last"]:
            swa_states.append({k: v.clone() for k, v in model.state_dict().items()})

    last_state = {k: v.clone() for k, v in model.state_dict().items()}
    result = {"tag": args.tag, "seed": args.seed, "epochs": cfg["epochs"],
              "swa_last": cfg["swa_last"], "history": hist,
              "elapsed_s": time.time() - start,
              "final_train_f1": hist["train_f1"][-1]}
    torch.save(last_state, RUNS / f"{args.tag}_last.pt")

    if len(swa_states) >= 2:
        avg = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in swa_states[0].items()}
        for st in swa_states:
            for k, v in st.items():
                avg[k] += v.float() / len(swa_states)
        for k in avg:
            if swa_states[0][k].dtype in (torch.int64, torch.int32):
                avg[k] = swa_states[0][k].clone()
        model.load_state_dict(avg, strict=True)
        recalibrate_bn(model, x, batches=40, seed=args.seed)
        swa_state = {k: v.clone() for k, v in model.state_dict().items()}
        torch.save(swa_state, args.out)
        torch.save(swa_state, RUNS / f"{args.tag}_swa.pt")
        result["swa_train_f1"] = macro_metrics(y.numpy(), predict(model, x))["f1"]
    else:
        swa_state = None
        torch.save(last_state, args.out)

    with open(RUNS / f"{args.tag}_history.json", "w") as fh:
        json.dump(result, fh, indent=2)
    model.load_state_dict(swa_state if swa_state is not None else last_state, strict=True)
    print(f"done in {result['elapsed_s']:.0f}s; final weights -> {args.out}", flush=True)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
