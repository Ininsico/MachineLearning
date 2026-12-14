"""5-fold stratified cross-validation of the final recipe.

Reports out-of-fold macro precision/recall/F1, the train-validation gap, per-fold
camera-shifted validation, and a per-fold check on the judge-kit test set.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(8)

from training import (
    DEFAULT_CFG, TEST_CSV, TEST_DIR, TRAIN_CSV, TRAIN_DIR, eval_state, finalize_swa,
    load_split, macro_metrics, predict, train_one,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "cv"
RUNS.mkdir(parents=True, exist_ok=True)


def mean_std(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--tag", default="cv")
    ap.add_argument("--fold-index", type=int, default=None,
                    help="run only this 0-based fold (resumable)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = {**DEFAULT_CFG, "epochs": args.epochs, "patience": 8, "select": "shift"}
    x, y, _ = load_split(TRAIN_CSV, TRAIN_DIR)
    xte, yte, _ = load_split(TEST_CSV, TEST_DIR)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
    splits = list(skf.split(np.zeros(len(y)), y.numpy()))
    offset = 0
    if args.fold_index is not None:
        splits = [splits[args.fold_index]]
        offset = args.fold_index

    all_true, all_pred = [], []
    folds = []
    start = time.time()
    for rel, (tr, va) in enumerate(splits):
        fi = offset + rel
        print(f"\n===== fold {fi + 1}/{args.folds} =====", flush=True)
        model, hist, best, swa, elapsed = train_one(
            x, y, tr, va, cfg, log_prefix=f"fold{fi}"
        )
        val = eval_state(best["state"], x, y, va, shift_seeds=(201, 202))
        train_m = eval_state(best["state"], x, y, tr)["clean"]
        test_m = eval_state(best["state"], xte, yte)["clean"]
        pv = predict(model, x[va])
        all_true.extend(y[va].tolist())
        all_pred.extend(pv.tolist())

        swa_row = None
        if swa is not None:
            swa_state = finalize_swa(swa, x, tr, cfg)
            swa_val = eval_state(swa_state, x, y, va, shift_seeds=(201, 202))
            swa_train = eval_state(swa_state, x, y, tr)["clean"]
            swa_test = eval_state(swa_state, xte, yte)["clean"]
            swa_row = {
                "train_f1": swa_train["f1"],
                "val_clean": swa_val["clean"],
                "val_shift": swa_val["shift"],
                "gap": swa_train["f1"] - swa_val["clean"]["f1"],
                "test": swa_test,
            }
            torch.save(swa_state, RUNS / f"{args.tag}_fold{fi}_swa.pt")

        row = {
            "fold": fi,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "best_epoch": best["epoch"],
            "train_f1": train_m["f1"],
            "val_clean": val["clean"],
            "val_shift": val["shift"],
            "gap": train_m["f1"] - val["clean"]["f1"],
            "test": test_m,
            "swa": swa_row,
            "confusion": confusion_matrix(y[va].numpy(), pv).tolist(),
            "val_indices": va.tolist(),
            "val_true": y[va].tolist(),
            "val_pred": pv.tolist(),
            "elapsed_s": elapsed,
        }
        folds.append(row)
        torch.save(best["state"], RUNS / f"{args.tag}_fold{fi}.pt")
        with open(RUNS / f"{args.tag}_fold{fi}_result.json", "w") as fh:
            json.dump(row, fh, indent=2)
        with open(RUNS / f"{args.tag}_partial.json", "w") as fh:
            json.dump({"folds": folds, "elapsed_s": time.time() - start}, fh, indent=2)
        print(f"fold {fi}: train {train_m['f1']:.4f} val {val['clean']['f1']:.4f} "
              f"shift {val['shift']['f1']:.4f} test {test_m['f1']:.4f} "
              f"gap {row['gap']:.4f} ({elapsed:.0f}s)", flush=True)

    if args.fold_index is not None:
        print(f"fold {args.fold_index} complete", flush=True)
        return

    oof = macro_metrics(np.asarray(all_true), np.asarray(all_pred))
    swa_folds = [r["swa"] for r in folds if r["swa"] is not None]
    summary = {
        "folds": folds,
        "oof": {
            "metrics": oof,
            "confusion": confusion_matrix(np.asarray(all_true), np.asarray(all_pred)).tolist(),
            "n": len(all_true),
        },
        "aggregate": {
            "train_f1": mean_std([r["train_f1"] for r in folds]),
            "val_clean_f1": mean_std([r["val_clean"]["f1"] for r in folds]),
            "val_shift_f1": mean_std([r["val_shift"]["f1"] for r in folds]),
            "test_f1": mean_std([r["test"]["f1"] for r in folds]),
            "test_precision": mean_std([r["test"]["precision"] for r in folds]),
            "test_recall": mean_std([r["test"]["recall"] for r in folds]),
            "gap": mean_std([r["gap"] for r in folds]),
        },
        "swa_aggregate": {
            "train_f1": mean_std([r["train_f1"] for r in swa_folds]),
            "val_clean_f1": mean_std([r["val_clean"]["f1"] for r in swa_folds]),
            "val_shift_f1": mean_std([r["val_shift"]["f1"] for r in swa_folds]),
            "test_f1": mean_std([r["test"]["f1"] for r in swa_folds]),
            "test_precision": mean_std([r["test"]["precision"] for r in swa_folds]),
            "test_recall": mean_std([r["test"]["recall"] for r in swa_folds]),
            "gap": mean_std([r["gap"] for r in swa_folds]),
        },
        "elapsed_s": time.time() - start,
    }
    with open(RUNS / f"{args.tag}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n===== summary: best-epoch checkpoints =====")
    print(json.dumps(summary["aggregate"], indent=2))
    print("===== summary: SWA checkpoints =====")
    print(json.dumps(summary["swa_aggregate"], indent=2))
    print("OOF:", json.dumps(oof, indent=2))
    print("confusion:", summary["oof"]["confusion"])
    print(f"total {summary['elapsed_s']:.0f}s -> {RUNS / (args.tag + '_summary.json')}")


if __name__ == "__main__":
    main()
