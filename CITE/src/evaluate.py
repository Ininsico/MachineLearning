"""Evaluate the submitted model (and optional candidate checkpoints) on train + held-out test."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from citenet import CITENet, CLASSES
from paths import MODEL, RESULTS, TEST_CSV, TEST_DIR, TRAIN_CSV, TRAIN_DIR
from training import load_split, predict

torch.set_num_threads(8)
RESULTS.mkdir(exist_ok=True)
FIGURES = RESULTS / "figures"
FIGURES.mkdir(exist_ok=True)


def load_model(path):
    model = CITENet(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model


def score(path, xtr, ytr, xte, yte):
    model = load_model(path)
    pte = predict(model, xte)
    ptr = predict(model, xtr)
    report = classification_report(
        yte.numpy(), pte, target_names=CLASSES, output_dict=True, zero_division=0
    )
    result = {
        "checkpoint": Path(path).name,
        "test": {
            "precision": report["macro avg"]["precision"],
            "recall": report["macro avg"]["recall"],
            "f1": report["macro avg"]["f1-score"],
            "accuracy": report["accuracy"],
        },
        "per_class": {
            c: {
                "precision": report[c]["precision"],
                "recall": report[c]["recall"],
                "f1": report[c]["f1-score"],
                "support": int(report[c]["support"]),
            }
            for c in CLASSES
        },
        "train_f1": f1_score(ytr.numpy(), ptr, average="macro"),
        "confusion": confusion_matrix(yte.numpy(), pte).tolist(),
    }
    result["test_score"] = (
        result["test"]["precision"] + result["test"]["recall"] + result["test"]["f1"]
    ) / 3
    result["gap"] = result["train_f1"] - result["test"]["f1"]
    result["penalty"] = 0.5 * max(0.0, result["gap"] - 0.03)
    result["final"] = result["test_score"] - result["penalty"]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--compare-dir", default=str(RESULTS / "candidates"),
                    help="directory with starter_baseline.pt, split_best.pt, all_data_last.pt")
    args = ap.parse_args()

    xtr, ytr, _ = load_split(TRAIN_CSV, TRAIN_DIR)
    xte, yte, _ = load_split(TEST_CSV, TEST_DIR)

    final = score(args.model, xtr, ytr, xte, yte)
    comparison = {"all_data_swa": final}
    mapping = {
        "starter_baseline": "starter_baseline.pt",
        "split_best_80_20": "split_best.pt",
        "all_data_last": "all_data_last.pt",
    }
    compare_dir = Path(args.compare_dir)
    for name, filename in mapping.items():
        path = compare_dir / filename
        if path.exists():
            print("scoring", name, flush=True)
            comparison[name] = score(path, xtr, ytr, xte, yte)
    comparison = dict(sorted(comparison.items(), key=lambda kv: kv[1]["final"], reverse=True))

    metrics = {
        "model": {
            "name": "CITE_model.pt",
            "architecture": "CITENet(num_classes=6), provided architecture unchanged",
            "training": ("all 540 supplied images, 22 epochs, camera-robust augmentation, "
                         "class-weighted loss, cosine schedule, SWA over the last 5 epochs"),
            "selection": ("recipe and epoch count fixed on the starter 80/20 split; "
                          "early stopping used camera-shifted validation"),
        },
        "test": final["test"],
        "train_f1": final["train_f1"],
        "gap": final["gap"],
        "penalty": final["penalty"],
        "test_score": final["test_score"],
        "final": final["final"],
        "per_class": final["per_class"],
        "confusion": final["confusion"],
        "comparison": comparison,
    }

    baseline_path = RESULTS / "baseline_split.json"
    final_split_path = RESULTS / "final_split.json"
    if baseline_path.exists() and final_split_path.exists():
        baseline = json.loads(baseline_path.read_text())
        split = json.loads(final_split_path.read_text())
        metrics["split"] = {
            "baseline": {
                "best_epoch": baseline["best_epoch"],
                "train_f1": baseline["train_f1_at_best"],
                "val_f1": baseline["best_clean"]["f1"],
                "gap": baseline["train_f1_at_best"] - baseline["best_clean"]["f1"],
            },
            "final_recipe": {
                "best_epoch": split["best_epoch"],
                "train_f1": split["train_f1_at_best"],
                "val_f1": split["best_clean"]["f1"],
                "shift_val_f1": split["best_shift"]["f1"],
                "gap": split["train_f1_at_best"] - split["best_clean"]["f1"],
                "swa_val_f1": split["swa_clean"]["f1"],
                "swa_shift_f1": split["swa_shift"]["f1"],
            },
        }

    audit_path = RESULTS / "audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        metrics["audit"] = {
            "exact_duplicates": len(audit["exact_file_hash_overlap"]),
            "perceptual_max_cosine": audit["perceptual_similarity"]["max"],
            "pairs_over_0.99": audit["perceptual_similarity"]["pairs_over_0.99"],
            "split_overlap": audit["split"]["overlap"],
            "train_n": audit["split"]["train_n"],
            "val_n": audit["split"]["val_n"],
        }

    cv_path = RESULTS / "cv" / "cv_summary.json"
    if cv_path.exists():
        metrics["cv"] = json.loads(cv_path.read_text())

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    cm = np.asarray(final["confusion"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(6), CLASSES, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(6), CLASSES, fontsize=8)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Final model · held-out test (900 images)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix_test.png", dpi=180)

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    vals = [final["per_class"][c]["f1"] for c in CLASSES]
    ax.bar(CLASSES, vals, color="#3f9d63")
    ax.set_ylim(0.8, 1.005)
    ax.set_ylabel("F1")
    ax.set_title("Final model · per-class F1 on held-out test")
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "per_class_f1.png", dpi=180)

    with open(RESULTS / "comparison.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["model", "train_f1", "test_precision", "test_recall", "test_f1",
                         "gap", "penalty", "test_score", "final"])
        for name, r in comparison.items():
            writer.writerow([name, r["train_f1"], r["test"]["precision"], r["test"]["recall"],
                             r["test"]["f1"], r["gap"], r["penalty"], r["test_score"], r["final"]])

    print(json.dumps({k: metrics[k] for k in
                      ("test", "train_f1", "gap", "penalty", "test_score", "final")}, indent=2))
    print("wrote", RESULTS / "metrics.json")


if __name__ == "__main__":
    main()
