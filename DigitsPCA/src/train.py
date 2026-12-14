"""Analyse PCA on the digits dataset and benchmark it downstream.

Run from the project directory:

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_SEED, RESULTS_DIR, VARIANCE_TARGET
from .data import FEATURE_COLUMNS, build_features, get_target, load_raw

PLOT_DPI = 150


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="PCA analysis of handwritten digits.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--variance", type=float, default=VARIANCE_TARGET)
    parser.add_argument("--out", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


def make_classifier_pipeline(n_components=None, seed=42):
    steps = [("scaler", StandardScaler())]
    if n_components is not None:
        steps.append(
            (
                "pca",
                PCA(n_components=n_components, random_state=seed),
            )
        )
    steps.append(("model", LogisticRegression(max_iter=2000)))
    return Pipeline(steps)


def plot_scree(cumulative, n_components, target, path):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(range(1, len(cumulative) + 1), cumulative, color="#3b6ea5")
    ax.axhline(target, color="#c8553d", linestyle="--", label=f"target {target:.0%}")
    ax.axvline(
        n_components,
        color="#e0a33e",
        linestyle=":",
        label=f"{n_components} components",
    )
    ax.set_xlabel("Principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA scree curve")
    ax.legend()
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_projection(projection, target, path):
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    scatter = ax.scatter(
        projection[:, 0],
        projection[:, 1],
        c=target,
        cmap="tab10",
        s=22,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.3,
    )
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("Digits projected onto the first two PCs")
    fig.colorbar(scatter, ax=ax, label="digit")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_reconstruction(reconstruction, path):
    components = [row["components"] for row in reconstruction]
    errors = [row["mse"] for row in reconstruction]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(components, errors, marker="o", color="#3b6ea5")
    ax.set_xlabel("Principal components retained")
    ax.set_ylabel("Reconstruction MSE (standardised space)")
    ax.set_title("Reconstruction error vs components")
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw()
    features = build_features(frame)
    target = get_target(frame)
    print(f"Rows: {len(frame):,} | raw features: {features.shape[1]}")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    pca = PCA(n_components=args.variance, random_state=args.seed)
    pca.fit(scaled)
    n_components = int(pca.n_components_)
    variance_explained = float(pca.explained_variance_ratio_.sum())

    reconstruction = []
    for components in (2, 5, 10, 20, 40, 64):
        model = PCA(n_components=components, random_state=args.seed).fit(scaled)
        reconstructed = model.inverse_transform(model.transform(scaled))
        reconstruction.append(
            {
                "components": components,
                "mse": float(np.mean((scaled - reconstructed) ** 2)),
                "variance": float(model.explained_variance_ratio_.sum()),
            }
        )

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    raw_accuracy = float(
        np.mean(
            cross_val_score(
                make_classifier_pipeline(None, args.seed),
                features,
                target,
                cv=splitter,
                n_jobs=-1,
            )
        )
    )
    pca_accuracy = float(
        np.mean(
            cross_val_score(
                make_classifier_pipeline(args.variance, args.seed),
                features,
                target,
                cv=splitter,
                n_jobs=-1,
            )
        )
    )
    pca2_accuracy = float(
        np.mean(
            cross_val_score(
                make_classifier_pipeline(2, args.seed),
                features,
                target,
                cv=splitter,
                n_jobs=-1,
            )
        )
    )

    final_pipeline = make_classifier_pipeline(args.variance, args.seed)
    final_pipeline.fit(features, target)
    bundle = {
        "pipeline": final_pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "variance_target": args.variance,
        "components": n_components,
    }
    bundle_path = model_dir / "pca_pipeline.joblib"
    joblib.dump(bundle, bundle_path)

    full_pca = PCA(random_state=args.seed).fit(scaled)
    cumulative = np.cumsum(full_pca.explained_variance_ratio_)
    projection_model = PCA(n_components=2, random_state=args.seed)
    projection = projection_model.fit_transform(scaled)
    projection_frame = pd.DataFrame(
        {
            "digit": target.to_numpy(),
            "pc1": projection[:, 0],
            "pc2": projection[:, 1],
        }
    )
    projection_path = out_dir / "projection_2d.csv"
    projection_frame.to_csv(projection_path, index=False)

    metrics = {
        "dataset": {
            "rows": int(len(frame)),
            "raw_features": int(features.shape[1]),
            "seed": int(args.seed),
        },
        "pca": {
            "variance_target": float(args.variance),
            "components_for_target": n_components,
            "variance_explained": variance_explained,
            "total_components": int(features.shape[1]),
        },
        "reconstruction": reconstruction,
        "cv_accuracy": {
            "raw_pixels": raw_accuracy,
            f"pca_{n_components}": pca_accuracy,
            "pca_2": pca2_accuracy,
        },
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_scree(cumulative, n_components, args.variance, figure_dir / "scree_curve.png")
    plot_projection(projection, target.to_numpy(), figure_dir / "projection_2d.png")
    plot_reconstruction(reconstruction, figure_dir / "reconstruction_error.png")

    print(
        f"PCA {args.variance:.0%} variance: {n_components} components "
        f"({variance_explained:.1%} explained)"
    )
    print(
        "Downstream logistic regression accuracy: "
        f"raw {raw_accuracy:.4f} | "
        f"PCA({n_components}) {pca_accuracy:.4f} | "
        f"PCA(2) {pca2_accuracy:.4f}"
    )
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, projection_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
