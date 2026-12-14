"""Segment mall customers with KMeans and silhouette-based model selection.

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
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_SEED, RESULTS_DIR
from .data import FEATURE_COLUMNS, build_features, load_raw

PLOT_DPI = 150


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Segment mall customers with KMeans.")
    parser.add_argument("--data", default=None, help="Optional raw dataset path.")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="Artifact directory.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-clusters", type=int, default=2)
    parser.add_argument("--max-clusters", type=int, default=10)
    return parser.parse_args(argv)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw(Path(args.data) if args.data else None)
    features = build_features(frame)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    candidates = []
    for k in range(args.min_clusters, args.max_clusters + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=args.seed).fit(scaled)
        candidates.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled, model.labels_)),
            }
        )
    scores = pd.DataFrame(candidates)

    best_row = scores.sort_values("silhouette", ascending=False).iloc[0]
    best_k = int(best_row["k"])
    final_model = KMeans(n_clusters=best_k, n_init=10, random_state=args.seed).fit(
        scaled
    )
    labels = final_model.labels_
    centers = pd.DataFrame(
        scaler.inverse_transform(final_model.cluster_centers_),
        columns=FEATURE_COLUMNS,
    )

    metrics = {
        "dataset": {
            "rows": int(len(frame)),
            "features": FEATURE_COLUMNS,
            "seed": int(args.seed),
        },
        "best_k": best_k,
        "best_silhouette": float(best_row["silhouette"]),
        "candidates": scores.round(4).to_dict(orient="records"),
        "cluster_sizes": {
            str(int(cluster)): int(count)
            for cluster, count in pd.Series(labels).value_counts().sort_index().items()
        },
        "cluster_centers": centers.round(2).to_dict(orient="records"),
    }

    bundle = {
        "scaler": scaler,
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
    }
    bundle_path = model_dir / "kmeans.joblib"
    joblib.dump(bundle, bundle_path)

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    segment_frame = frame.copy()
    segment_frame["cluster"] = labels
    segmentation_path = out_dir / "customer_segments.csv"
    segment_frame.to_csv(segmentation_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(scores["k"], scores["inertia"], marker="o", color="#3b6ea5")
    axes[0].set_title("Elbow curve")
    axes[0].set_xlabel("Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(scores["k"], scores["silhouette"], marker="o", color="#3b6ea5")
    axes[1].axvline(best_k, color="#c8553d", linestyle="--", label=f"best k = {best_k}")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("Clusters (k)")
    axes[1].set_ylabel("Silhouette")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "elbow_silhouette.png", dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    scatter = ax.scatter(
        features[FEATURE_COLUMNS[0]],
        features[FEATURE_COLUMNS[1]],
        c=labels,
        cmap="viridis",
        s=35,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.scatter(
        centers[FEATURE_COLUMNS[0]],
        centers[FEATURE_COLUMNS[1]],
        marker="X",
        s=180,
        color="#c8553d",
        edgecolor="black",
        linewidth=0.6,
        label="centroids",
    )
    ax.set_xlabel(FEATURE_COLUMNS[0])
    ax.set_ylabel(FEATURE_COLUMNS[1])
    ax.set_title(f"Customer segments (k = {best_k})")
    fig.colorbar(scatter, ax=ax, label="cluster")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "cluster_scatter.png", dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"Rows: {len(frame):,}")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest k: {best_k} | silhouette {best_row['silhouette']:.4f}")
    print(
        "Cluster sizes: "
        + ", ".join(f"{cluster}={count}" for cluster, count in metrics["cluster_sizes"].items())
    )
    print("\nCluster centers (original scale):")
    print(centers.round(2).to_string(index=False))
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, segmentation_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
