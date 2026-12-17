"""Compare cluster shapes and evaluate cluster assignments with silhouette score.

Run from the repository root:
    python src/ml_core/clustering/day_48/cluster_evaluation.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def evaluate_labels(X: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return (silhouette, clustered-point coverage).

    DBSCAN labels noise as -1. We report its coverage separately and calculate
    silhouette only on assigned points. Always interpret these values together:
    excluding noise can make a poor DBSCAN result look deceptively strong.
    """
    labels = np.asarray(labels)
    assigned = labels != -1
    assigned_labels = labels[assigned]
    coverage = float(np.mean(assigned))

    if assigned.sum() < 2 or np.unique(assigned_labels).size < 2:
        return float("nan"), coverage

    score = float(silhouette_score(X[assigned], assigned_labels))
    return score, coverage


def build_examples() -> dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Create two deterministic datasets and predictions from two algorithms."""
    blobs, _ = make_blobs(
        n_samples=360,
        centers=3,
        cluster_std=0.65,
        random_state=42,
    )
    moons, _ = make_moons(n_samples=360, noise=0.07, random_state=42)

    examples = {}
    for name, X, n_clusters, eps in (
        ("Blobs", blobs, 3, 0.22),
        ("Two moons", moons, 2, 0.24),
    ):
        X = StandardScaler().fit_transform(X)
        kmeans_labels = KMeans(
            n_clusters=n_clusters,
            n_init=10,
            random_state=42,
        ).fit_predict(X)
        dbscan_labels = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
        examples[name] = (X, {"K-Means": kmeans_labels, "DBSCAN": dbscan_labels})
    return examples


def main() -> None:
    examples = build_examples()
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    for row, (dataset_name, (X, predictions)) in enumerate(examples.items()):
        for column, (algorithm, labels) in enumerate(predictions.items()):
            score, coverage = evaluate_labels(X, labels)
            ax = axes[row, column]
            ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=18, alpha=0.85)
            score_text = "undefined" if np.isnan(score) else f"{score:.3f}"
            ax.set_title(
                f"{dataset_name} · {algorithm}\n"
                f"silhouette={score_text} · assigned={coverage:.0%}"
            )
            ax.set_xlabel("Scaled feature 1")
            ax.set_ylabel("Scaled feature 2")

            print(
                f"{dataset_name:10} | {algorithm:7} | "
                f"silhouette={score_text:>9} | assigned={coverage:.1%} | "
                f"clusters={len(set(labels) - {-1})} | noise={(labels == -1).sum()}"
            )

    figure.suptitle("A clustering score needs the data shape and noise context", fontsize=14)
    output_path = Path(__file__).with_name("cluster_evaluation.png")
    figure.savefig(output_path, dpi=160)
    print(f"\nSaved visual comparison to: {output_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
