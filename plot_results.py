from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path("results")


def load_results() -> Dict[str, Any]:
    data = np.load(RESULTS_DIR / "baseline_results.npy", allow_pickle=True).item()
    return data["summary"]


def plot_fig7_style(summary: Dict[str, Any]) -> None:
    model_names = list(summary.keys())
    metrics = ["accuracy_mean", "precision_macro_mean", "recall_macro_mean", "f1_macro_mean"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-measure"]

    num_metrics = len(metrics)
    x = np.arange(len(model_names))
    width = 0.2

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i, (metric_key, metric_label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[i]
        values = [summary[m][metric_key] * 100.0 for m in model_names]
        ax.bar(x, values, width, color="tab:blue")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha="right")
        ax.set_ylabel("%")
        ax.set_title(metric_label)
        ax.set_ylim(0, 100)

    plt.tight_layout()
    out_path = RESULTS_DIR / "results.png"
    fig.savefig(out_path, dpi=300)
    print(f"Saved bar-chart figure to: {out_path}")


def main() -> None:
    summary = load_results()
    plot_fig7_style(summary)


if __name__ == "__main__":
    main()

