from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures" / "dca"
os.environ.setdefault("MPLCONFIGDIR", str(FIGURE_DIR / ".matplotlib"))

import matplotlib.pyplot as plt


PREDICTION_FILE = RESULTS_DIR / "tabpfn_validation_predictions.csv"


def net_benefit(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    n = len(y_true)
    prevalence = float(np.mean(y_true == 1))
    rows = []
    for threshold in thresholds:
        predicted_positive = y_prob >= threshold
        tp = int(np.sum(predicted_positive & (y_true == 1)))
        fp = int(np.sum(predicted_positive & (y_true == 0)))
        weight = threshold / (1 - threshold)
        rows.append(
            {
                "threshold_probability": threshold,
                "tabpfn_net_benefit": tp / n - fp / n * weight,
                "treat_all_net_benefit": prevalence - (1 - prevalence) * weight,
                "treat_none_net_benefit": 0.0,
                "true_positive": tp,
                "false_positive": fp,
                "predicted_positive": int(np.sum(predicted_positive)),
            }
        )
    return pd.DataFrame(rows)


def summarize_useful_range(dca: pd.DataFrame) -> pd.DataFrame:
    useful = dca[
        (dca["tabpfn_net_benefit"] > dca["treat_all_net_benefit"])
        & (dca["tabpfn_net_benefit"] > dca["treat_none_net_benefit"])
    ].copy()
    if useful.empty:
        return pd.DataFrame([{"threshold_min": np.nan, "threshold_max": np.nan, "n_thresholds": 0}])

    thresholds = useful["threshold_probability"].to_numpy()
    step = np.median(np.diff(dca["threshold_probability"].to_numpy()))
    runs = []
    start = prev = thresholds[0]
    count = 1
    for threshold in thresholds[1:]:
        if threshold - prev <= step * 1.5:
            prev = threshold
            count += 1
        else:
            runs.append((start, prev, count))
            start = prev = threshold
            count = 1
    runs.append((start, prev, count))
    return pd.DataFrame(
        [{"threshold_min": start, "threshold_max": end, "n_thresholds": count} for start, end, count in runs]
    )


def plot_dca(dca: pd.DataFrame, out_prefix: Path, x_min: float, x_max: float) -> None:
    plot_df = dca[
        (dca["threshold_probability"] >= x_min)
        & (dca["threshold_probability"] <= x_max)
    ].copy()

    fig, ax = plt.subplots(figsize=(7.0, 5.6), dpi=300)
    ax.plot(plot_df["threshold_probability"], plot_df["tabpfn_net_benefit"], color="#1f77b4", linewidth=2.4, label="TabPFN model")
    ax.plot(plot_df["threshold_probability"], plot_df["treat_all_net_benefit"], color="#d97706", linestyle="--", linewidth=1.8, label="Treat all")
    ax.axhline(0, color="#4b5563", linestyle=":", linewidth=1.8, label="Treat none")

    y_min = min(plot_df["tabpfn_net_benefit"].min(), plot_df["treat_all_net_benefit"].min(), -0.02)
    y_max = max(plot_df["tabpfn_net_benefit"].max(), plot_df["treat_all_net_benefit"].max(), 0.02)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(max(y_min - 0.03, -0.25), y_max + 0.04)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision Curve Analysis of the TabPFN Model", fontsize=13, pad=10)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(PREDICTION_FILE)
    y_true = pred["y_true"].to_numpy(dtype=int)
    y_prob = pred["y_prob"].to_numpy(dtype=float)

    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    dca = net_benefit(y_true, y_prob, thresholds)
    ranges = summarize_useful_range(dca)

    dca.to_csv(RESULTS_DIR / "tabpfn_dca_net_benefit.csv", index=False)
    ranges.to_csv(RESULTS_DIR / "tabpfn_dca_useful_threshold_ranges.csv", index=False)
    plot_dca(dca, FIGURE_DIR / "tabpfn_dca_reviewer", 0.05, 0.95)
    plot_dca(dca, FIGURE_DIR / "tabpfn_dca_reviewer_threshold_010_080", 0.10, 0.80)

    print(f"Validation samples: {len(y_true)}")
    print(f"Events: {int(np.sum(y_true == 1))}, non-events: {int(np.sum(y_true == 0))}")
    print(ranges.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
