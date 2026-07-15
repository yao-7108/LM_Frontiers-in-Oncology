from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures" / "calibration"
os.environ.setdefault("MPLCONFIGDIR", str(FIGURE_DIR / ".matplotlib"))

import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


PREDICTION_FILE = RESULTS_DIR / "tabpfn_validation_predictions.csv"
CALIBRATION_N_BINS = 3


def logistic_recalibration(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    z = logit(p)
    y = np.asarray(y_true, dtype=float)

    def nll_intercept_slope(params: np.ndarray) -> float:
        intercept, slope = params
        q = expit(intercept + slope * z)
        return -np.sum(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))

    def nll_citl(params: np.ndarray) -> float:
        q = expit(params[0] + z)
        return -np.sum(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))

    full = minimize(nll_intercept_slope, x0=np.array([0.0, 1.0]), method="BFGS")
    citl = minimize(nll_citl, x0=np.array([0.0]), method="BFGS")
    return {
        "calibration_intercept": float(full.x[0]),
        "calibration_slope": float(full.x[1]),
        "calibration_in_the_large": float(citl.x[0]),
    }


def calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int) -> pd.DataFrame:
    observed, predicted = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    bin_ids = pd.qcut(y_prob, q=n_bins, duplicates="drop")
    counts = pd.Series(bin_ids).value_counts(sort=False).to_numpy()
    return pd.DataFrame(
        {
            "mean_predicted_probability": predicted,
            "observed_event_rate": observed,
            "n": counts[: len(predicted)],
        }
    )


def plot_calibration(bin_df: pd.DataFrame, metrics: pd.Series, out_prefix: Path) -> None:
    x = bin_df["mean_predicted_probability"].to_numpy()
    y = bin_df["observed_event_rate"].to_numpy()
    sizes = 45 + bin_df["n"].to_numpy() * 18

    fig, ax = plt.subplots(figsize=(6.5, 6.2), dpi=300)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.4, color="#4b5563", label="Ideal")

    if len(x) >= 3:
        order = np.argsort(x)
        x_sorted = x[order]
        y_sorted = y[order]
        w_sorted = bin_df["n"].to_numpy()[order]
        iso = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds="clip")
        y_iso = iso.fit_transform(x_sorted, y_sorted, sample_weight=w_sorted)
        x_smooth = np.linspace(x_sorted.min(), x_sorted.max(), 200)
        y_smooth = np.clip(PchipInterpolator(x_sorted, y_iso)(x_smooth), 0, 1)
        ax.plot(x_smooth, y_smooth, color="#1f77b4", linewidth=2.2, label="TabPFN calibration")

    ax.scatter(
        x,
        y,
        s=sizes,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label="Quantile bins",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title("Calibration Curve of the TabPFN Model", fontsize=13, pad=10)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.04,
        0.06,
        (
            f"Brier score = {metrics['Brier score']:.3f}\n"
            f"Intercept = {metrics['Calibration intercept']:.3f}\n"
            f"Slope = {metrics['Calibration slope']:.3f}"
        ),
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.9},
    )
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(PREDICTION_FILE)
    y_true = pred["y_true"].to_numpy(dtype=int)
    y_prob = pred["y_prob"].to_numpy(dtype=float)

    recal = logistic_recalibration(y_true, y_prob)
    metrics = pd.Series(
        {
            "n_test": len(y_true),
            "n_event": int(np.sum(y_true == 1)),
            "n_nonevent": int(np.sum(y_true == 0)),
            "Brier score": brier_score_loss(y_true, y_prob),
            "AUC": roc_auc_score(y_true, y_prob),
            "Calibration intercept": recal["calibration_intercept"],
            "Calibration slope": recal["calibration_slope"],
            "Calibration-in-the-large": recal["calibration_in_the_large"],
        }
    )
    metrics.to_csv(RESULTS_DIR / "tabpfn_calibration_metrics.csv")

    bin_df = calibration_bins(y_true, y_prob, CALIBRATION_N_BINS)
    bin_df.to_csv(RESULTS_DIR / "tabpfn_calibration_bins.csv", index=False)
    plot_calibration(bin_df, metrics, FIGURE_DIR / "tabpfn_calibration_reviewer")
    print(metrics.round(4).to_string())


if __name__ == "__main__":
    main()
