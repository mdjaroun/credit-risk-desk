"""Metrics and figures for a probability-of-default model."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from . import config, scoring, theme  # noqa: E402


def ks_statistic(y_true, p) -> float:
    fpr, tpr, _ = roc_curve(y_true, p)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y_true, p, bins: int = 10) -> float:
    """Mean absolute gap between predicted and observed default rate, equal-frequency bins."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    g = df.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / g["n"].sum())


def ranking_metrics(y_true, p) -> dict[str, float]:
    auc = roc_auc_score(y_true, p)
    return {
        "roc_auc": float(auc), "gini": float(2 * auc - 1), "ks": ks_statistic(y_true, p),
        "pr_auc": float(average_precision_score(y_true, p)), "brier": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, np.clip(p, 1e-6, 1 - 1e-6))),
        "ece": expected_calibration_error(y_true, p),
    }


def threshold_metrics(y_true, p, threshold: float) -> dict[str, float]:
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)), "f1": float(f1_score(y_true, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_f1_threshold(y_true, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[int(np.argmax([f1_score(y_true, (p >= t).astype(int)) for t in grid]))])


# ----------------------------------------------------------------------------- figures
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves: dict[str, tuple], path) -> None:
    theme.apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for (name, (y, p)), color in zip(curves.items(), theme.MODEL_PALETTE):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=theme.MUTED, lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    _save(fig, path)


def plot_confusion(y, p, threshold: float, path, title: str) -> None:
    theme.apply_matplotlib_style()
    m = threshold_metrics(y, p, threshold)
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap=theme.SEQUENTIAL)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.55 else theme.TEXT)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Predicted good", "Predicted default"],
           yticklabels=["Actual good", "Actual default"], title=title)
    _save(fig, path)


def plot_calibration(series: dict[str, tuple], path, bins: int = 10) -> None:
    theme.apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", color=theme.MUTED, lw=1, label="Perfect")
    for (name, (y, p)), color in zip(series.items(), [theme.SKY, theme.PRIMARY]):
        df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
        df["b"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
        g = df.groupby("b").mean()
        ax.plot(g["p"], g["y"], marker="o", color=color, lw=2, label=name)
    ax.set(xlabel="Predicted probability of default", ylabel="Observed default rate", title="Calibration (test set)")
    ax.legend(frameon=False, fontsize=8.5)
    _save(fig, path)


def plot_ks(y, p, path) -> None:
    theme.apply_matplotlib_style()
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    ys = y[order]
    cum_bad = np.cumsum(ys) / ys.sum()
    cum_good = np.cumsum(1 - ys) / (1 - ys).sum()
    x = np.arange(1, len(p) + 1) / len(p)
    k = int(np.argmax(np.abs(cum_bad - cum_good)))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(x, cum_good, color=theme.GOOD, lw=2, label="Good customers")
    ax.plot(x, cum_bad, color=theme.BAD, lw=2, label="Defaulters")
    ax.vlines(x[k], cum_bad[k], cum_good[k], color=theme.NAVY, lw=2)
    ax.annotate(f"KS = {abs(cum_bad[k] - cum_good[k]):.3f}", (x[k], (cum_bad[k] + cum_good[k]) / 2),
                xytext=(10, 0), textcoords="offset points", color=theme.NAVY, fontweight="bold")
    ax.set(xlabel="Share of customers, lowest risk first", ylabel="Cumulative share", title="KS separation (test set)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    _save(fig, path)


def plot_score_distribution(y, score, path) -> None:
    theme.apply_matplotlib_style()
    y, score = np.asarray(y), np.asarray(score)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bins = np.linspace(config.SCORE_MIN, config.SCORE_MAX, 40)
    ax.hist(score[y == 0], bins=bins, color=theme.GOOD, alpha=0.75, label="Paid", density=True)
    ax.hist(score[y == 1], bins=bins, color=theme.BAD, alpha=0.75, label="Defaulted", density=True)
    cuts = scoring.policy_thresholds_in_score()
    for v in (cuts["decline_below_score"], cuts["approve_from_score"]):
        ax.axvline(v, color=theme.NAVY, ls="--", lw=1)
    ax.set(xlabel="Score", ylabel="Density", title="Score distribution by outcome (test set)")
    ax.legend(frameon=False)
    _save(fig, path)


def plot_policy(report: pd.DataFrame, path) -> None:
    theme.apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    colors = [theme.ACTION_COLORS[a] for a in report["action"]]
    labels = [config.ACTION_LABELS[a] for a in report["action"]]
    ax.bar(labels, report["default_rate"] * 100, color=colors)
    for i, (r, n) in enumerate(zip(report["default_rate"], report["customers"])):
        ax.text(i, r * 100 + 1, f"{r:.1%}\n({n:,} clients)", ha="center", fontsize=9)
    ax.set(ylabel="Observed default rate (%)", ylim=(0, max(report["default_rate"]) * 100 * 1.3),
           title="Observed default rate by policy action (test set)")
    _save(fig, path)


def plot_importance(imp: pd.DataFrame, path) -> None:
    theme.apply_matplotlib_style()
    d = imp.sort_values("auc_drop")
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(d) + 1.2))
    ax.barh(d["feature"], d["auc_drop"], xerr=d["std"], color=theme.PRIMARY, ecolor=theme.MUTED)
    ax.set(xlabel="Drop in ROC-AUC when the group is shuffled", title="Permutation importance (test set)")
    _save(fig, path)


def plot_fairness(tables: dict[str, pd.DataFrame], path) -> None:
    theme.apply_matplotlib_style()
    fig, axes = plt.subplots(1, len(tables), figsize=(3.4 * len(tables), 3.6), sharey=True)
    for ax, (name, t) in zip(np.atleast_1d(axes), tables.items()):
        x = np.arange(len(t))
        ax.bar(x - 0.2, t["default_rate"] * 100, 0.4, color=theme.SKY, label="Observed default rate")
        ax.bar(x + 0.2, t["decline_rate"] * 100, 0.4, color=theme.PRIMARY, label="Declined by policy")
        ax.set_xticks(x, t["group"], rotation=25, ha="right", fontsize=8)
        ax.set_title(name)
    np.atleast_1d(axes)[0].set_ylabel("%")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7.5)
    _save(fig, path)
