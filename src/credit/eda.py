"""Exploratory analysis: summary numbers (JSON) and figures."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from . import config, data, segments, theme  # noqa: E402


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def summary(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    y = clean[config.TARGET]
    seg = segments.add_bands(clean)
    num_tests = {}
    for col in ["LIMIT_BAL", "AGE"]:
        u = stats.mannwhitneyu(clean.loc[y == 1, col], clean.loc[y == 0, col])
        num_tests[col] = {"median_default": float(clean.loc[y == 1, col].median()),
                          "median_paid": float(clean.loc[y == 0, col].median()), "mannwhitney_p": float(u.pvalue)}
    chi = {}
    for col in ["Delay", "Education", "Sex", "Marriage"]:
        c2, p, _, _ = stats.chi2_contingency(pd.crosstab(seg[col], y))
        chi[col] = {"chi2": float(c2), "p": float(p)}
    corr = clean[config.PAY_STATUS + ["LIMIT_BAL", "AGE"] + config.BILL_AMT[:1] + config.PAY_AMT[:1]].corrwith(y)
    return {
        "rows": int(len(clean)), "columns": int(clean.shape[1]), "defaults": int(y.sum()),
        "default_rate": float(y.mean()), "missing_values": int(raw.isna().sum().sum()),
        "duplicate_ids": int(clean[config.ID_COLUMN].duplicated().sum()),
        "rows_identical_except_id": int(clean.drop(columns=config.ID_COLUMN).duplicated().sum()),
        "recoded_education": int((~raw["EDUCATION"].isin([1, 2, 3])).sum()),
        "recoded_marriage": int((~raw["MARRIAGE"].isin([1, 2])).sum()),
        "rows_with_negative_statement": int((clean[config.BILL_AMT] < 0).any(axis=1).sum()),
        "numeric_tests": num_tests, "chi_square": chi,
        "correlation_with_default": {k: float(v) for k, v in corr.items()},
        "default_rate_by": {c: segments.default_by_feature(seg, c).assign(default_rate=lambda d: d["default_rate"].round(4))
                            .to_dict("records") for c in segments.SEGMENT_FEATURES},
        "exposure": segments.exposure_summary(clean),
    }


def figures(clean: pd.DataFrame) -> None:
    theme.apply_matplotlib_style()
    seg = segments.add_bands(clean)
    overall = clean[config.TARGET].mean()

    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    counts = clean[config.TARGET].value_counts().sort_index()
    ax.bar(["Paid", "Defaulted"], counts.values, color=[theme.SKY, theme.PRIMARY])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 300, f"{v:,}\n({v / len(clean):.1%})", ha="center")
    ax.set(ylabel="Customers", title="Target distribution", ylim=(0, counts.max() * 1.18))
    _save(fig, "eda_target_balance.png")

    panels = [("Delay", "Repayment status, last month"), ("UtilBand", "Utilisation of the credit limit"),
              ("LimitBand", "Credit limit (NT$)"), ("Education", "Education")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (col, title) in zip(axes.ravel(), panels):
        t = segments.default_by_feature(seg, col)
        ax.barh(t["value"].astype(str), t["default_rate"] * 100, color=theme.PRIMARY)
        for i, (r, n) in enumerate(zip(t["default_rate"], t["customers"])):
            ax.text(r * 100 + 1, i, f"{r:.0%}  (n={n:,})", va="center", fontsize=8.5)
        ax.axvline(overall * 100, color=theme.NAVY, ls="--", lw=1)
        ax.set(title=title, xlim=(0, max(t["default_rate"]) * 100 * 1.45))
        ax.invert_yaxis()
    fig.supxlabel("Default rate next month (%). Dashed line = portfolio average", fontsize=9)
    _save(fig, "eda_default_by_segment.png")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = config.PAY_STATUS
    rate = [clean.groupby(c)[config.TARGET].mean().reindex([-1, 0, 1, 2, 3]).values for c in cols]
    for k, label in enumerate([-1, 0, 1, 2, 3]):
        ax.plot(range(1, 7), [r[k] * 100 for r in rate], marker="o", lw=2,
                color=[theme.SKY, theme.GOOD, theme.WARN, theme.BAD, theme.NAVY][k],
                label={-1: "Paid duly", 0: "Revolving", 1: "1 month late", 2: "2 months late", 3: "3 months late"}[label])
    ax.set(xlabel="Month (1 = last month, 6 = six months ago)", ylabel="Default rate next month (%)",
           title="Default rate by repayment status in each of the last six months")
    ax.legend(frameon=False, ncol=2, fontsize=8.5)
    _save(fig, "eda_pay_status_history.png")

    num = clean[config.PAY_STATUS + ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1", config.TARGET]]
    corr = num.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="PuOr_r", vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    ax.set_title("Spearman correlation")
    fig.colorbar(im, shrink=0.8)
    _save(fig, "eda_correlation.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, col, title in [(axes[0], "LIMIT_BAL", "Credit limit (NT$)"), (axes[1], "AGE", "Age")]:
        bins = np.linspace(clean[col].min(), np.percentile(clean[col], 99), 30)
        ax.hist(clean.loc[clean[config.TARGET] == 0, col], bins=bins, alpha=0.7, color=theme.SKY, density=True, label="Paid")
        ax.hist(clean.loc[clean[config.TARGET] == 1, col], bins=bins, alpha=0.7, color=theme.PRIMARY, density=True, label="Defaulted")
        ax.set(title=title)
    axes[0].legend(frameon=False)
    _save(fig, "eda_distributions.png")


def run() -> dict:
    raw = data.load_raw()
    clean = data.clean(raw)
    s = summary(raw, clean)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "eda_summary.json").write_text(json.dumps(s, indent=1, default=float))
    figures(clean)
    return s


if __name__ == "__main__":
    out = run()
    print(json.dumps({k: out[k] for k in ["rows", "defaults", "default_rate", "exposure"]}, indent=1))
