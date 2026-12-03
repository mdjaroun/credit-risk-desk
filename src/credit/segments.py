"""Segment analysis: plain counts of defaults on the real portfolio (no modelling)."""

from __future__ import annotations

import itertools

import pandas as pd

from . import config


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["AgeBand"] = pd.cut(out["AGE"], [20, 30, 40, 50, 80], labels=config.AGE_LABELS)
    out["LimitBand"] = pd.cut(out["LIMIT_BAL"], [0, 50_000, 100_000, 200_000, 2_000_000],
                              labels=["<= 50k", "50-100k", "100-200k", "> 200k"])
    util = (out["BILL_AMT1"] / out["LIMIT_BAL"]).clip(-1, 3)
    out["UtilBand"] = pd.cut(util, [-1.01, 0.0, 0.3, 0.6, 0.9, 3.0],
                             labels=["<= 0 %", "0-30 %", "30-60 %", "60-90 %", "> 90 %"])
    # PAY_1 codes: -2 and -1 = no balance / paid duly, 0 = revolving, k>0 = k months late.
    delay = out["PAY_1"].map(lambda v: "Paid duly or unused" if v <= -1 else "Revolving" if v == 0
                             else "1 month late" if v == 1 else "2 months late" if v == 2 else "3+ months late")
    out["Delay"] = pd.Categorical(delay, ["Paid duly or unused", "Revolving", "1 month late", "2 months late", "3+ months late"], ordered=True)
    out["Sex"] = out["SEX"].map(config.SEX_LABELS)
    out["Education"] = out["EDUCATION"].map(config.EDUCATION_LABELS)
    out["Marriage"] = out["MARRIAGE"].map(config.MARRIAGE_LABELS)
    return out


SEGMENT_FEATURES = ["Delay", "UtilBand", "LimitBand", "Education", "AgeBand", "Sex", "Marriage"]


def default_by_feature(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in df.columns:
        raise KeyError(column)
    g = df.groupby(column, observed=True)[config.TARGET].agg(customers="size", defaults="sum")
    g["default_rate"] = g["defaults"] / g["customers"]
    return g.reset_index().rename(columns={column: "value"})


def top_segments(df: pd.DataFrame, columns=("Delay", "UtilBand", "LimitBand", "Education"),
                 min_customers: int = 200, top: int = 10) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(columns, 2):
        g = df.groupby([a, b], observed=True)[config.TARGET].agg(customers="size", defaults="sum").reset_index()
        for _, r in g[g["customers"] >= min_customers].iterrows():
            rows.append({"segment": f"{a}={r[a]} & {b}={r[b]}", "customers": int(r["customers"]),
                         "defaults": int(r["defaults"]), "default_rate": float(r["defaults"] / r["customers"])})
    return pd.DataFrame(rows).sort_values("default_rate", ascending=False).head(top).reset_index(drop=True)


def exposure_summary(df: pd.DataFrame) -> dict[str, float]:
    """Credit limit held by customers who defaulted versus the whole portfolio (limits are in NT$)."""
    total = float(df["LIMIT_BAL"].sum())
    bad = float(df.loc[df[config.TARGET] == 1, "LIMIT_BAL"].sum())
    return {"limit_total": total, "limit_defaulted": bad, "share_of_limit": bad / total}
