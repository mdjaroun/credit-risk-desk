"""Export real model outputs as one JSON file for the interface preview.

Usage: PYTHONPATH=src python scripts/export_interface_data.py OUT.json

Contents (all computed from the saved model and the real test split):
* headline metrics, ROC / calibration / score-distribution curves, policy table, fairness and PSI tables
* 12 real test-set clients (4 per policy action, picked at fixed PD quantiles, not by outcome) with their factors
* a grid of 480 scenario profiles scored by the model, for the simulator
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit import config, data, explain, predict, scoring, segments  # noqa: E402

LIMITS = [50_000, 100_000, 200_000, 400_000]
PAY1 = [-1, 0, 1, 2, 3]
HISTORY = ["clean", "recurring"]
UTIL = [0.2, 0.5, 0.8, 1.0]
PAYPCT = [0.05, 0.3, 1.0]


def scenario(limit, pay1, hist, util, pct) -> dict:
    pay = {f"PAY_{i}": (0 if hist == "clean" else pay1) if i > 1 else pay1 for i in range(1, 7)}
    bill = int(limit * util)
    rec = {"LIMIT_BAL": limit, "EDUCATION": 2, **pay}
    for i in range(1, 7):
        rec[f"BILL_AMT{i}"] = bill
        rec[f"PAY_AMT{i}"] = int(bill * pct)
    return rec


def effects_row(model, rec, bg):
    return explain.local_explanation(model, predict.validate_customer(rec), bg).set_index("feature")["effect"]


def main(out: Path) -> None:
    model, meta = predict.load_artifacts()
    metrics = json.loads(config.METRICS_PATH.read_text())
    bg = predict.background_frame(meta).head(100)
    df = data.load_clean()
    _, X_test, _, y_test = data.split(df)
    pred = pd.read_csv(config.REPORTS_DIR / "test_predictions.csv")
    cal = metrics["test_selected_calibrated"]

    fpr, tpr, _ = roc_curve(pred[config.TARGET], pred["pd"])
    idx = np.unique(np.linspace(0, len(fpr) - 1, 70).astype(int))
    roc = [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in idx]

    bins = np.linspace(config.SCORE_MIN, config.SCORE_MAX, 29)
    hist = {k: (np.histogram(pred.loc[pred[config.TARGET] == v, "score"], bins)[0] / (pred[config.TARGET] == v).sum()).round(4).tolist()
            for k, v in {"paid": 0, "default": 1}.items()}

    pred["bin"] = pd.qcut(pred["pd"].rank(method="first"), 10, labels=False)
    calib = pred.groupby("bin").agg(p=("pd", "mean"), y=(config.TARGET, "mean")).round(4).values.tolist()

    seg = segments.add_bands(df)
    seg_out = {c: [[str(r["value"]), int(r["customers"]), int(r["defaults"])] for r in segments.default_by_feature(seg, c).to_dict("records")]
               for c in segments.SEGMENT_FEATURES}
    top = segments.top_segments(seg)
    top_out = [[r["segment"], int(r["customers"]), round(float(r["default_rate"]), 4)] for r in top.to_dict("records")]

    # 12 real clients: 4 per action at fixed PD quantiles
    raw = df.set_index(config.ID_COLUMN)
    clients = []
    for action in ["approve", "review", "decline"]:
        sub = pred[pred["action"] == action].sort_values("pd").reset_index(drop=True)
        for q in (0.1, 0.37, 0.63, 0.9):
            row = sub.iloc[int(q * (len(sub) - 1))]
            cid = int(row[config.ID_COLUMN])
            rec = {c: float(raw.loc[cid, c]) for c in config.RAW_FEATURES}
            eff = effects_row(model, rec, bg)
            clients.append({"id": cid, "pd": round(float(row["pd"]), 4), "score": int(row["score"]), "action": action,
                            "defaulted": int(row[config.TARGET]), "limit": rec["LIMIT_BAL"], "edu": int(rec["EDUCATION"]),
                            "pay": [int(rec[c]) for c in config.PAY_STATUS], "bill": [int(rec[c]) for c in config.BILL_AMT],
                            "paid": [int(rec[c]) for c in config.PAY_AMT],
                            "fx": {k: round(float(v), 4) for k, v in eff.items()}})
    order = {"approve": 0, "review": 1, "decline": 2}
    clients.sort(key=lambda c: (order[c["action"]], c["pd"]))

    # simulator grid (key order matches the interface: limit, pay1, hist, util, pct)
    grid, keys = [], []
    for combo in itertools.product(LIMITS, PAY1, HISTORY, UTIL, PAYPCT):
        rec = scenario(*combo)
        p = float(model.predict_proba(predict.validate_customer(rec))[0, 1])
        eff = effects_row(model, rec, bg)
        keys.append("|".join(f"{x:g}" if not isinstance(x, str) else x for x in combo))
        grid.append([round(p, 4)] + [round(float(eff[g]), 4) for g in explain.GROUPS])

    payload = {
        "model": metrics["selected_model"], "test_rows": metrics["dataset"]["test_rows"], "rows": metrics["dataset"]["rows"],
        "default_rate": metrics["dataset"]["default_rate"], "metrics": cal, "metrics_before": metrics["test_selected_before_calibration"],
        "comparison": [{"model": r["model"], "cv": round(r["cv_auc"], 4), "auc": round(r["test_roc_auc"], 4), "ks": round(r["test_ks"], 4),
                        "selected": bool(r["selected"])} for r in pd.read_csv(config.REPORTS_DIR / "model_comparison.csv").to_dict("records")],
        "cuts": metrics["score_cutoffs"], "scale": {"base": config.SCORE_BASE, "odds": config.SCORE_BASE_ODDS, "pdo": config.SCORE_PDO, "min": config.SCORE_MIN, "max": config.SCORE_MAX}, "approve_below": config.APPROVE_BELOW, "decline_from": config.DECLINE_FROM,
        "costs": metrics["cost_comparison_illustrative"], "policy": metrics["policy"],
        "roc": roc, "score_hist": hist, "score_bins": [int(b) for b in bins], "calibration": calib,
        "importance": pd.read_csv(config.REPORTS_DIR / "permutation_importance.csv").round(4).to_dict("records"),
        "fairness": {k: json.loads(pd.read_csv(config.REPORTS_DIR / f"fairness_{k}.csv").round(4).to_json(orient="records"))
                     for k in ["sex", "age", "marriage", "education"]},
        "psi": pd.read_csv(config.REPORTS_DIR / "psi.csv").round(4).to_dict("records"), "psi_score": metrics["psi_score_train_vs_test"],
        "segments": seg_out, "top_segments": top_out, "exposure": segments.exposure_summary(df),
        "groups": list(explain.GROUPS), "clients": clients, "grid_keys": keys, "grid": grid,
        "grid_axes": {"limit": LIMITS, "pay1": PAY1, "hist": HISTORY, "util": UTIL, "pct": PAYPCT},
    }
    out.write_text(json.dumps(payload, separators=(",", ":"), default=float))
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB): {len(clients)} clients, {len(grid)} scenarios")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
