"""Train, tune, calibrate, evaluate and save the credit risk model.

Run:  PYTHONPATH=src python -m credit.train
Everything written to models/ and reports/ comes from this script.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from . import config, data, eda, evaluate, explain, fairness, features, monitoring, scoring, segments

try:  # optional: not installed in every environment
    from xgboost import XGBClassifier
except Exception:  # noqa: BLE001
    XGBClassifier = None

# Lower number = simpler model. Used to break near-ties in cross-validated AUC.
SIMPLICITY = {"logreg_unweighted": 0, "logreg_balanced": 1, "hist_gradient_boosting": 2,
              "random_forest": 3, "xgboost": 4}
TIE_TOLERANCE = 0.002


def make_pipeline(model) -> Pipeline:
    return Pipeline([("features", features.FeatureEngineer()), ("prep", features.build_preprocessor()), ("model", model)])


def candidates() -> dict[str, tuple[Pipeline, dict, str]]:
    """name -> (pipeline, search space, search type)."""
    rs = config.RANDOM_STATE
    out = {
        "logreg_unweighted": (make_pipeline(LogisticRegression(max_iter=2000, random_state=rs)),
                              {"model__C": [0.01, 0.1, 1.0, 10.0]}, "grid"),
        "logreg_balanced": (make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=rs)),
                            {"model__C": [0.01, 0.1, 1.0, 10.0]}, "grid"),
        "hist_gradient_boosting": (
            make_pipeline(HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True, random_state=rs)),
            {"model__learning_rate": loguniform(0.02, 0.2), "model__max_depth": [3, 4, 5, 6],
             "model__max_leaf_nodes": randint(8, 40), "model__min_samples_leaf": randint(20, 120),
             "model__l2_regularization": loguniform(1e-3, 10)}, "random10"),
        "random_forest": (
            make_pipeline(RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", n_jobs=-1, random_state=rs)),
            {"model__max_depth": [6, 8, 10, 14], "model__min_samples_leaf": randint(10, 80),
             "model__max_features": ["sqrt", 0.3, 0.5]}, "random8"),
    }
    if XGBClassifier is not None:
        out["xgboost"] = (
            make_pipeline(XGBClassifier(n_estimators=300, eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=rs)),
            {"model__learning_rate": loguniform(0.02, 0.2), "model__max_depth": [3, 4, 5, 6],
             "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.6, 0.4),
             "model__scale_pos_weight": [1.0, 3.5]}, "random10")
    return out


def tune(name, pipe, space, kind, X, y) -> tuple[Pipeline, dict]:
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    if kind == "grid":
        search = GridSearchCV(pipe, space, scoring="roc_auc", cv=cv, n_jobs=1)
    else:
        search = RandomizedSearchCV(pipe, space, n_iter=int(kind.replace("random", "")), scoring="roc_auc", cv=cv,
                                    n_jobs=1, random_state=config.RANDOM_STATE)
    t0 = time.time()
    search.fit(X, y)
    best = search.best_index_
    info = {"cv_auc": float(search.best_score_), "cv_auc_std": float(search.cv_results_["std_test_score"][best]),
            "best_params": {k: (float(v) if isinstance(v, (np.floating, float)) else v if isinstance(v, str) else int(v))
                            for k, v in search.best_params_.items()},
            "search_seconds": round(time.time() - t0, 1)}
    print(f"  {name}: CV AUC {info['cv_auc']:.4f} +/- {info['cv_auc_std']:.4f} ({info['search_seconds']}s)", flush=True)
    return search.best_estimator_, info


def select(results: dict[str, dict]) -> str:
    best_auc = max(r["cv_auc"] for r in results.values())
    near = [n for n, r in results.items() if best_auc - r["cv_auc"] <= TIE_TOLERANCE]
    return min(near, key=lambda n: SIMPLICITY[n])


def main() -> None:
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("EDA ...", flush=True)
    eda_summary = eda.run()
    df = data.load_clean()
    X_train, X_test, y_train, y_test = data.split(df)
    print(f"Train {len(X_train):,}  Test {len(X_test):,}  default rate {y_train.mean():.4f} / {y_test.mean():.4f}")

    tuned, cv_info, test_metrics, test_proba = {}, {}, {}, {}
    print("Tuning ...", flush=True)
    for name, (pipe, space, kind) in candidates().items():
        est, info = tune(name, pipe, space, kind, X_train, y_train)
        tuned[name], cv_info[name] = est, info
        p = est.predict_proba(X_test)[:, 1]
        test_proba[name] = p
        test_metrics[name] = evaluate.ranking_metrics(y_test, p)

    chosen = select(cv_info)
    print(f"Selected: {chosen}", flush=True)

    # Calibration: class weights and boosting distort probabilities, but the decision policy needs real PDs.
    calibrated = CalibratedClassifierCV(clone(tuned[chosen]), method="isotonic", cv=config.CV_FOLDS).fit(X_train, y_train)
    p_raw = test_proba[chosen]
    p_cal = calibrated.predict_proba(X_test)[:, 1]
    final_metrics = evaluate.ranking_metrics(y_test, p_cal)
    raw_metrics = test_metrics[chosen]
    score_test = scoring.pd_to_score(p_cal)
    actions = scoring.decide(p_cal)

    policy = scoring.policy_report(y_test, p_cal)
    costs = scoring.cost_comparison(y_test, p_cal)
    flag_decline = evaluate.threshold_metrics(y_test, p_cal, config.DECLINE_FROM)
    flag_not_approve = evaluate.threshold_metrics(y_test, p_cal, config.APPROVE_BELOW)

    print('Calibrated; fairness, PSI, importance ...', flush=True)
    # Fairness audit on the test set (protected attributes were never model inputs).
    audit_frame = segments.add_bands(X_test.assign(**{config.TARGET: y_test.to_numpy()}))
    audit_frame["pd"] = p_cal
    audit_tables = {"Sex": fairness.audit(audit_frame, "Sex"), "Age": fairness.audit(audit_frame, "AgeBand"),
                    "Marriage": fairness.audit(audit_frame, "Marriage"), "Education": fairness.audit(audit_frame, "Education")}
    fairness_gaps = {k: fairness.gaps(v) for k, v in audit_tables.items()}
    for k, t in audit_tables.items():
        t.to_csv(config.REPORTS_DIR / f"fairness_{k.lower()}.csv", index=False)

    # Stability between train and test (a sanity check here; the same code monitors a live portfolio).
    p_train = calibrated.predict_proba(X_train)[:, 1]
    fe_tr = features.FeatureEngineer().transform(X_train)
    fe_te = features.FeatureEngineer().transform(X_test)
    psi_tbl = monitoring.psi_table(fe_tr, fe_te, ["PAY_1", "PAY_2", "limit_log", "util_latest", "repay_ratio", "n_months_late", "max_delay"])
    psi_score = monitoring.psi(scoring.pd_to_score(p_train), score_test)
    psi_tbl.to_csv(config.REPORTS_DIR / "psi.csv", index=False)

    print('Permutation importance ...', flush=True)
    imp = explain.permutation_importance(calibrated, X_test, y_test)
    imp.to_csv(config.REPORTS_DIR / "permutation_importance.csv", index=False)

    print('Figures and files ...', flush=True)
    # Figures
    labels = {"logreg_unweighted": "Logistic", "logreg_balanced": "Logistic (balanced)",
              "hist_gradient_boosting": "Gradient boosting", "random_forest": "Random forest", "xgboost": "XGBoost"}
    evaluate.plot_roc({labels[n]: (y_test, p) for n, p in test_proba.items()}, config.FIGURES_DIR / "roc_curves.png")
    evaluate.plot_confusion(y_test, p_cal, config.DECLINE_FROM, config.FIGURES_DIR / "confusion_matrix.png",
                            f"Flagged as default at PD >= {config.DECLINE_FROM:.0%}")
    evaluate.plot_calibration({"Before calibration": (y_test, p_raw), "After calibration": (y_test, p_cal)},
                              config.FIGURES_DIR / "calibration.png")
    evaluate.plot_ks(y_test, p_cal, config.FIGURES_DIR / "ks.png")
    evaluate.plot_score_distribution(y_test, score_test, config.FIGURES_DIR / "score_distribution.png")
    evaluate.plot_policy(policy, config.FIGURES_DIR / "policy_default_rate.png")
    evaluate.plot_importance(imp, config.FIGURES_DIR / "permutation_importance.png")
    evaluate.plot_fairness(audit_tables, config.FIGURES_DIR / "fairness.png")

    # Tables
    comp = pd.DataFrame([{"model": labels[n], "key": n, "cv_auc": cv_info[n]["cv_auc"], "cv_auc_std": cv_info[n]["cv_auc_std"],
                          **{f"test_{k}": v for k, v in test_metrics[n].items()}, "selected": n == chosen} for n in tuned])
    comp.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    policy.to_csv(config.REPORTS_DIR / "policy_report.csv", index=False)
    pd.DataFrame({config.ID_COLUMN: X_test[config.ID_COLUMN].to_numpy(), "pd": p_cal, "score": score_test,
                  "action": actions, config.TARGET: y_test.to_numpy()}).to_csv(config.REPORTS_DIR / "test_predictions.csv", index=False)

    # Save model + metadata
    joblib.dump(calibrated, config.MODEL_PATH)
    background = explain.background_sample(X_train)
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": chosen, "calibration": "isotonic, 5-fold, fitted on the training set only",
        "sklearn_version": sklearn.__version__, "raw_features": config.RAW_FEATURES,
        "protected_attributes_excluded": config.PROTECTED,
        "approve_below": config.APPROVE_BELOW, "decline_from": config.DECLINE_FROM,
        "score": {"base": config.SCORE_BASE, "base_odds": config.SCORE_BASE_ODDS, "pdo": config.SCORE_PDO,
                  **scoring.policy_thresholds_in_score()},
        "cost_assumptions_illustrative": {"default": config.COST_DEFAULT, "lost_good": config.COST_LOST_GOOD, "review": config.COST_REVIEW},
        "background": background.to_dict("records"),
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=1))
    metrics = {
        "dataset": {"rows": len(df), "train_rows": len(X_train), "test_rows": len(X_test), "default_rate": float(df[config.TARGET].mean()),
                    "sha256": config.DATASET_CSV_SHA256},
        "selected_model": chosen, "cv": cv_info, "test_by_model": test_metrics,
        "test_selected_before_calibration": raw_metrics, "test_selected_calibrated": final_metrics,
        "policy": policy.to_dict("records"), "cost_comparison_illustrative": costs,
        "flag_decline_threshold": flag_decline, "flag_not_approve_threshold": flag_not_approve,
        "score_cutoffs": scoring.policy_thresholds_in_score(), "fairness_gaps": fairness_gaps,
        "psi_score_train_vs_test": psi_score, "psi_features_max": float(psi_tbl["psi"].max()),
        "permutation_importance_top": imp.head(3).to_dict("records"),
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=1, default=float))
    print(json.dumps({k: metrics[k] for k in ["selected_model", "test_selected_before_calibration", "test_selected_calibrated", "policy", "cost_comparison_illustrative"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
