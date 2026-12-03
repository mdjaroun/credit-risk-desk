"""Streamlit application: portfolio overview, applicant scoring, model report and audit.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit import config, data, explain, predict, scoring, segments, theme  # noqa: E402
from credit.predict import InputError  # noqa: E402

st.set_page_config(page_title="Credit Risk Desk", page_icon="🏦", layout="wide")

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.01em; color: #0B1F3A;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #DCE4F0; border-radius: 12px;
    padding: 14px 18px; box-shadow: 0 1px 2px rgba(10, 35, 66, .06);}
[data-testid="stMetricLabel"] {text-transform: uppercase; letter-spacing: .06em; font-size: .72rem;}
[data-testid="stSidebar"] {background: #0A2342;}
[data-testid="stSidebar"] * {color: #E9EEF7 !important;}
.decision {border-radius: 12px; padding: 1.1rem 1.4rem; border-left: 6px solid; background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(10, 35, 66, .08); margin-bottom: .6rem;}
.decision h2 {margin: 0; font-size: 1.5rem;} .decision p {margin: .25rem 0 0 0; color: #5B6B82;}
.decision.approve {border-color: #157A52;} .decision.review {border-color: #B7790A;} .decision.decline {border-color: #C23B3B;}
.eyebrow {color: #1A56DB; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
theme.apply_matplotlib_style(theme.BG)

PAY_OPTIONS = {-2: "-2  No consumption", -1: "-1  Paid in full", 0: "0  Revolving credit (minimum paid)",
               1: "1  Payment 1 month late", 2: "2  Payment 2 months late", 3: "3  Payment 3 months late",
               4: "4  Payment 4 months late", 5: "5  Payment 5 months late"}
EDU_OPTIONS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return predict.load_artifacts()


@st.cache_data(show_spinner="Loading data...")
def get_data() -> pd.DataFrame:
    return data.load_clean()


@st.cache_data
def get_reports() -> dict:
    out = {}
    for key, path in {"metrics": config.METRICS_PATH, "eda": config.REPORTS_DIR / "eda_summary.json"}.items():
        out[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    for key, name in {"comparison": "model_comparison.csv", "policy": "policy_report.csv", "psi": "psi.csv",
                      "importance": "permutation_importance.csv", "predictions": "test_predictions.csv"}.items():
        p = config.REPORTS_DIR / name
        out[key] = pd.read_csv(p) if p.exists() else None
    for g in ["sex", "age", "marriage", "education"]:
        p = config.REPORTS_DIR / f"fairness_{g}.csv"
        out[f"fair_{g}"] = pd.read_csv(p) if p.exists() else None
    return out


def show_figure(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def show_image(name: str, caption: str | None = None) -> None:
    path = config.FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)


def need_reports() -> dict:
    rep = get_reports()
    if rep["metrics"] is None:
        raise FileNotFoundError("Reports not found. Run `PYTHONPATH=src python -m credit.train` first.")
    return rep


# ------------------------------------------------------------------------------ pages
def page_overview() -> None:
    st.markdown('<p class="eyebrow">Portfolio</p>', unsafe_allow_html=True)
    st.title("Portfolio overview")
    st.caption("UCI Default of Credit Card Clients: 30,000 card holders in Taiwan, default observed the following month.")
    df = segments.add_bands(get_data())
    expo = segments.exposure_summary(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Default rate", f"{df[config.TARGET].mean():.1%}")
    c3.metric("Credit limit granted", f"NT$ {expo['limit_total'] / 1e9:.2f} bn")
    c4.metric("Limit held by defaulters", f"{expo['share_of_limit']:.1%}")

    st.subheader("Default rate by segment")
    left, right = st.columns([1, 2])
    column = left.selectbox("Segment", segments.SEGMENT_FEATURES, index=0)
    table = segments.default_by_feature(df, column)
    left.dataframe(table.rename(columns={"value": column, "default_rate": "default rate"})
                   .style.format({"default rate": "{:.1%}", "customers": "{:,}", "defaults": "{:,}"}),
                   hide_index=True, use_container_width=True)
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(table) + 1.4))
    ax.barh(table["value"].astype(str), table["default_rate"] * 100, color=theme.PRIMARY)
    ax.axvline(df[config.TARGET].mean() * 100, color=theme.NAVY, ls="--", lw=1)
    ax.invert_yaxis()
    ax.set(xlabel="Default rate (%)")
    with right:
        show_figure(fig)

    st.subheader("Riskiest two-feature segments")
    top = segments.top_segments(df)
    st.dataframe(top.rename(columns={"default_rate": "default rate"}).style.format(
        {"default rate": "{:.1%}", "customers": "{:,}", "defaults": "{:,}"}), hide_index=True, use_container_width=True)
    st.caption("Segments with at least 200 customers. Observed rates, not predictions.")
    show_image("eda_pay_status_history.png")


def _preset(kind: str) -> dict:
    """A real client of the test set whose action matches ``kind`` (median PD of that group)."""
    rep = get_reports()
    pred = rep["predictions"]
    if pred is None:
        return {}
    sub = pred[pred["action"] == kind].sort_values("pd")
    if sub.empty:
        return {}
    cid = int(sub.iloc[len(sub) // 2][config.ID_COLUMN])
    row = get_data().set_index(config.ID_COLUMN).loc[cid]
    return {c: float(row[c]) for c in config.RAW_FEATURES} | {"_id": cid}


def page_score() -> None:
    model, meta = get_model()
    st.markdown('<p class="eyebrow">Decision support</p>', unsafe_allow_html=True)
    st.title("Score an applicant")
    st.caption("Enter the card account history. Gender, age and marital status are never used by the model.")
    choice = st.selectbox("Start from", ["Blank profile", "A real client the policy approves",
                                         "A real client sent to manual review", "A real client the policy declines"])
    kind = {"A real client the policy approves": "approve", "A real client sent to manual review": "review",
            "A real client the policy declines": "decline"}.get(choice)
    base = _preset(kind) if kind else {}
    d = lambda k, v: float(base.get(k, v))  # noqa: E731

    with st.form("applicant"):
        a, b = st.columns(2)
        limit = a.number_input("Credit limit (NT$)", 1_000, 2_000_000, int(d("LIMIT_BAL", 100_000)), step=10_000)
        edu = b.selectbox("Education", list(EDU_OPTIONS), index=list(EDU_OPTIONS).index(int(d("EDUCATION", 2))),
                          format_func=EDU_OPTIONS.get)
        st.markdown("**Repayment status, most recent month first**")
        cols = st.columns(6)
        pay = {}
        for i, col in enumerate(cols, start=1):
            default = int(min(max(d(f"PAY_{i}", 0), -2), 5))
            pay[f"PAY_{i}"] = col.selectbox(f"Month {i}", list(PAY_OPTIONS), index=list(PAY_OPTIONS).index(default),
                                            format_func=lambda v: PAY_OPTIONS[v].split("  ")[0])
        st.caption("-2 no consumption, -1 paid in full, 0 revolving credit, 1 to 5 months of delay.")
        with st.expander("Statements and payments (NT$)"):
            bills = st.columns(6)
            pays = st.columns(6)
            rec = {}
            for i in range(1, 7):
                rec[f"BILL_AMT{i}"] = bills[i - 1].number_input(f"Statement {i}", -500_000, 2_000_000, int(d(f"BILL_AMT{i}", 20_000)))
                rec[f"PAY_AMT{i}"] = pays[i - 1].number_input(f"Payment {i}", 0, 2_000_000, int(d(f"PAY_AMT{i}", 2_000)))
        submitted = st.form_submit_button("Score applicant")

    if not submitted:
        st.info("Fill the form and press **Score applicant**.")
        return
    record = {"LIMIT_BAL": limit, "EDUCATION": edu, **pay, **rec}
    try:
        res = predict.score_customer(model, record, predict.background_frame(meta))
    except InputError as exc:
        st.error(str(exc))
        return
    action = res["action"]
    text = {"approve": "Probability of default is below the approval cut-off.",
            "review": "Probability of default sits between the two cut-offs: an analyst decides.",
            "decline": "Probability of default is above the decline cut-off."}[action]
    c1, c2, c3 = st.columns(3)
    c1.metric("Score", res["score"])
    c2.metric("Probability of default", f"{res['pd']:.1%}", f"{(res['pd'] - res['population_default_rate']) * 100:+.1f} pts vs portfolio",
              delta_color="inverse")
    c3.metric("Portfolio average", f"{res['population_default_rate']:.1%}")
    st.markdown(f'<div class="decision {action}"><h2>{config.ACTION_LABELS[action]}</h2><p>{text}</p></div>', unsafe_allow_html=True)

    st.subheader("What moves this applicant's risk")
    eff = res["effects"].head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(eff) + 1.2))
    ax.barh(eff["feature"], eff["effect"] * 100, color=[theme.BAD if e > 0 else theme.GOOD for e in eff["effect"]])
    ax.axvline(0, color=theme.TEXT, lw=0.8)
    ax.set(xlabel="Change in probability of default vs. the reference population (percentage points)")
    show_figure(fig)
    if res["reasons"]:
        st.markdown("**Main reasons for the risk level**")
        for r in res["reasons"]:
            st.write(f"- {r}")
    st.caption("Estimated by replacing each group of fields with values from a training sample. Associations, not causes.")


def page_model() -> None:
    rep = need_reports()
    m = rep["metrics"]
    cal = m["test_selected_calibrated"]
    st.markdown('<p class="eyebrow">Evaluation</p>', unsafe_allow_html=True)
    st.title("Model performance")
    st.caption(f"Held-out test set of {m['dataset']['test_rows']:,} customers, never used for tuning or calibration. Selected model: {m['selected_model']}.")
    c = st.columns(5)
    for col, (label, key, fmt) in zip(c, [("ROC-AUC", "roc_auc", "{:.3f}"), ("Gini", "gini", "{:.3f}"), ("KS", "ks", "{:.3f}"),
                                          ("PR-AUC", "pr_auc", "{:.3f}"), ("Brier", "brier", "{:.3f}")]):
        col.metric(label, fmt.format(cal[key]))
    st.subheader("Model comparison")
    comp = rep["comparison"]
    if comp is not None:
        view = comp[["model", "cv_auc", "test_roc_auc", "test_gini", "test_ks", "test_brier", "selected"]]
        st.dataframe(view.style.format({"cv_auc": "{:.3f}", "test_roc_auc": "{:.3f}", "test_gini": "{:.3f}",
                                        "test_ks": "{:.3f}", "test_brier": "{:.3f}"}), hide_index=True, use_container_width=True)
        st.caption("Cross-validated AUC on the training set drives the choice; test metrics here are before calibration.")
    a, b = st.columns(2)
    with a:
        show_image("roc_curves.png")
        show_image("calibration.png", f"Calibration error (ECE): {m['test_selected_before_calibration']['ece']:.3f} before, {cal['ece']:.3f} after")
    with b:
        show_image("ks.png")
        show_image("score_distribution.png")
    st.subheader("Decision policy on the test set")
    pol = rep["policy"]
    if pol is not None:
        st.dataframe(pol.assign(action=pol["action"].map(config.ACTION_LABELS))
                     .rename(columns={"default_rate": "default rate"}).style.format(
            {"share": "{:.1%}", "default rate": "{:.1%}", "customers": "{:,}", "defaults": "{:,}"}), hide_index=True, use_container_width=True)
    cuts = m["score_cutoffs"]
    st.caption(f"Approve at score >= {cuts['approve_from_score']}, decline below {cuts['decline_below_score']}. Cut-offs come from illustrative "
               "costs fixed in advance (default 4, lost good customer 1, review 0.5 margin units). They are not measured on this dataset.")
    cc = m["cost_comparison_illustrative"]
    st.dataframe(pd.DataFrame({"policy": ["Model policy", "Approve everyone", "Review everyone", "Decline everyone"],
                               "cost (margin units)": [cc["model_policy"], cc["approve_everyone"], cc["review_everyone"], cc["decline_everyone"]]})
                 .style.format({"cost (margin units)": "{:,.0f}"}), hide_index=True, use_container_width=True)
    x, y = st.columns(2)
    with x:
        show_image("policy_default_rate.png")
    with y:
        show_image("permutation_importance.png")


def page_audit() -> None:
    rep = need_reports()
    m = rep["metrics"]
    st.markdown('<p class="eyebrow">Governance</p>', unsafe_allow_html=True)
    st.title("Fairness and stability")
    st.caption("Sex, age and marital status are excluded from the model. They are used here only to compare outcomes between groups on the test set.")
    show_image("fairness.png")
    for key, label in [("fair_sex", "Sex"), ("fair_age", "Age band"), ("fair_marriage", "Marital status"), ("fair_education", "Education")]:
        t = rep[key]
        if t is not None:
            st.markdown(f"**{label}**")
            st.dataframe(t.style.format({c: "{:.1%}" for c in t.columns if c.endswith("rate") or c.startswith("decline") or c == "mean_pd"} | {"auc": "{:.3f}", "customers": "{:,}"}),
                         hide_index=True, use_container_width=True)
    st.caption("Differences in decline rate partly reflect real differences in repayment behaviour in this dataset. A gap is a prompt to investigate, not a verdict.")
    st.subheader("Population stability (train vs test)")
    psi = rep["psi"]
    if psi is not None:
        st.dataframe(psi.style.format({"psi": "{:.4f}"}), hide_index=True, use_container_width=True)
    st.caption(f"Score PSI train vs test: {m['psi_score_train_vs_test']:.4f}. Both samples come from the same random split, so values near zero are expected; "
               "the same function monitors a live portfolio (< 0.10 stable, 0.10-0.25 watch, > 0.25 shift).")


def page_about() -> None:
    st.title("About")
    st.markdown(
        """
**Data.** UCI *Default of Credit Card Clients* (Yeh and Lien, 2009), CC BY 4.0: 30,000 credit card holders in Taiwan, six months of
repayment status, statements and payments, and whether the card defaulted the next month. Amounts are in New Taiwan dollars.

**Method.** One scikit-learn pipeline (feature engineering, scaling, model), stratified 80/20 split, 5-fold cross-validated tuning of
logistic regression, gradient boosting and random forest, isotonic calibration of the selected model, then evaluation on the untouched test set.

**Score.** The probability of default is converted to points with the points-to-double-odds convention (600 points at 10:1 good:bad odds,
40 points to double the odds). It is a scale defined by this project, not a bureau score.

**Decision policy.** Approve, manual review or decline, from an expected-cost rule. The cost values are assumptions fixed before looking at results.

**Limits.** One country, one year, no application data such as income, no time dimension (random split), and only accepted customers are observed.
The simulated policy is evaluated on historical accounts. Its thresholds depend on the assumed costs.
"""
    )


PAGES = {"Portfolio overview": page_overview, "Score an applicant": page_score, "Model performance": page_model,
         "Fairness and stability": page_audit, "About": page_about}


def main() -> None:
    st.sidebar.title("🏦 Credit Risk Desk")
    st.sidebar.caption("Probability of default, score and decision")
    choice = st.sidebar.radio("Navigate", list(PAGES))
    try:
        PAGES[choice]()
    except FileNotFoundError as exc:
        st.error(str(exc))


main()
