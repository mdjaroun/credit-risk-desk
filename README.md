# Credit Risk Desk

*Credit card default scoring with calibrated probabilities, a score scale, a cost-based decision policy, a fairness audit and monitoring.*

An end-to-end machine learning project on the UCI "Default of Credit Card Clients" data. It predicts the probability that a
card holder misses next month's payment, turns it into a 300 to 850 score and an approve / review / decline decision, explains
each decision, and audits the model for stability and group differences. It includes a leak-free scikit-learn pipeline, a
Streamlit app, automated tests, Docker and CI.

> **Headline result:** on a held-out test set of 6,000 clients the selected model reaches **ROC-AUC 0.781** (Gini 0.562,
> KS 0.424) and its probabilities are well calibrated (ECE 0.013). The decision policy approves 37 % of clients
> (7.3 % of them defaulted), sends 50 % to review (22.1 %) and declines 12 % (66.6 %).

## 1. Business problem

A lender must decide who gets credit and how much risk it accepts. A single yes/no threshold hides the trade-off: approving a
client who defaults costs far more than declining one who would have paid. This project estimates a probability of default (PD),
converts it to a score, and applies a three-way policy whose cut-offs come from explicit costs.

## 2. Data

* **Source:** UCI Machine Learning Repository, *Default of Credit Card Clients* (id 350), Yeh and Lien (2009), CC BY 4.0.
  30,000 clients, 23 attributes, target = default next month (22.12 %, 6,636 defaults). Amounts are in NT dollars (Taiwan, 2005).
* **Provenance of this copy:** see [`data/README.md`](data/README.md). The file was read from a public GitHub mirror, not
  downloaded from UCI in the build environment; row count, default count and a SHA-256 checksum are verified at load time.
  `python scripts/download_data.py` fetches it from UCI (not run in the build environment).
* **Cleaning:** no missing values and no duplicate IDs. Undocumented codes in EDUCATION (468 rows) and MARRIAGE (377 rows) are
  recoded; 35 rows are identical except for the ID and are kept; 1,930 rows have a negative statement amount (credit balance)
  and are kept.
* **Protected attributes:** SEX, AGE and MARRIAGE are never model inputs. They are used only in the fairness audit.

## 3. Method

* Stratified 80/20 split (seed 42): 24,000 train, 6,000 test. The test set is used once for the final evaluation.
* One `Pipeline`: feature engineering (maximum delay, months late, latest utilisation, repayment ratio, log limit) then scaling
  and one-hot encoding, then the model. Everything is fitted inside cross-validation, so nothing leaks.
* Four candidates tuned with 5-fold ROC-AUC: logistic regression (plain and class-balanced), histogram gradient boosting,
  random forest. XGBoost is added automatically when installed (it was not installed in the build environment).
* **Selection rule fixed in advance:** best cross-validated AUC, but the simplest model wins within 0.002. Random forest
  (0.7868) and gradient boosting (0.7861) are within that tolerance, so gradient boosting is selected.
* Isotonic calibration (5-fold) of the selected model.

| Model | CV AUC | Test AUC | Test KS | Test Brier (before calibration) |
|---|---|---|---|---|
| Logistic | 0.763 | 0.751 | 0.396 | 0.142 |
| Logistic (balanced) | 0.767 | 0.757 | 0.394 | 0.191 |
| **Gradient boosting** | **0.786** | **0.780** | **0.420** | 0.181 |
| Random forest | 0.787 | 0.778 | 0.430 | 0.175 |

After calibration the selected model has test AUC 0.781, Brier 0.134 and log loss 0.428; calibration cut the expected
calibration error from 0.203 to 0.013. Balanced and tree models are over-confident before calibration, which is why it matters.

![ROC curves](reports/figures/roc_curves.png)
![Calibration](reports/figures/calibration.png)

## 4. Score and decision policy

* **Score:** `score = 600 + 40 / ln 2 x (ln(odds) - ln 10)`, clipped to 300 to 850. 600 corresponds to 10 to 1 odds of paying and
  every 40 points double the odds. This is a **project convention, not FICO or any bureau score.**
* **Policy:** approve if PD < 12.5 %, decline if PD >= 50 %, review in between. The cut-offs are the cost-minimising ones for
  *illustrative* costs: a default costs 4 units, a good client lost costs 1, a manual review costs 0.5. **These costs are
  assumptions, not measured values**; change them in `src/credit/config.py` and re-run.
* On the test set: cost 2,413 units against 5,308 (approve everyone), 4,673 (decline everyone) and 3,000 (review everyone).
  The comparison is only as good as the assumed costs.

| Action | Clients | Share | Observed default rate |
|---|---|---|---|
| Approve (score >= 579) | 2,237 | 37 % | 7.3 % |
| Review | 3,017 | 50 % | 22.1 % |
| Decline (score < 467) | 746 | 12 % | 66.6 % |

## 5. Explanations

The strongest driver is last month's repayment status (permutation importance, AUC drop 0.077), then payments made (0.033),
statement amounts (0.027) and credit limit (0.018). Fields are permuted in groups so that correlated columns do not hide each
other. Each decision also gets a local explanation: a group of fields is replaced by values from a training sample and the
change in PD is reported. These are associations in the model, not causes.

![Permutation importance](reports/figures/permutation_importance.png)

## 6. Fairness and stability

* The audit compares decline rates, the share of good clients declined and AUC across sex, age band, marital status and education
  on the test set. The largest gaps in decline rate are 0.7 points (sex), 3.2 (age), 0.0 (marital status) and 6.2 (education).
  The audit flags gaps for review; it does not prove or disprove discrimination.
* Population Stability Index, train versus test: score 0.0013, largest feature 0.0016. Both come from one random split, so
  near-zero values are expected; the code is meant for comparing a live portfolio with training data.

![Fairness](reports/figures/fairness.png)

## 7. Interface

A Streamlit app with five pages (portfolio overview, score an applicant, model performance, fairness and stability, about).
The interface was designed with the help of AI. The screenshots below come from an HTML replica of the interface fed with the real model outputs; the Streamlit app itself was
not run in a browser in the build environment, only smoke-tested with a stub.

| Overview | Applicants |
|---|---|
| ![](docs/screenshots/web_home.png) | ![](docs/screenshots/web_apps.png) |
| **Model** | **Governance** |
| ![](docs/screenshots/web_model.png) | ![](docs/screenshots/web_gov.png) |

## 8. Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                    # 51 tests
PYTHONPATH=src python -m credit.train  # retrain, several minutes on 2 CPUs
streamlit run app/streamlit_app.py
```

Docker: `docker build -t credit-risk-desk . && docker run -p 8501:8501 credit-risk-desk` (not built in the build environment).

## 9. Limitations

* 2005 Taiwanese card data, 6 months of history: not a statement about any current portfolio.
* Costs behind the policy are illustrative. The score scale is a convention.
* Only PAY_1 to PAY_6, bills, payments, limit and education are used. There is no income, bureau or macro data.
* AUC 0.78 is typical for this dataset; the model ranks risk well but is far from perfect (37 % of defaulters are declined at
  the 50 % cut-off, 12 % of defaulters are approved).
* No SHAP and no XGBoost results here (packages unavailable); the app and code support XGBoost when installed.

## 10. Layout

```
src/credit/   config, data, features, segments, scoring, fairness, monitoring, evaluate, explain, eda, predict, train
app/          Streamlit app
tests/        51 tests (data, features, scoring, fairness, prediction, model quality, app smoke)
scripts/      prepare_data, download_data, export_interface_data
reports/      metrics.json, tables, figures
docs/         interview sheet (French), Mac commands, report, screenshots
```

Licence: MIT. Dataset: CC BY 4.0, Yeh and Lien (2009).
