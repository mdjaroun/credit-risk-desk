"""Central configuration: paths, column definitions and modelling constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "default_of_credit_card_clients.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "credit_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# UCI Machine Learning Repository, "Default of Credit Card Clients" (id 350), CC BY 4.0.
# Yeh, I-C. and Lien, C-H. (2009), Expert Systems with Applications 36(2).
DATASET_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
EXPECTED_ROWS = 30_000
EXPECTED_DEFAULTS = 6_636  # 22.12 %, as published with the dataset
DATASET_CSV_SHA256 = "4edce6da569b2c30788a85fd98a9bafb1a983e8ca1a7aac875dd7ff853cbd0bb"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "default"
ID_COLUMN = "ID"

# Protected attributes: never used as model inputs, only for the fairness audit.
PROTECTED = ["SEX", "AGE", "MARRIAGE"]
PAY_STATUS = [f"PAY_{i}" for i in range(1, 7)]       # repayment status, PAY_1 = most recent month (Sept)
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]     # statement amounts, BILL_AMT1 = most recent
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]       # amounts paid, PAY_AMT1 = most recent
RAW_FEATURES = ["LIMIT_BAL", "EDUCATION"] + PAY_STATUS + BILL_AMT + PAY_AMT
AUDIT_COLUMNS = PROTECTED + ["EDUCATION"]

EDUCATION_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
SEX_LABELS = {1: "Male", 2: "Female"}
MARRIAGE_LABELS = {1: "Married", 2: "Single", 3: "Other"}
AGE_BINS = [20, 30, 40, 50, 80]
AGE_LABELS = ["21-30", "31-40", "41-50", "51+"]

# --- Score scale (documented convention of this project, not a bureau score) -------------------
SCORE_BASE = 600      # score at SCORE_BASE_ODDS good:bad
SCORE_BASE_ODDS = 10  # 10:1 good:bad, i.e. a default probability of about 9 %
SCORE_PDO = 40        # points to double the good:bad odds
SCORE_MIN, SCORE_MAX = 300, 850

# --- Decision policy ------------------------------------------------------------------------
# Expected-cost rule with three actions. All values are ILLUSTRATIVE assumptions fixed in advance,
# expressed in units of the margin earned on a good customer. They are not measured from the data.
COST_DEFAULT = 4.0   # loss when an approved customer defaults
COST_LOST_GOOD = 1.0  # margin lost when a good customer is declined
COST_REVIEW = 0.5    # cost of a manual review
# Approve when p * COST_DEFAULT is the cheapest action; decline when (1-p) * COST_LOST_GOOD is.
APPROVE_BELOW = COST_REVIEW / COST_DEFAULT
DECLINE_FROM = 1.0 - COST_REVIEW / COST_LOST_GOOD

ACTION_LABELS = {"approve": "Approve", "review": "Manual review", "decline": "Decline"}
