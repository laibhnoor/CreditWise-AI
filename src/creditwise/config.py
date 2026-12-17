"""Central configuration: paths, seeds and column definitions.

Everything that more than one notebook (or, later, the FastAPI backend) needs
lives here so there is a single source of truth.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20          # held out until the very end (notebook 04)
VAL_SIZE = 0.20           # fraction of the *whole* dataset used for validation
CV_FOLDS = 5

# ----------------------------------------------------------------------------
# MLflow
# ----------------------------------------------------------------------------
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()
MLFLOW_EXPERIMENT = "creditwise-ai"
REGISTERED_MODEL_NAME = "creditwise-default-model"

# ----------------------------------------------------------------------------
# Columns (standardised names; see data.py for how raw names are mapped)
# ----------------------------------------------------------------------------
TARGET = "default"

PAY_STATUS_COLS = [f"PAY_{i}" for i in range(1, 7)]     # PAY_1 = most recent month (Sept 2005)
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]       # BILL_AMT1 = most recent statement
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]     # PAY_AMT1 = most recent payment

RAW_FEATURES = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + PAY_STATUS_COLS + BILL_COLS + PAY_AMT_COLS
)

CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]

# Protected / sensitive attributes. They are kept for fairness auditing.
# Whether they are used as model inputs is a deliberate choice: see notebook 02.
SENSITIVE_FEATURES = ["SEX", "AGE", "MARRIAGE", "EDUCATION"]

# Human-readable labels, reused by SHAP explanations and later by the API/UI.
FEATURE_LABELS = {
    "LIMIT_BAL": "Credit limit",
    "SEX": "Sex",
    "EDUCATION": "Education",
    "MARRIAGE": "Marital status",
    "AGE": "Age",
    **{f"PAY_{i}": f"Repayment status, {i} month(s) ago" for i in range(1, 7)},
    **{f"BILL_AMT{i}": f"Bill amount, {i} month(s) ago" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"Amount paid, {i} month(s) ago" for i in range(1, 7)},
    "months_delayed": "Number of months with a late payment",
    "max_delay": "Longest payment delay (months)",
    "recent_delay": "Late on the most recent payment",
    "avg_bill": "Average bill amount",
    "avg_payment": "Average payment amount",
    "utilization_recent": "Credit utilisation (latest bill / limit)",
    "utilization_avg": "Average credit utilisation",
    "payment_ratio_recent": "Latest payment as share of previous bill",
    "payment_ratio_avg": "Total paid as share of total billed",
    "bill_trend": "Change in bill over 6 months (relative to limit)",
    "zero_payment_months": "Months with no payment",
}

CODEBOOK = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
    "PAY_x": {
        -2: "No consumption / no bill",
        -1: "Paid in full",
        0: "Revolving credit (minimum paid)",
        "1..9": "Payment delayed by N months (9 = 9+ months)",
    },
}
