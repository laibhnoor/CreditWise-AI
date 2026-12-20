# CreditWise AI: Intelligent Credit Risk Assessment System

Estimates a borrower's **probability of default** from financial and repayment history, assigns a **risk band** and explains the prediction with **SHAP**.

Phase 1 (this folder): the machine-learning pipeline as Jupyter notebooks.
Phase 2 (next): FastAPI + PostgreSQL backend, React dashboard, Docker.

> **Project rule:** no metric in this project is assumed or invented. Every number comes from running the notebooks on the real dataset.

## What this project is about
Lenders need to know how likely an applicant is to miss payments. CreditWise AI takes an applicant's profile and 6 months of billing and repayment history and returns:
1. a **probability of default**,
2. a **risk band** (Low / Medium / High),
3. the **top reasons** behind the score, using SHAP explainable AI.

It is built on the public UCI "Default of Credit Card Clients" dataset: **30,000 clients, 23 raw features, 22.1% defaulted**, no missing values (35 duplicate rows, 345 rows with undocumented EDUCATION codes and 54 with undocumented MARRIAGE codes, all handled in cleaning).

![Default rate: the classes are imbalanced](docs/images/01_target_distribution.png)

The strongest signal is recent repayment behaviour: `PAY_1` (status last month) has the highest correlation with default (Spearman 0.29).

![Default rate by repayment status](docs/images/01_pay_status.png)

## How it works
```
raw applicant fields -> cleaning + 11 engineered features -> model -> probability -> risk band
                                                                   \-> SHAP -> top-5 reasons
```
- Data split 60/20/20 (train / validation / test), stratified. The test set is used **once**, at the end.
- Four models were tuned with cross-validation and compared against a dummy baseline: Logistic Regression, Decision Tree, Random Forest, XGBoost.
- The primary metric is **PR-AUC**, because only 22% of clients default and plain accuracy would be misleading.
- `SEX` is excluded from the model inputs. It is kept only for the fairness audit.

## Models trained and results
Validation-set results (the test set was not used to choose a model):

| Model | CV PR-AUC | Validation PR-AUC | Validation ROC-AUC | Search time |
|---|---|---|---|---|
| Dummy baseline | n/a | 0.221 | n/a | n/a |
| Logistic Regression | 0.515 | 0.508 | 0.756 | 44 s |
| Decision Tree | 0.540 | 0.528 | 0.769 | 53 s |
| **Random Forest (selected)** | **0.567** | **0.557** | **0.781** | 32 min |
| XGBoost | 0.566 | 0.561 | 0.787 | 2 min |

![ROC and precision-recall curves on validation data](docs/images/03_roc_pr_validation.png)

### The best model: Random Forest
XGBoost scored 0.004 higher on validation PR-AUC, but that is inside the pre-set 0.005 tolerance. The selection rule, fixed before training, says: *best validation PR-AUC; if models are within 0.005, pick the simpler one.* Random Forest is simpler than XGBoost, and XGBoost overfits more (train PR-AUC 0.69 against 0.56 on validation).

Chosen hyperparameters: 413 trees, max depth 6, min samples per leaf 7, max features 0.5. No resampling (SMOTE or class weights) was needed.

![Train vs validation score per model](docs/images/03_overfitting_check.png)

### Final test-set results (evaluated once)
| Metric | Value |
|---|---|
| PR-AUC | **0.558** (baseline 0.221) |
| ROC-AUC | **0.780** |
| Precision | 0.549 |
| Recall | 0.540 |
| F1 | 0.544 |
| Decision threshold | 0.2991 (F1-optimal) |

Test results match validation results (PR-AUC 0.557 vs 0.558), so there is no sign of overfitting to the validation set. At the chosen threshold the test confusion matrix is 4,084 true negatives, 589 false positives, 611 false negatives and 716 true positives.

![Test-set confusion matrix, ROC and PR curves](docs/images/04_test_evaluation.png)

Risk bands use the probability: **Low** below 0.149, **Medium** 0.149 to 0.299, **High** from 0.299.

![Threshold tuning](docs/images/04_threshold_tuning.png)
![Calibration](docs/images/04_calibration.png)

## Explainable AI (SHAP)
Every prediction comes with the factors that pushed it up or down. Globally, recent repayment behaviour dominates:

![Global feature importance (mean |SHAP|)](docs/images/04_shap_global_importance.png)
![SHAP beeswarm](docs/images/04_shap_beeswarm.png)
![Explanation for the highest-risk applicant](docs/images/04_shap_waterfall_highest.png)

The API returns the top 5 factors per applicant and the dashboard draws them as bars.

## Limitations and fairness
- **Recall is 0.54:** about 46% of real defaulters are not flagged at this threshold. The threshold is a business choice (a cost-based option with an assumed 5:1 cost ratio is in notebook 04).
- **The fairness audit found real gaps** between groups on the test set: recall gap 0.37 across EDUCATION, 0.22 across MARRIAGE and 0.14 across AGE groups; SEX is near zero (0.0009). Small groups may explain part of this. Use the score as decision support, not as an automatic decision.
- SHAP shows what the model relied on. It does not prove cause and effect.
- The model was trained on one dataset (Taiwan, 2005). It has not been validated on other populations or periods.

## Project structure
```
creditwise-ai/
├── data/
│   ├── raw/                  <- put the dataset here
│   └── processed/            <- train/val/test splits (created by notebook 02)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_feature_engineering.ipynb
│   ├── 03_model_development.ipynb
│   ├── 04_evaluation_explainability.ipynb
│   └── 05_mlops_mlflow.ipynb
├── src/creditwise/           <- shared code, reused later by the FastAPI backend
│   ├── config.py             paths, seed, column definitions, feature labels
│   ├── data.py               dataset loader (UCI .xls / Kaggle .csv / ucimlrepo)
│   ├── features.py           cleaning, feature engineering, preprocessing pipeline
│   ├── evaluation.py         metrics, threshold tuning, risk bands, fairness metrics
│   ├── explain.py            SHAP explainer (works for all 4 models, calibrated or not)
│   └── tracking.py           MLflow set-up
├── models/                   <- final model + metadata (created by notebook 04)
├── reports/figures/          <- all plots, saved automatically
└── requirements.txt
```

## Setup
```bash
cd creditwise-ai
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the dataset (pick one)
1. **Recommended:** download the zip from the [UCI repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) and put `default of credit card clients.xls` in `data/raw/`.
2. Put the Kaggle copy `UCI_Credit_Card.csv` in `data/raw/`.
3. Leave `data/raw/` empty: notebook 01 downloads it automatically via `ucimlrepo`.

## Run
```bash
jupyter lab
```
Run the notebooks **in order** (01 → 05); each one reads what the previous one saved.

| Notebook | What it does | Saves |
|---|---|---|
| 01 Exploration | data quality, undocumented codes, class imbalance, feature vs default | `reports/01_eda_findings.json` |
| 02 Preprocessing | cleaning, 11 engineered features, sensitive-attribute policy, stratified 60/20/20 split | `data/processed/*` |
| 03 Model development | dummy baseline, feature-engineering & imbalance experiments, tuned LR / DT / RF / XGBoost, selection | `models/candidates/*`, `reports/model_comparison.csv` |
| 04 Evaluation & explainability | calibration, threshold tuning, risk bands, **one-time test evaluation**, fairness audit, SHAP | `models/creditwise_model.joblib`, `models/model_metadata.json` |
| 05 MLOps | MLflow logging, Model Registry, `champion` alias, promotion rule, reload check | `mlflow.db`, `mlruns/` |

**Runtime:** notebook 03 is the slow one (hyperparameter search). `N_ITER` at the top controls it; lower it for a quick first pass.

**MLflow UI:** from the project root run `mlflow ui --backend-store-uri sqlite:///mlflow.db` and open http://127.0.0.1:5000

## Key design decisions
* **One pipeline from raw input to probability.** Cleaning and feature engineering are scikit-learn transformers, so the saved model accepts raw applicant fields. No train/serve skew when the API is built.
* **Leakage control.** Scalers are fitted on training data only; SMOTE runs inside CV folds; the test set is touched once.
* **PR-AUC as the primary metric**, because the target is imbalanced. Every model is compared against a dummy baseline.
* **Selection rule fixed in advance:** best validation PR-AUC; within 0.005, prefer the simpler model.
* **Threshold is a business decision:** F1-optimal or cost-based (the cost ratio is an explicit assumption).
* **Sensitive attributes:** `SEX` is excluded from model inputs by default (setting in notebook 02); all sensitive attributes are kept for the fairness audit.

## API (Phase 2, step 1)
```bash
# from the project root, with the venv active (PowerShell: $env:PYTHONPATH="src")
PYTHONPATH=src uvicorn api.main:app --reload
```
Docs at http://127.0.0.1:8000/docs. Endpoints: `GET /health`, `GET /model-info`, `POST /predict` (probability, risk band, top-5 SHAP factors), `POST /predict/batch`.
Tests: `python -m pytest tests`. Needs `models/` and `data/processed/train.parquet` (SHAP background) from the notebooks.

## Database + dashboard (Phase 2, steps 2-3)
```bash
docker compose up -d db                       # PostgreSQL (optional; without it the API uses a local SQLite file)
export DATABASE_URL=postgresql+psycopg2://creditwise:creditwise@localhost:5440/creditwise
PYTHONPATH=src uvicorn api.main:app --reload  # API on :8000, creates the `predictions` table on startup
cd frontend && npm install && npm run dev     # dashboard on http://localhost:5173
```
Every `/predict` call is saved (applicant, probability, band, SHAP factors, model version). Read it back with `GET /predictions`, `GET /predictions/{id}`, `GET /stats`.

## Docker (Phase 2, step 4)
```bash
docker compose up -d --build     # db + api + dashboard
```
Dashboard http://localhost:8080 · API docs http://localhost:8000/docs · Postgres on host port 5440.
`models/` and `data/processed/` are mounted read-only into the API container (they are gitignored), so run notebooks 02-04 first.
`api/requirements.txt` pins the library versions the model was saved with.
