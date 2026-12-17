# CreditWise AI: Intelligent Credit Risk Assessment System

Estimates a borrower's **probability of default** from financial and repayment history, assigns a **risk band** and explains the prediction with **SHAP**.

Phase 1 (this folder): the machine-learning pipeline as Jupyter notebooks.
Phase 2 (next): FastAPI + PostgreSQL backend, React dashboard, Docker.

> **Project rule:** no metric in this project is assumed or invented. Every number comes from running the notebooks on the real dataset.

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
