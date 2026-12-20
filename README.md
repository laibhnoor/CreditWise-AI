# CreditWise AI: Intelligent Credit Risk Assessment System

Estimates a borrower's **probability of default** from financial and repayment history, assigns a **risk band** and explains the prediction with **SHAP**.

Phase 1 (this folder): the machine-learning pipeline as Jupyter notebooks.
Phase 2 (next): FastAPI + PostgreSQL backend, React dashboard, Docker.

> **Project rule:** no metric in this project is assumed or invented. Every number comes from running the notebooks on the real dataset.

## What this project does (in plain words)
A bank wants to know: *"If we give this person a credit card, how likely are they to stop paying?"*

You enter an applicant's details and their last 6 months of bills and payments. The system answers three things:
1. **A probability of default.** For example, 66% means the model thinks there is a 66% chance this person will miss payments.
2. **A risk band:** Low, Medium or High, so a human can read the result quickly.
3. **The reasons.** Which facts pushed the score up or down (this is the "explainable AI" part).

The model learned from a public dataset of **30,000 real credit card clients** (UCI, Taiwan, 2005). **22 out of every 100** of them defaulted.

## The dashboard
![CreditWise dashboard](docs/images/dashboard.png)

What you are looking at, from top to bottom:

| Part of the screen | What it means |
|---|---|
| **Top tiles** | How many applicants have been assessed so far, how many were Low / Medium / High risk, and the average default probability. |
| **Applicant form (left)** | Where you type the applicant: credit limit, age, and for each of the last 6 months the repayment status, the bill and the amount paid. Repayment status: `0` = paid the minimum, `-1` = paid in full, `1-9` = that many months late. |
| **Result (right)** | The answer. Here **66.1% probability of default**, **High risk**, "Flagged for review" because it is above the cut-off of 29.9%. |
| **Top factors** | The reasons. Each red bar is something that **raised** this person's risk, and a longer bar means a bigger effect. Here the biggest reason is being 2 months late last month, followed by being late on the latest payment and having 3 late months in total. Green bars (not shown here) would be things that lowered the risk. |
| **Model box** | Which model made the decision and how good it is (explained below). It also reminds you the score is decision support, not an automatic decision. |
| **Recent assessments** | Every assessment is saved in the database, newest first. This is the audit trail. |

## How it works
```
applicant details -> cleaning + extra calculated features -> Random Forest model -> probability -> Low / Medium / High
                                                                      \-> SHAP -> the reasons shown in "Top factors"
```
- The data is split into three parts: 60% to **train** the models, 20% to **choose** between them, and 20% **test** kept locked away until the very end (used once) to get an honest final score.
- Four kinds of models were trained and compared: Logistic Regression, Decision Tree, Random Forest and XGBoost.
- The `SEX` column is **not** used by the model, to avoid sex-based decisions. It is only used afterwards to check fairness.

## The data: how many people default?
![Default rate](docs/images/01_target_distribution.png)

**How to read it:** the tall bar is people who paid, the short bar is people who defaulted (22%). Because defaulters are the minority, a lazy model that says "nobody defaults" would be right 78% of the time and still be useless. That is why we judge models with **PR-AUC** (a score that rewards actually catching defaulters) instead of plain accuracy. A model that guesses at random scores **0.22** on it, which is our "no skill" baseline. Higher is better, and 1.0 is perfect.

## Which model is best?
| Model | Validation PR-AUC (higher = better) | Validation ROC-AUC |
|---|---|---|
| Random guessing (baseline) | 0.221 | n/a |
| Logistic Regression | 0.508 | 0.756 |
| Decision Tree | 0.528 | 0.769 |
| **Random Forest (chosen)** | **0.557** | **0.781** |
| XGBoost | 0.561 | 0.787 |

![Model comparison](docs/images/03_roc_pr_validation.png)

**How to read it:** each coloured line is one model. On both charts, **a line that sits higher and further out is better**. All four models clearly beat the dashed "guessing" line, and Random Forest and XGBoost are the best and almost identical.

**Why Random Forest and not XGBoost, which scored 0.004 higher?** We decided the rule *before* training: if two models are within 0.005 of each other, pick the simpler one, because it is easier to explain and less likely to be memorising the training data. XGBoost showed more signs of that (0.69 on training data vs 0.56 on validation).

## How good is the final model? (test results)
Measured once, on the 6,000 clients the model had never seen:

| Measure | Result | In plain words |
|---|---|---|
| PR-AUC | **0.558** | About 2.5x better than guessing (0.221). |
| ROC-AUC | **0.780** | If you pick one defaulter and one non-defaulter at random, the model ranks the defaulter as riskier 78% of the time. |
| Recall | **54%** | It catches about 54 of every 100 real defaulters. |
| Precision | **55%** | When it raises a flag, it is right about 55% of the time. |

The test results match the validation results (0.558 vs 0.557), so the model is not just memorising.

![Test results](docs/images/04_test_evaluation.png)

**How to read it:** the left box is the **confusion matrix**, a scorecard of right and wrong calls on 6,000 people:

| | Model said "no default" | Model said "default" |
|---|---|---|
| **Actually paid** | 4,084 correct | 589 false alarms |
| **Actually defaulted** | 611 missed | 716 caught |

The two curves on the right are the same ROC and PR charts as above, now for the final model on the test data.

**Risk bands** come from the probability: **Low** below 15%, **Medium** 15% to 30%, **High** 30% and above.

## Why did the model say that? (SHAP explainable AI)
A score alone is not enough: a lender needs reasons. We use **SHAP**, which measures how much each fact pushed one person's score up or down.

![Most important factors overall](docs/images/04_shap_global_importance.png)

**How to read it:** this is the model's overall view across all clients. A longer bar means that fact matters more to the model. By far the most important is **whether the person paid on time last month**, followed by how long and how often they have been late. Credit limit and bill size matter much less.

![Explanation for one applicant](docs/images/04_shap_waterfall_highest.png)

**How to read it:** this explains **one** applicant, the client the model rated highest risk (85.2%, and they really did default). Read it from the bottom up. It starts at the model's **average prediction, 23%** (bottom axis). Each bar then adds to the score until it reaches **85.2%** at the top. Every bar here is red, meaning every fact pushed the risk up.

The labels on the left are the internal column names: `PAY_1` = how late the last payment was (the biggest push, +23 points), `months_delayed` = how many months were late, `max_delay` = the longest delay, and `recent_delay` = late on the latest payment. The number next to each name is the applicant's value for it (the model works with rescaled numbers). A blue bar would mean a fact that lowered the risk. This is the same idea as the "Top factors" bars in the dashboard.

## Limitations and fairness
- **It misses about 46% of real defaulters** at the chosen cut-off. The cut-off is a business decision: lowering it catches more defaulters but raises more false alarms. Notebook 04 has a cost-based option, which assumes a missed defaulter costs 5x a false alarm. That 5x is an assumption, not a measurement.
- **The fairness check found unequal results between groups.** Recall differs by 0.37 between education groups, 0.22 between marital-status groups and 0.14 between age groups. Between sexes the gap is almost zero (0.0009). Small groups may explain part of the difference. This is why the score should support a human decision, not replace it.
- SHAP shows what the model used, not what *causes* default.
- The data is from one country and one year (Taiwan, 2005). It has not been tested elsewhere.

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
