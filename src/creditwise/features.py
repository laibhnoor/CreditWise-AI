"""Data cleaning, feature engineering and the preprocessing pipeline.

Everything here is implemented as scikit-learn transformers, so the final
model is a single Pipeline that accepts *raw applicant fields* and returns a
probability. That same object can be loaded by the FastAPI backend later:
there is no separate "preprocessing script" that can drift out of sync.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

ENGINEERED_FEATURES = [
    "months_delayed",
    "max_delay",
    "recent_delay",
    "avg_bill",
    "avg_payment",
    "utilization_recent",
    "utilization_avg",
    "payment_ratio_recent",
    "payment_ratio_avg",
    "bill_trend",
    "zero_payment_months",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix undocumented category codes (documented in notebook 01).

    * EDUCATION: codes 0, 5, 6 are not in the codebook -> 4 ("Other")
    * MARRIAGE:  code 0 is not in the codebook        -> 3 ("Other")
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]), 4)
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]), 3)
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add behavioural features. Purely row-wise, so no leakage across rows."""
    df = df.copy()
    pay = df[config.PAY_STATUS_COLS]
    bills = df[config.BILL_COLS]
    paid = df[config.PAY_AMT_COLS]
    limit = df["LIMIT_BAL"].clip(lower=1)

    df["months_delayed"] = (pay > 0).sum(axis=1)
    df["max_delay"] = pay.max(axis=1).clip(lower=0)
    df["recent_delay"] = (df["PAY_1"] > 0).astype(int)

    df["avg_bill"] = bills.mean(axis=1)
    df["avg_payment"] = paid.mean(axis=1)

    df["utilization_recent"] = df["BILL_AMT1"] / limit
    df["utilization_avg"] = bills.mean(axis=1) / limit

    # PAY_AMTk is the payment made against the statement BILL_AMT(k+1).
    prev_bill = df["BILL_AMT2"].clip(lower=0)
    df["payment_ratio_recent"] = np.where(prev_bill > 0, df["PAY_AMT1"] / prev_bill.replace(0, 1), 1.0)
    owed = df[[f"BILL_AMT{i}" for i in range(2, 7)]].clip(lower=0).sum(axis=1)
    paid_sum = df[[f"PAY_AMT{i}" for i in range(1, 6)]].sum(axis=1)
    df["payment_ratio_avg"] = np.where(owed > 0, paid_sum / owed.replace(0, 1), 1.0)
    df[["payment_ratio_recent", "payment_ratio_avg"]] = df[
        ["payment_ratio_recent", "payment_ratio_avg"]
    ].clip(0, 2)

    df["bill_trend"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / limit
    df["zero_payment_months"] = (paid == 0).sum(axis=1)
    return df


class CreditFeatureBuilder(BaseEstimator, TransformerMixin):
    """clean() + optional engineer() + optional removal of columns.

    Parameters
    ----------
    add_engineered : bool
        Add the behavioural features from `engineer()`.
    drop_columns : tuple[str, ...]
        Columns to exclude from the model (e.g. ("SEX",) for a fairness choice).
    """

    def __init__(self, add_engineered: bool = True, drop_columns: tuple = ()):
        self.add_engineered = add_engineered
        self.drop_columns = drop_columns

    def fit(self, X, y=None):
        out = self._build(X)
        self.feature_names_out_ = list(out.columns)
        return self

    def _build(self, X: pd.DataFrame) -> pd.DataFrame:
        X = clean(X[config.RAW_FEATURES])
        if self.add_engineered:
            X = engineer(X)
        return X.drop(columns=list(self.drop_columns), errors="ignore")

    def transform(self, X):
        return self._build(X)[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


def build_column_transformer(columns: list[str]) -> ColumnTransformer:
    """One-hot encode the nominal categories, scale everything else.

    Scaling only matters for Logistic Regression; tree models are unaffected,
    but one shared preprocessor keeps the comparison between models fair.
    PAY_x status codes are ordinal (-2 .. 9) and stay numeric.
    """
    cats = [c for c in config.CATEGORICAL_FEATURES if c in columns]
    nums = [c for c in columns if c not in cats]
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
            ("num", StandardScaler(), nums),
        ],
        verbose_feature_names_out=False,
    )


def build_preprocessor(add_engineered: bool = True, drop_columns: tuple = ()):
    """Return (feature_builder, column_transformer) ready to drop into a Pipeline."""
    fb = CreditFeatureBuilder(add_engineered=add_engineered, drop_columns=drop_columns)
    cols = [c for c in config.RAW_FEATURES if c not in drop_columns]
    if add_engineered:
        cols += ENGINEERED_FEATURES
    return fb, build_column_transformer(cols)
