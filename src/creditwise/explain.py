"""SHAP explanations for the CreditWise model.

Works with any of the four candidate models, whether or not the final model
has been wrapped in a CalibratedClassifierCV (ensemble=False). Isotonic /
sigmoid calibration is monotonic, so it rescales the probability but does not
change which factors push a prediction up or down: explaining the
uncalibrated base model is the standard, honest approach.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config


def unwrap_pipeline(model) -> Pipeline:
    """Return the underlying sklearn Pipeline (feature builder -> preprocessor -> estimator)."""
    if isinstance(model, CalibratedClassifierCV):
        inner = model.calibrated_classifiers_
        if len(inner) != 1:
            raise ValueError("Use CalibratedClassifierCV(ensemble=False) so there is one base model to explain.")
        model = inner[0].estimator
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected a Pipeline, got {type(model).__name__}")
    return model


def source_feature(transformed_name: str) -> str:
    """Map a one-hot column such as 'EDUCATION_2' back to 'EDUCATION'."""
    for cat in config.CATEGORICAL_FEATURES:
        if transformed_name.startswith(f"{cat}_"):
            return cat
    return transformed_name


class CreditExplainer:
    def __init__(self, model, background: pd.DataFrame, max_background: int = 100,
                 random_state: int = config.RANDOM_STATE):
        self.pipeline = unwrap_pipeline(model)
        self.prep = self.pipeline[:-1]
        self.estimator = self.pipeline[-1]
        self.feature_names = list(self.prep.get_feature_names_out())

        bg = background.sample(min(max_background, len(background)), random_state=random_state)
        bg_t = self.prep.transform(bg)

        if isinstance(self.estimator, LogisticRegression):
            self.explainer = shap.LinearExplainer(self.estimator, bg_t)
            self.units = "log-odds"
        else:
            # Interventional TreeSHAP against a background sample.
            self.explainer = shap.TreeExplainer(self.estimator, data=bg_t,
                                                feature_perturbation="interventional",
                                                model_output="raw")
            self.units = "log-odds" if type(self.estimator).__name__.startswith("XGB") else "probability"

    # ------------------------------------------------------------------
    def explain(self, X_raw: pd.DataFrame) -> shap.Explanation:
        """SHAP values on the model's (transformed) input features."""
        X_t = self.prep.transform(X_raw)
        exp = self.explainer(X_t)
        values, base = exp.values, exp.base_values
        if values.ndim == 3:                      # sklearn trees: (n, features, classes)
            values, base = values[:, :, 1], np.asarray(base)[:, 1] if np.ndim(base) == 2 else base
        return shap.Explanation(values=values, base_values=base,
                                data=np.asarray(X_t), feature_names=self.feature_names)

    def explain_grouped(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """SHAP values summed back to the original (pre one-hot) features."""
        exp = self.explain(X_raw)
        df = pd.DataFrame(exp.values, columns=self.feature_names, index=X_raw.index)
        return df.T.groupby(source_feature).sum().T

    def top_factors(self, applicant: pd.DataFrame, k: int = 5) -> list[dict]:
        """Human-readable top-k drivers for a single applicant (one-row DataFrame)."""
        if len(applicant) != 1:
            raise ValueError("Pass exactly one applicant row.")
        contrib = self.explain_grouped(applicant).iloc[0]
        built = self.pipeline[0].transform(applicant).iloc[0]
        order = contrib.abs().sort_values(ascending=False).index[:k]
        return [
            {
                "feature": f,
                "label": config.FEATURE_LABELS.get(f, f),
                "value": _py(built.get(f, applicant.iloc[0].get(f))),
                "contribution": float(contrib[f]),
                "direction": "increases risk" if contrib[f] > 0 else "decreases risk",
            }
            for f in order
        ]


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v
