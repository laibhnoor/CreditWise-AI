"""Metrics, threshold selection and risk bands."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Threshold-free metrics + metrics at a given decision threshold."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-7, 1 - 1e-7)),
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "flagged_rate": pred.mean(),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def threshold_table(y_true, proba, cost_fn: float = 5.0, cost_fp: float = 1.0,
                    grid: np.ndarray | None = None) -> pd.DataFrame:
    """Precision, recall, F1 and expected cost for a grid of thresholds."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    rows = []
    for t in grid:
        pred = proba >= t
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = int(np.sum(~pred & (y_true == 1)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({
            "threshold": t, "precision": prec, "recall": rec, "f1": f1,
            "flagged_rate": pred.mean(),
            "cost_per_applicant": (cost_fn * fn + cost_fp * fp) / len(y_true),
        })
    return pd.DataFrame(rows)


def best_f1_threshold(y_true, proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def min_cost_threshold(y_true, proba, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    tab = threshold_table(y_true, proba, cost_fn, cost_fp)
    return float(tab.loc[tab["cost_per_applicant"].idxmin(), "threshold"])


def assign_risk_band(proba, low_cut: float, high_cut: float) -> np.ndarray:
    """Low < low_cut <= Medium < high_cut <= High."""
    proba = np.asarray(proba)
    return np.select([proba < low_cut, proba < high_cut], ["Low", "Medium"], default="High")


def band_report(y_true, proba, low_cut: float, high_cut: float) -> pd.DataFrame:
    bands = assign_risk_band(proba, low_cut, high_cut)
    df = pd.DataFrame({"band": bands, "default": np.asarray(y_true), "proba": np.asarray(proba)})
    out = df.groupby("band").agg(
        applicants=("default", "size"),
        share=("default", lambda s: len(s) / len(df)),
        observed_default_rate=("default", "mean"),
        mean_predicted=("proba", "mean"),
    )
    return out.reindex(["Low", "Medium", "High"]).dropna(how="all")


def group_metrics(y_true, proba, groups: pd.Series, threshold: float) -> pd.DataFrame:
    """Per-group metrics for a basic fairness audit."""
    y_true = pd.Series(np.asarray(y_true), index=groups.index)
    proba = pd.Series(np.asarray(proba), index=groups.index)
    rows = []
    for g, idx in groups.groupby(groups).groups.items():
        yt, pr = y_true.loc[idx], proba.loc[idx]
        pred = (pr >= threshold).astype(int)
        pos = yt.sum()
        neg = len(yt) - pos
        rows.append({
            "group": g,
            "n": len(yt),
            "actual_default_rate": yt.mean(),
            "flagged_rate": pred.mean(),
            "recall": ((pred == 1) & (yt == 1)).sum() / pos if pos else np.nan,
            "fpr": ((pred == 1) & (yt == 0)).sum() / neg if neg else np.nan,
            "roc_auc": roc_auc_score(yt, pr) if 0 < pos < len(yt) else np.nan,
        })
    return pd.DataFrame(rows).set_index("group")
