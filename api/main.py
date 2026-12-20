"""CreditWise AI scoring API.  Run:  uvicorn api.main:app --reload"""
import json
import os
import logging
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select

from creditwise import config
from creditwise.evaluation import assign_risk_band
from creditwise.explain import CreditExplainer

from .db import PredictionRecord, SessionLocal, init_db
from .schemas import Applicant, BatchRequest, Prediction

log = logging.getLogger("creditwise.api")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = config.MODELS_DIR / "creditwise_model.joblib"
    meta_path = config.MODELS_DIR / "model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise RuntimeError("Model files missing in models/. Run notebooks 03-04 first.")
    init_db()
    state["model"] = joblib.load(model_path)
    state["meta"] = json.loads(meta_path.read_text())
    state["explainer"] = None
    train = config.DATA_PROCESSED / "train.parquet"
    if train.exists():
        bg = pd.read_parquet(train).drop(columns=[config.TARGET])[state["meta"]["input_features"]]
        state["explainer"] = CreditExplainer(state["model"], bg)
    else:
        log.warning("train.parquet not found: predictions will have no SHAP factors.")
    yield
    state.clear()


app = FastAPI(title="CreditWise AI", version="0.2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(","),
                   allow_methods=["*"], allow_headers=["*"])


def _frame(applicants: list[Applicant]) -> pd.DataFrame:
    cols = state["meta"]["input_features"]
    return pd.DataFrame([a.model_dump() for a in applicants])[cols]


def _score(X: pd.DataFrame, explain: bool) -> list[Prediction]:
    meta = state["meta"]
    proba = state["model"].predict_proba(X)[:, 1]
    bands = assign_risk_band(proba, meta["risk_bands"]["low_below"], meta["risk_bands"]["high_from"])
    out = []
    for i, p in enumerate(proba):
        factors = []
        if explain and state["explainer"] is not None:
            factors = state["explainer"].top_factors(X.iloc[[i]], k=5)
        out.append(Prediction(
            probability_of_default=float(p), risk_band=str(bands[i]),
            decision_threshold=meta["decision_threshold"], flagged=bool(p >= meta["decision_threshold"]),
            top_factors=factors, model_name=meta["model_name"], model_created_at=meta["created_at"],
        ))
    return out


@app.get("/health")
def health():
    return {"status": "ok", "model": state["meta"]["model_name"], "explanations": state["explainer"] is not None}


@app.get("/model-info")
def model_info():
    m = state["meta"]
    return {k: m[k] for k in ("model_name", "decision_threshold", "risk_bands", "threshold_policy",
                              "test_metrics", "fairness_gaps", "created_at", "environment")}


@app.post("/predict", response_model=Prediction)
def predict(applicant: Applicant):
    try:
        pred = _score(_frame([applicant]), explain=True)[0]
    except Exception as e:
        log.exception("prediction failed")
        raise HTTPException(500, f"Prediction failed: {e}")
    with SessionLocal() as db:
        rec = PredictionRecord(applicant=applicant.model_dump(), probability=pred.probability_of_default,
                               risk_band=pred.risk_band, flagged=pred.flagged, threshold=pred.decision_threshold,
                               factors=[f.model_dump() for f in pred.top_factors],
                               model_name=pred.model_name, model_created_at=pred.model_created_at)
        db.add(rec)
        db.commit()
        pred.id = rec.id
    return pred


def _rec(r: PredictionRecord) -> dict:
    return {"id": r.id, "created_at": r.created_at.isoformat(), "applicant": r.applicant,
            "probability_of_default": r.probability, "risk_band": r.risk_band, "flagged": r.flagged,
            "decision_threshold": r.threshold, "top_factors": r.factors,
            "model_name": r.model_name, "model_created_at": r.model_created_at}


@app.get("/predictions")
def list_predictions(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    with SessionLocal() as db:
        rows = db.scalars(select(PredictionRecord).order_by(PredictionRecord.id.desc()).limit(limit).offset(offset))
        total = db.scalar(select(func.count(PredictionRecord.id)))
        return {"total": total, "items": [_rec(r) for r in rows]}


@app.get("/predictions/{pid}")
def get_prediction(pid: int):
    with SessionLocal() as db:
        r = db.get(PredictionRecord, pid)
        if r is None:
            raise HTTPException(404, "Prediction not found")
        return _rec(r)


@app.get("/stats")
def stats():
    with SessionLocal() as db:
        by_band = dict(db.execute(select(PredictionRecord.risk_band, func.count()).group_by(PredictionRecord.risk_band)).all())
        total = sum(by_band.values())
        avg = db.scalar(select(func.avg(PredictionRecord.probability)))
        flagged = db.scalar(select(func.count()).where(PredictionRecord.flagged.is_(True)))
    return {"total": total, "by_band": {b: by_band.get(b, 0) for b in ("Low", "Medium", "High")},
            "avg_probability": avg, "flagged": flagged}


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    return _score(_frame(req.applicants), explain=False)
