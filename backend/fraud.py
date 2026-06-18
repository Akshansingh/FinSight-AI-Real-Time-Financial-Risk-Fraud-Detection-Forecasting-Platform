"""
Fraud-detection API router.

Exposes:
  POST /fraud/score   -> fraud probability + decision + top contributing factors
  GET  /fraud/metrics -> held-out test metrics for the trained ensemble

The trained bundle (models/fraud_model.pkl) is produced by
ml/fraud/train_fraud_model.py. The router loads it lazily so the API still
starts even before the model has been trained.
"""

import os
import json
import joblib
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/fraud", tags=["fraud"])

MODEL_PATH = "models/fraud_model.pkl"
METRICS_PATH = "models/fraud_metrics.json"

_bundle = None  # lazy-loaded cache


def _load_bundle():
    global _bundle
    if _bundle is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail="Fraud model not trained. Run: python ml/fraud/train_fraud_model.py",
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class Transaction(BaseModel):
    amount_ratio: float = Field(..., description="Amount / user's historical average")
    seconds_since_last: float = Field(..., description="Seconds since previous transaction")
    geo_distance_km: float = Field(..., description="Distance from home location (km)")
    device_match: int = Field(..., ge=0, le=1, description="1 if known device, else 0")
    merchant_category: int = Field(..., ge=0, description="Encoded merchant category")
    velocity_7d: int = Field(..., ge=0, description="Transactions in the last 7 days")
    hour_of_day: int = Field(..., ge=0, le=23)
    is_foreign: int = Field(..., ge=0, le=1)


# Human-readable explanations for the strongest fraud signals.
_FACTOR_HINTS = {
    "amount_ratio": "transaction much larger than the user's usual spend",
    "geo_distance_km": "transaction far from the user's home location",
    "device_match": "transaction from an unrecognised device",
    "velocity_7d": "unusually high number of recent transactions",
    "seconds_since_last": "very short gap since the previous transaction",
    "hour_of_day": "transaction at an unusual hour",
    "is_foreign": "foreign transaction",
}


@router.post("/score")
def score_transaction(txn: Transaction):
    bundle = _load_bundle()
    clf, iso, scaler, features = (
        bundle["clf"], bundle["iso"], bundle["scaler"], bundle["features"]
    )
    w_sup, w_iso = bundle.get("blend", (0.92, 0.08))
    threshold = bundle.get("threshold", 0.5)

    row = np.array([[getattr(txn, f) for f in features]], dtype=float)
    row_s = scaler.transform(row)

    proba_sup = float(clf.predict_proba(row_s)[0, 1])
    raw = float(-iso.score_samples(row_s)[0])
    iso_signal = 1 / (1 + np.exp(-(raw - 0.5)))  # squash to 0-1
    score = w_sup * proba_sup + w_iso * iso_signal
    is_fraud = score >= threshold

    # Lightweight explanation: rank features by deviation from the training mean.
    means = scaler.mean_
    stds = np.sqrt(scaler.var_) + 1e-9
    z = (row[0] - means) / stds
    order = np.argsort(-np.abs(z))[:3]
    top_factors = [
        {
            "feature": features[i],
            "explanation": _FACTOR_HINTS.get(features[i], features[i]),
            "deviation": round(float(z[i]), 2),
        }
        for i in order
    ]

    return {
        "fraud_probability": round(score * 100, 2),
        "decision": "FRAUD" if is_fraud else "LEGITIMATE",
        "risk_level": "High" if score >= 0.7 else "Medium" if score >= threshold else "Low",
        "supervised_score": round(proba_sup, 4),
        "anomaly_score": round(iso_signal, 4),
        "top_factors": top_factors,
    }


@router.get("/metrics")
def fraud_metrics():
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(
            status_code=503,
            detail="Metrics not found. Run: python ml/fraud/train_fraud_model.py",
        )
    with open(METRICS_PATH) as f:
        return json.load(f)
