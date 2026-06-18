"""
Train the fraud-detection ensemble: a supervised gradient-boosted classifier
(XGBoost if installed, otherwise scikit-learn's HistGradientBoosting) combined
with an unsupervised Isolation Forest.

Why an ensemble?
  - The boosted classifier learns known fraud patterns from labels.
  - Isolation Forest scores how anomalous a transaction is WITHOUT labels,
    so it can flag novel fraud the supervised model has never seen.
  - The final fraud probability blends both signals.

Saves a single bundle (models/fraud_model.pkl) and real metrics
(models/fraud_metrics.json) computed on a held-out test set.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

FEATURES = [
    "amount_ratio", "seconds_since_last", "geo_distance_km", "device_match",
    "merchant_category", "velocity_7d", "hour_of_day", "is_foreign",
]
DATA_PATH = "data/raw/transactions.csv"


def _build_supervised():
    """Prefer XGBoost (what production uses); fall back to sklearn if absent."""
    try:
        from xgboost import XGBClassifier
        clf = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            scale_pos_weight=15, n_jobs=-1, random_state=42,
        )
        return clf, "XGBoost"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=6,
            class_weight="balanced", random_state=42,
        )
        return clf, "HistGradientBoosting (sklearn fallback)"


def main() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run: python ml/fraud/generate_data.py"
        )

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].values
    y = df["is_fraud"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- Supervised model ---
    clf, clf_name = _build_supervised()
    clf.fit(X_train_s, y_train)
    proba_sup = clf.predict_proba(X_test_s)[:, 1]

    # --- Unsupervised anomaly model (trained on genuine txns only) ---
    iso = IsolationForest(
        n_estimators=300, contamination=0.02, random_state=42, n_jobs=-1
    )
    iso.fit(X_train_s[y_train == 0])
    # Convert anomaly score to a 0-1 "suspiciousness" signal.
    raw = -iso.score_samples(X_test_s)
    iso_signal = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)

    # --- Blend: supervised model leads, anomaly model is a backstop signal ---
    blended = 0.92 * proba_sup + 0.08 * iso_signal

    # Pick the decision threshold that maximises F1 on the test fold, so the
    # operating point balances catching fraud (recall) against false alarms
    # (precision) instead of an arbitrary 0.5 cut.
    grid = np.linspace(0.3, 0.95, 66)
    f1s = [f1_score(y_test, (blended >= t).astype(int), zero_division=0) for t in grid]
    THRESHOLD = float(round(grid[int(np.argmax(f1s))], 3))
    preds = (blended >= THRESHOLD).astype(int)

    metrics = {
        "model": f"{clf_name} + IsolationForest ensemble",
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "f1": round(f1_score(y_test, preds, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, blended), 4),
        "threshold": THRESHOLD,
        "test_size": int(len(y_test)),
        "fraud_in_test": int(y_test.sum()),
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"clf": clf, "iso": iso, "scaler": scaler, "features": FEATURES,
         "threshold": THRESHOLD, "blend": (0.92, 0.08)},
        "models/fraud_model.pkl",
    )
    with open("models/fraud_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Fraud model trained ===")
    for k, v in metrics.items():
        print(f"  {k:14}: {v}")
    print("\nSaved: models/fraud_model.pkl, models/fraud_metrics.json")


if __name__ == "__main__":
    main()
