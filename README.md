# FinSight AI — Stock Forecasting & Fraud Detection Platform

FinSight AI is a full-stack machine-learning platform with two working ML
services exposed through a single FastAPI backend and a Next.js dashboard:

1. **Stock price forecasting** — an LSTM model predicts the next-day closing
   price for any ticker, using 11 engineered technical indicators.
2. **Real-time fraud detection** — an XGBoost + Isolation Forest ensemble
   scores a transaction's fraud probability and explains the top contributing
   factors.

> Author: **Akshan Singh** · [GitHub](https://github.com/Akshansingh) · [LinkedIn](https://www.linkedin.com/in/akshan-singh-379a23292/)

---

## What's actually implemented (and what isn't)

This README describes only what is in the codebase, so there are no surprises.

**Implemented and runnable**
- LSTM next-day stock forecaster (TensorFlow/Keras) with a reproducible
  data -> feature-engineering -> training pipeline.
- Fraud-detection ensemble (XGBoost or scikit-learn fallback + Isolation
  Forest) with a trained model and real held-out metrics shipped in the repo.
- FastAPI backend: stock prediction, prediction history, stock history,
  analytics summary, fraud scoring, fraud metrics, optional S3 backup.
- Next.js + Recharts dashboard for the stock forecaster.
- PostgreSQL persistence, with automatic SQLite fallback for zero-setup runs.
- Optional AWS S3 backup of datasets and model artifacts.

**Planned / not yet implemented** (roadmap, not in the code today)
- Kafka / Spark streaming ingestion
- Credit-risk scoring and NLP budget advisor
- WebSocket live transaction feed on the dashboard

---

## Architecture

```
                 +---------------------------+
  yfinance  ---> |  ML pipeline (ml/)         | --> models/*.keras + scalers
  (market data)  |  ingest -> features -> fit |
                 +---------------------------+
  synthetic txns -> ml/fraud/ train --> models/fraud_model.pkl + metrics

                 +---------------------------+
                 |  FastAPI backend (backend/)|
   REST  <-----> |  /predict  /fraud  /...    | <--> PostgreSQL / SQLite
                 +---------------------------+
                              ^
                              | REST (axios)
                 +---------------------------+
                 |  Next.js dashboard         |
                 |  (frontend/)               |
                 +---------------------------+
                              | optional
                              v
                         AWS S3 (backup)
```

---

## Project structure

```
FinSight-AI/
|-- backend/
|   |-- main.py            # FastAPI app: stock endpoints + S3 backup + analytics
|   |-- fraud.py           # /fraud/score and /fraud/metrics endpoints
|   |-- models.py          # SQLAlchemy ORM (StockPrediction, ModelMetrics)
|   |-- database.py        # DB engine (PostgreSQL, SQLite fallback)
|   `-- aws_s3.py          # optional S3 upload helper
|-- ml/
|   |-- data_ingestion.py      # download OHLCV via yfinance
|   |-- feature_engineering.py # RSI, MACD, Bollinger, SMA/EMA, returns, volatility
|   |-- prepare_dataset.py     # build next-day target
|   |-- train_lstm.py          # baseline LSTM
|   |-- train_lstm_v2.py       # final BiLSTM + scalers (saves models/)
|   `-- fraud/
|       |-- generate_data.py       # realistic synthetic transactions
|       `-- train_fraud_model.py   # XGBoost/sklearn + IsolationForest ensemble
|-- frontend/              # Next.js + Recharts dashboard
|-- data/                  # raw + processed datasets
|-- models/                # trained artifacts (fraud model shipped)
|-- requirements.txt
|-- docker-compose.yml     # optional PostgreSQL
|-- .env.example
`-- run.sh                 # one-command backend setup
```

---

## Quick start

### Option A — one command (backend)

```bash
bash run.sh
```

This creates a virtualenv, installs deps, trains both models, and starts the
API at http://127.0.0.1:8000 (interactive docs at /docs).

### Option B — step by step

```bash
# 1. Install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Fraud model (fast, ~10s)
python ml/fraud/generate_data.py
python ml/fraud/train_fraud_model.py

# 3. Stock model (downloads data, trains LSTM)
python ml/data_ingestion.py
python ml/feature_engineering.py
python ml/prepare_dataset.py
python ml/train_lstm_v2.py

# 4. Run the API
uvicorn backend.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000
```

### Database

No setup needed — without a DATABASE_URL the app uses a local SQLite file.
For PostgreSQL: `docker compose up -d`, then copy `.env.example` to `.env` and
set `DATABASE_URL=postgresql://finsight:finsight@localhost:5432/finsight`.

---

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/` | Service info |
| GET  | `/health` | Health check |
| GET  | `/predict/latest/{ticker}` | Next-day LSTM forecast (saved to DB) |
| GET  | `/predictions/history` | Last 20 predictions |
| GET  | `/predictions/history/{ticker}` | History for one ticker |
| GET  | `/stock/history/{ticker}` | Recent closing prices |
| GET  | `/analytics/dashboard` | Bullish/bearish counts, most-tracked |
| POST | `/fraud/score` | Fraud probability + top factors for a transaction |
| GET  | `/fraud/metrics` | Held-out metrics for the fraud ensemble |
| POST | `/cloud/backup` | Upload datasets/models to S3 (if configured) |

### Example: score a transaction

```bash
curl -X POST http://127.0.0.1:8000/fraud/score \
  -H "Content-Type: application/json" \
  -d '{"amount_ratio":6.5,"seconds_since_last":200,"geo_distance_km":3500,
       "device_match":0,"merchant_category":7,"velocity_7d":70,
       "hour_of_day":3,"is_foreign":1}'
```

---

## Models

### Fraud detection — XGBoost (+ sklearn fallback) + Isolation Forest

A supervised gradient-boosted classifier learns labelled fraud patterns; an
unsupervised Isolation Forest flags anomalous transactions the supervised model
hasn't seen. The final probability blends both, and the decision threshold is
chosen to maximise F1.

Metrics on a 12,000-row held-out test set (synthetic data, reproducible with
`ml/fraud/train_fraud_model.py`):

| Metric | Score |
|--------|-------|
| Accuracy | 0.998 |
| Precision | 0.970 |
| Recall | 0.907 |
| F1 | 0.938 |
| ROC-AUC | 0.995 |

> Note: these numbers come from the included synthetic generator and
> regenerate when you retrain; the shipped `models/fraud_metrics.json` always
> reflects the current model. Install `xgboost` to use the XGBoost path;
> otherwise the script automatically uses scikit-learn's HistGradientBoosting.

### Stock forecasting — BiLSTM

Input: 60-day sequence of 11 features (Close, Volume, RSI, MACD, Bollinger
high/low, SMA-20/50, EMA-20, daily return, volatility). Architecture:
Bidirectional LSTM(128) -> Dropout -> LSTM(64) -> Dropout -> Dense(64) ->
Dense(32) -> Dense(1). Trained with early stopping and checkpointing; scalers
saved alongside the model. Evaluated with RMSE / MAE / R2.

> Forecasting short-term stock prices is inherently hard; this module is built
> to demonstrate sequence modelling, feature engineering, and model serving —
> not as financial advice.

---

## Tech stack

Python, FastAPI, SQLAlchemy, scikit-learn, XGBoost, TensorFlow/Keras, pandas,
NumPy, ta, yfinance, joblib, boto3 - Next.js, React, Recharts, Tailwind -
PostgreSQL / SQLite - Docker - AWS S3.

---

## License

MIT
