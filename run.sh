#!/usr/bin/env bash
# One-command local setup for the FinSight AI backend.
set -e

echo "==> Creating virtual environment"
python3 -m venv .venv
source .venv/bin/activate

echo "==> Installing Python dependencies"
pip install --upgrade pip
pip install -r requirements.txt

echo "==> Generating fraud data + training fraud model"
python ml/fraud/generate_data.py
python ml/fraud/train_fraud_model.py

echo "==> Building the stock ML dataset + training the LSTM"
python ml/data_ingestion.py
python ml/feature_engineering.py
python ml/prepare_dataset.py
python ml/train_lstm_v2.py

echo "==> Starting the API on http://127.0.0.1:8000  (docs at /docs)"
uvicorn backend.main:app --reload --port 8000
