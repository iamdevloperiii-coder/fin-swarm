# Fin-Swarm Fraud Detection API

A small FastAPI service that scores transactions for fraud risk using a scikit-learn `RandomForestClassifier`, backed by a SQLite database and a safe read-only SQL "copilot" endpoint.

## What's included

- `main.py` – FastAPI app with:
  - `GET /health` – service health and model/DB status
  - `POST /predict` – returns `fraud_probability` and a decision (`ALLOW` / `REVIEW` / `BLOCK`)
  - `POST /copilot` – runs **SELECT-only** SQL against the SQLite database (guarded against writes/injection patterns)
- `train.py` – generates synthetic transaction data, trains a RandomForest model, saves `model.joblib`, and seeds `fraud.db`
- `test_main.py` – pytest suite for the API (uses an isolated temp model/DB)
- `requirements.txt` – Python dependencies

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# or cmd:
# .venv\Scripts\activate.bat

pip install -r requirements.txt
```

## Train the model & seed the database

```bash
python train.py
```

This creates:
- `model.joblib` – trained RandomForest model + feature list
- `fraud.db` – SQLite database with a `transactions` table

## Run the API

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000` (interactive docs at `/docs`).

## API examples

### Health

```bash
curl http://127.0.0.1:8000/health
```

### Predict

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 9000,
    "hour": 2,
    "day_of_week": 1,
    "is_international": 1,
    "num_transactions_last_24h": 15,
    "avg_amount_last_30d": 50,
    "distance_from_home_km": 1200
  }'
```

Response:

```json
{
  "fraud_probability": 0.98,
  "decision": "BLOCK",
  "risk_factors": ["high_amount", "international_transaction", "..."]
}
```

Decision thresholds:
- `fraud_probability >= 0.70` → `BLOCK`
- `fraud_probability >= 0.30` → `REVIEW`
- otherwise → `ALLOW`

### Copilot (SELECT-only SQL)

```bash
curl -X POST http://127.0.0.1:8000/copilot \
  -H "Content-Type: application/json" \
  -d '{"query": "SELECT is_fraud, COUNT(*) AS n FROM transactions GROUP BY is_fraud"}'
```

The copilot endpoint only accepts a single `SELECT` (or `WITH ... SELECT`) statement. It rejects writes (`INSERT/UPDATE/DELETE/DROP/...`), multiple statements, and SQL comments.

## Running tests

```bash
python -m pytest -q
```

## Project structure

```
.
├── main.py           # FastAPI application
├── train.py          # Data generation + model training + DB seeding
├── test_main.py      # Pytest tests
├── requirements.txt  # Dependencies
├── README.md
├── model.joblib      # (generated) trained model
└── fraud.db          # (generated) SQLite database
```

## Notes

- The model is trained on synthetic data for demonstration; do not use as-is for real fraud decisions.
- `/predict` loads the model at startup (and will attempt on-demand load if it was trained after startup). If the model is missing, it returns `503` with a clear message.
