"""Fin-Swarm Fraud Detection API."""
from __future__ import annotations

import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
DB_PATH = BASE_DIR / "fraud.db"

FEATURES = [
    "amount",
    "hour",
    "day_of_week",
    "is_international",
    "num_transactions_last_24h",
    "avg_amount_last_30d",
    "distance_from_home_km",
    "amount_ratio",
    "is_night",
]

# Decision thresholds
BLOCK_THRESHOLD = 0.70
REVIEW_THRESHOLD = 0.30


class Transaction(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    is_international: int = Field(..., ge=0, le=1, description="1 if international, else 0")
    num_transactions_last_24h: int = Field(..., ge=0, description="Transactions in last 24h")
    avg_amount_last_30d: float = Field(..., ge=0, description="Average amount last 30 days")
    distance_from_home_km: float = Field(..., ge=0, description="Distance from home in km")


class PredictResponse(BaseModel):
    fraud_probability: float
    decision: str
    risk_factors: list[str]


class CopilotRequest(BaseModel):
    query: str = Field(..., min_length=1, description="SQL SELECT query to run")


class CopilotResponse(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python train.py` first."
        )
    payload = joblib.load(MODEL_PATH)
    # Support both raw model and dict payload
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"], payload.get("features", FEATURES)
    return payload, FEATURES


def get_db_connection() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run `python train.py` first."
        )
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def decide(prob: float) -> str:
    if prob >= BLOCK_THRESHOLD:
        return "BLOCK"
    if prob >= REVIEW_THRESHOLD:
        return "REVIEW"
    return "ALLOW"


def explain(tx: Transaction, prob: float) -> list[str]:
    factors: list[str] = []
    if tx.amount > 200:
        factors.append("high_amount")
    if tx.is_international == 1:
        factors.append("international_transaction")
    if tx.num_transactions_last_24h > 6:
        factors.append("high_velocity_24h")
    if tx.distance_from_home_km > 50:
        factors.append("far_from_home")
    if tx.hour <= 5 or tx.hour >= 23:
        factors.append("unusual_hour")
    if tx.avg_amount_last_30d > 0 and tx.amount > tx.avg_amount_last_30d * 3:
        factors.append("amount_spike_vs_30d_avg")
    if not factors and prob >= REVIEW_THRESHOLD:
        factors.append("model_risk_signal")
    return factors


# SQL safety: only allow a single SELECT statement, no dangerous keywords/constructs.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|"
    r"pragma|vacuum|reindex|grant|revoke|commit|rollback|begin|exec|execute)\b",
    re.IGNORECASE,
)


def validate_select_only(query: str) -> str:
    # Strip trailing semicolons and whitespace
    q = query.strip()
    q = q.rstrip(";").strip()
    if not q:
        raise ValueError("Query is empty.")
    # Disallow multiple statements
    if ";" in q:
        raise ValueError("Multiple SQL statements are not allowed.")
    # Must start with SELECT (allowing leading comments/whitespace is not needed here)
    if not re.match(r"^(select|with)\b", q, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    # Block dangerous keywords even inside SELECT (e.g. SELECT ...; DROP TABLE via tricks)
    if _FORBIDDEN.search(q):
        raise ValueError("Query contains forbidden SQL keywords.")
    # Block write-like pragmas or function calls that could modify state (conservative)
    # Disallow suspicious characters that sometimes appear in injection attempts
    if "--" in q or "/*" in q or "*/" in q:
        raise ValueError("SQL comments are not allowed.")
    return q


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model at startup if available (allows /health to work even without model,
    # but /predict will report clearly)
    app.state.model = None
    app.state.features = FEATURES
    try:
        app.state.model, app.state.features = load_model()
    except FileNotFoundError:
        # Model may not be trained yet; /predict will return 503.
        pass
    yield


app = FastAPI(
    title="Fin-Swarm Fraud Detection API",
    version="1.0.0",
    description="Fraud scoring API with a RandomForest model and a safe SQL copilot.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    model_loaded = getattr(app.state, "model", None) is not None
    db_exists = DB_PATH.exists()
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "database_available": db_exists,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(tx: Transaction) -> PredictResponse:
    model = getattr(app.state, "model", None)
    features = getattr(app.state, "features", FEATURES)
    if model is None:
        # Try loading on demand (in case train.py was run after startup)
        try:
            model, features = load_model()
            app.state.model = model
            app.state.features = features
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))

    row = pd.DataFrame([{f: getattr(tx, f, 0) for f in features}])
    row["amount_ratio"] = tx.amount / (tx.avg_amount_last_30d + 1)
    row["is_night"] = 1 if (tx.hour <= 5 or tx.hour >= 23) else 0
    prob = float(model.predict_proba(row)[0][1])
    decision = decide(prob)
    return PredictResponse(
        fraud_probability=round(prob, 6),
        decision=decision,
        risk_factors=explain(tx, prob),
    )


@app.post("/copilot", response_model=CopilotResponse)
def copilot(req: CopilotRequest) -> CopilotResponse:
    try:
        safe_query = validate_select_only(req.query)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        conn = get_db_connection()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    try:
        cur = conn.cursor()
        cur.execute(safe_query)
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description] if cur.description else []
        # Limit rows to avoid huge responses
        max_rows = 200
        trimmed = rows[:max_rows]
        data = [list(r) for r in trimmed]
        return CopilotResponse(columns=columns, rows=data, row_count=len(data))
    except sqlite3.Error as e:
        raise HTTPException(status_code=400, detail=f"SQL error: {e}")
    finally:
        conn.close()
