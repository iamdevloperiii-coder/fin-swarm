"""Tests for the Fin-Swarm Fraud Detection API."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

# Import the app module
import main as app_module


@pytest.fixture()
def temp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated model and DB for tests."""
    db_path = tmp_path / "fraud.db"
    model_path = tmp_path / "model.joblib"

    # Build a tiny but real dataset and train a small model
    data = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 15.0, 5000.0, 8000.0, 9000.0, 30.0, 25.0, 7000.0, 50.0] * 20,
            "hour": [12, 14, 10, 2, 3, 1, 9, 15, 23, 11] * 20,
            "day_of_week": [1, 2, 3, 0, 6, 5, 2, 4, 6, 1] * 20,
            "is_international": [0, 0, 0, 1, 1, 1, 0, 0, 1, 0] * 20,
            "num_transactions_last_24h": [1, 2, 1, 12, 15, 20, 2, 1, 10, 1] * 20,
            "avg_amount_last_30d": [20.0, 25.0, 20.0, 50.0, 60.0, 40.0, 30.0, 25.0, 55.0, 45.0] * 20,
            "distance_from_home_km": [1.0, 2.0, 1.5, 500.0, 800.0, 1200.0, 3.0, 2.0, 300.0, 5.0] * 20,
            "is_fraud": [0, 0, 0, 1, 1, 1, 0, 0, 1, 0] * 20,
        }
    )
    features = app_module.FEATURES
    data["amount_ratio"] = data["amount"] / (data["avg_amount_last_30d"] + 1)
    data["is_night"] = ((data["hour"] <= 5) | (data["hour"] >= 23)).astype(int)
    X = data[features]
    y = data["is_fraud"]
    model = RandomForestClassifier(n_estimators=20, random_state=42, class_weight="balanced")
    model.fit(X, y)
    joblib.dump({"model": model, "features": features}, model_path)

    # Create DB
    conn = sqlite3.connect(db_path)
    data.to_sql("transactions", conn, index=False)
    conn.commit()
    conn.close()

    # Patch module paths
    monkeypatch.setattr(app_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(app_module, "DB_PATH", db_path)

    return {"db_path": db_path, "model_path": model_path}


@pytest.fixture()
def client(temp_env):
    # Create a fresh TestClient so lifespan picks up patched paths
    with TestClient(app_module.app) as c:
        yield c


def sample_tx(**overrides):
    base = {
        "amount": 42.50,
        "hour": 14,
        "day_of_week": 2,
        "is_international": 0,
        "num_transactions_last_24h": 2,
        "avg_amount_last_30d": 35.0,
        "distance_from_home_km": 3.2,
    }
    base.update(overrides)
    return base


# --- /health ---

def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["database_available"] is True


# --- /predict ---

def test_predict_allow_low_risk(client):
    resp = client.post("/predict", json=sample_tx())
    assert resp.status_code == 200
    body = resp.json()
    assert "fraud_probability" in body
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"ALLOW", "REVIEW", "BLOCK"}


def test_predict_block_high_risk(client):
    resp = client.post(
        "/predict",
        json=sample_tx(
            amount=9000.0,
            hour=2,
            is_international=1,
            num_transactions_last_24h=20,
            avg_amount_last_30d=50.0,
            distance_from_home_km=1200.0,
        ),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] in {"REVIEW", "BLOCK"}
    assert body["fraud_probability"] >= 0.3
    assert isinstance(body["risk_factors"], list)
    assert len(body["risk_factors"]) > 0


def test_predict_validation_error(client):
    # missing required field
    bad = sample_tx()
    del bad["amount"]
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_rejects_invalid_values(client):
    resp = client.post("/predict", json=sample_tx(amount=-5))
    assert resp.status_code == 422
    resp = client.post("/predict", json=sample_tx(hour=25))
    assert resp.status_code == 422


# --- /copilot ---

def test_copilot_select_ok(client):
    resp = client.post("/copilot", json={"query": "SELECT COUNT(*) AS n FROM transactions"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["columns"] == ["n"]
    assert body["row_count"] == 1
    assert body["rows"][0][0] == 200


def test_copilot_select_with_filter(client):
    resp = client.post(
        "/copilot",
        json={"query": "SELECT amount, is_fraud FROM transactions WHERE is_fraud = 1 LIMIT 5"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["columns"] == ["amount", "is_fraud"]
    assert body["row_count"] == 5
    assert all(row[1] == 1 for row in body["rows"])


def test_copilot_rejects_insert(client):
    resp = client.post(
        "/copilot",
        json={"query": "INSERT INTO transactions (amount) VALUES (1)"},
    )
    assert resp.status_code == 400
    assert "Only SELECT" in resp.json()["detail"]


def test_copilot_rejects_delete(client):
    resp = client.post("/copilot", json={"query": "DELETE FROM transactions"})
    assert resp.status_code == 400


def test_copilot_rejects_drop(client):
    resp = client.post("/copilot", json={"query": "DROP TABLE transactions"})
    assert resp.status_code == 400


def test_copilot_rejects_multiple_statements(client):
    resp = client.post(
        "/copilot",
        json={"query": "SELECT 1; DROP TABLE transactions"},
    )
    assert resp.status_code == 400


def test_copilot_rejects_empty(client):
    resp = client.post("/copilot", json={"query": "   "})
    assert resp.status_code == 400


def test_copilot_rejects_comments(client):
    resp = client.post("/copilot", json={"query": "SELECT * FROM transactions -- comment"})
    assert resp.status_code == 400


def test_copilot_sql_error(client):
    resp = client.post("/copilot", json={"query": "SELECT * FROM no_such_table"})
    assert resp.status_code == 400
    assert "SQL error" in resp.json()["detail"]


def test_copilot_with_cte(client):
    resp = client.post(
        "/copilot",
        json={"query": "WITH t AS (SELECT COUNT(*) AS n FROM transactions) SELECT n FROM t"},
    )
    assert resp.status_code == 200
    assert resp.json()["rows"][0][0] == 200
