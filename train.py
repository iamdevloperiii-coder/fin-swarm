"""Train a RandomForest fraud detection model and seed the SQLite database."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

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
]


def generate_synthetic_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(mean=3.5, sigma=1.0, size=n)  # typical transaction amounts
    hour = rng.integers(0, 24, size=n)
    day_of_week = rng.integers(0, 7, size=n)
    is_international = rng.binomial(1, 0.08, size=n)
    num_transactions_last_24h = rng.poisson(lam=3, size=n)
    avg_amount_last_30d = rng.lognormal(mean=3.3, sigma=0.8, size=n)
    distance_from_home_km = rng.exponential(scale=15, size=n)

    # Fraud probability driven by risk signals
    logit = (
        -4.0
        + 0.012 * amount
        + 0.08 * np.maximum(amount - avg_amount_last_30d * 3, 0) / 10
        + 1.2 * is_international
        + 0.15 * np.maximum(num_transactions_last_24h - 6, 0)
        + 0.01 * distance_from_home_km
        + 0.6 * ((hour <= 5) | (hour >= 23)).astype(float)
        - 0.005 * avg_amount_last_30d
    )
    prob = 1 / (1 + np.exp(-logit))
    is_fraud = rng.binomial(1, np.clip(prob, 0, 1))

    # Ensure a reasonable fraud rate (roughly 5-10%)
    fraud_rate = is_fraud.mean()
    if fraud_rate < 0.03:
        boost_idx = np.where(
            (amount > 200) & (is_international == 1) & (is_fraud == 0)
        )[0]
        if len(boost_idx) > 0:
            extra = rng.choice(boost_idx, size=min(len(boost_idx), n // 20), replace=False)
            is_fraud[extra] = 1

    df = pd.DataFrame(
        {
            "amount": np.round(amount, 2),
            "hour": hour,
            "day_of_week": day_of_week,
            "is_international": is_international,
            "num_transactions_last_24h": num_transactions_last_24h,
            "avg_amount_last_30d": np.round(avg_amount_last_30d, 2),
            "distance_from_home_km": np.round(distance_from_home_km, 2),
            "is_fraud": is_fraud.astype(int),
        }
    )
    return df


def init_db(df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS transactions")
    cur.execute(
        """
        CREATE TABLE transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            amount REAL NOT NULL,
            hour INTEGER NOT NULL,
            day_of_week INTEGER NOT NULL,
            is_international INTEGER NOT NULL,
            num_transactions_last_24h INTEGER NOT NULL,
            avg_amount_last_30d REAL NOT NULL,
            distance_from_home_km REAL NOT NULL,
            is_fraud INTEGER NOT NULL
        )
        """
    )
    df.to_sql("transactions", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()


def train(df: pd.DataFrame) -> RandomForestClassifier:
    X = df[FEATURES]
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("Classification report (test set):")
    print(classification_report(y_test, preds, digits=4))
    return model


def main() -> None:
    print("Generating synthetic data...")
    df = generate_synthetic_data()
    print(f"Dataset size: {len(df)}  fraud rate: {df['is_fraud'].mean():.3%}")

    print(f"Initializing SQLite DB at {DB_PATH}...")
    init_db(df)
    print(f"Inserted {len(df)} rows into transactions table.")

    print("Training RandomForest model...")
    model = train(df)

    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
