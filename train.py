"""Train RandomForest on realistic INR-scale synthetic data, seed SQLite."""
import sqlite3
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
DB_PATH = BASE_DIR / "fraud.db"
FEATURES = ["amount","hour","day_of_week","is_international",
            "num_transactions_last_24h","avg_amount_last_30d","distance_from_home_km","amount_ratio","is_night"]

def generate(n=50000, fraud_rate=0.02, seed=42):
    rng = np.random.default_rng(seed)
    n_fraud = int(n*fraud_rate); n_norm = n-n_fraud
    rows = []
    for label, count in [(0,n_norm),(1,n_fraud)]:
        avg = rng.choice([300,500,800,1200,2000,5000], size=count).astype(float)
        if label == 0:
            amount = avg * rng.lognormal(mean=0, sigma=0.7, size=count)
            hour = rng.choice(range(24), size=count,
                p=(lambda x:[i/sum(x) for i in x])([.01,.01,.01,.01,.01,.02,.04,.06,.07,.07,.07,.07,.07,.07,.07,.06,.05,.04,.03,.03,.03,.03,.02,.02]))
            intl = rng.binomial(1,0.05,count)
            velocity = rng.poisson(3,count)
            distance = rng.exponential(30,count)
        else:
            amount = avg * rng.uniform(3,80,count)
            hour = rng.choice(range(24), size=count,
                p=(lambda x:[i/sum(x) for i in x])([.09,.09,.09,.09,.07,.05,.03,.02,.02,.02,.02,.02,.02,.02,.02,.02,.02,.02,.02,.03,.04,.05,.06,.07]))
            intl = rng.binomial(1,0.6,count)
            velocity = rng.poisson(12,count)
            distance = rng.exponential(2000,count)
        rows.append(pd.DataFrame({
            "amount": np.round(amount,2), "hour": hour,
            "day_of_week": rng.integers(0,7,count),
            "is_international": intl,
            "num_transactions_last_24h": velocity,
            "avg_amount_last_30d": avg,
            "distance_from_home_km": np.round(distance,2),
            "is_fraud": label}))
    df = pd.concat(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["amount_ratio"] = df["amount"] / (df["avg_amount_last_30d"] + 1)
    df["is_night"] = ((df["hour"] <= 5) | (df["hour"] >= 23)).astype(int)
    return df

def init_db(df):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DROP TABLE IF EXISTS transactions")
    df.to_sql("transactions", conn, if_exists="replace", index=False)
    conn.commit(); conn.close()

def main():
    df = generate()
    print(f"Rows: {len(df)}  fraud rate: {df.is_fraud.mean():.2%}")
    init_db(df)
    X_train,X_test,y_train,y_test = train_test_split(
        df[FEATURES], df["is_fraud"], test_size=0.2, random_state=42, stratify=df["is_fraud"])
    model = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    model.fit(X_train,y_train)
    print(classification_report(y_test, model.predict(X_test), digits=4))
    joblib.dump({"model":model,"features":FEATURES}, MODEL_PATH)
    print("Model saved.")

if __name__ == "__main__":
    main()
