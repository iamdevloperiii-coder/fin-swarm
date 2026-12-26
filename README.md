<div align="center">

# 🐝 Fin-Swarm

### A swarm of signals. One decision: ALLOW, REVIEW, or BLOCK.

**Real-time fraud detection API powered by FastAPI + Random Forest, with a safe read-only SQL copilot.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

</div>

---

## The Problem

A fraudster does not look like a fraudster in one field.
He looks normal in amount, normal in time, normal in location.

**Fraud hides in the combination.**

Fin-Swarm reads seven weak signals together, like a swarm, and turns them into one strong decision in milliseconds.

## How It Thinks

```mermaid
flowchart LR
    A[Transaction] --> B[7 Risk Signals]
    B --> C[Random Forest]
    C --> D{Fraud Probability}
    D -->|Low| E[✅ ALLOW]
    D -->|Medium| F[⚠️ REVIEW]
    D -->|High| G[🛑 BLOCK]
    A --> H[(SQLite Log)]
    H --> I[SQL Copilot]
```

| Signal | What it catches |
| --- | --- |
| Amount | Sudden big spending |
| Hour | 3 AM transactions |
| Day of week | Unusual weekly patterns |
| International | Cross-border surprises |
| Transactions in 24h | Card-testing bursts |
| 30-day average | Behaviour change |
| Distance from home | Impossible travel |

## Try the Fraud Case

```json
{
  "amount": 95000,
  "hour": 3,
  "day_of_week": 6,
  "is_international": 1,
  "num_transactions_last_24h": 25,
  "avg_amount_last_30d": 500,
  "distance_from_home_km": 8000
}
```

> A customer who usually spends 500 suddenly spends 95,000 at 3 AM, from another country, 8,000 km from home.
> Fin-Swarm does not need to be told. It already knows.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Is the swarm awake? |
| POST | `/predict` | Score a transaction |
| POST | `/copilot/query` | Ask the database, read-only |

## The SQL Copilot

Most copilots can write SQL. This one is **not allowed to destroy anything**.

- Only `SELECT` queries pass
- `DROP`, `DELETE`, `UPDATE`, `INSERT` are rejected
- Every prediction is logged, so you can investigate later

```sql
SELECT decision, COUNT(*) FROM predictions GROUP BY decision;
```

## Run It

```bash
pip install -r requirements.txt
python train.py
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` and hit **Try it out**.

## Test It

```bash
pytest -v
```

## Roadmap

- [ ] Real transaction dataset
- [ ] SHAP explanations: why was this blocked?
- [ ] Docker support
- [ ] Live dashboard

---

<div align="center">

**Built by [iamdevloperiii-coder](https://github.com/iamdevloperiii-coder)**

*One signal is noise. A swarm is intelligence.*

</div>
