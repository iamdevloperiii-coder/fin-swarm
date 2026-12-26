cd D:\dev\fin-swarm
@'
<div align="center">

# Fin-Swarm

### Fraud hides in the combination. So does intelligence.

**One transaction. Nine signals. Three decisions: ALLOW, REVIEW, BLOCK. Every block comes with a reason.**

[CI](https://github.com/iamdevloperiii-coder/fin-swarm/actions/workflows/ci.yml/badge.svg)

</div>

---

## Checkpoint 1: The Lie

The first model scored **100%**.

Most people would have shipped it. Fin-Swarm asked: *why is it perfect?*
Answer: distribution leakage. The test looked exactly like the training data.

So hard cases were built: fraud that looks normal, normal that looks like fraud.
The score fell to **ROC-AUC 0.588**. That fall was the real progress.

## Checkpoint 2: The Reason

SHAP was asked why the model blocks. Top signals: distance, velocity, amount.
Weak signal: day of week. Missing signal: amount compared to the customer's
own average. A Rs 95,000 spend means nothing alone. Against a Rs 500 average,
it means everything.

`amount_ratio` and `is_night` were added. **ROC-AUC 0.588 to 0.619.**
Small, measured, honest.

## Checkpoint 3: The Proof

| Where | Result |
| --- | --- |
| Hard eval, 5,000 cases, 2% fraud | ROC-AUC 0.619, PR-AUC 0.253, p95 59.3 ms |
| Money | Rs 38,56,675 saved, 92.0% of fraud loss |
| Real bank data, 284,807 transactions | ROC-AUC 0.8287, PR-AUC 0.5377 |
| Tests | 15 passed |
| CI | Tests + eval + Docker build, green on every push |

Reports: [EVALS.md](EVALS.md) | [REAL_EVAL.md](REAL_EVAL.md) | [SHAP.md](SHAP.md) | [DEMO.md](DEMO.md)

## Four Hats, One Repo

| Hat | Proof in this repo |
| --- | --- |
| AI Engineer | `eval.py`, `real_eval.py`, latency and PR-AUC numbers |
| Data Scientist | `explain.py`, SHAP-driven `amount_ratio` feature |
| DevOps Engineer | `Dockerfile`, GitHub Actions CI, 15 tests |
| Forward Deployed Engineer | `DEMO.md`, a 2-minute customer demo script |

## The Nine Signals

Amount, amount ratio, hour, is night, day of week, international,
transactions in 24h, 30-day average, distance from home.

```json
{
  "amount": 95000, "hour": 3, "day_of_week": 6, "is_international": 1,
  "num_transactions_last_24h": 25, "avg_amount_last_30d": 500,
  "distance_from_home_km": 8000
}<img width="505" height="652" alt="image" src="https://github.com/user-attachments/assets/a7c8dc31-5951-42a9-829e-63dbcbc243c5" />
