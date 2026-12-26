# Fin-Swarm Evals

5000 cases, 2% fraud, seed=7. Includes hard cases: low-amount local daytime fraud and high-amount international travel (normal).
Cost: missed fraud = amount lost, false block = Rs 500.

| Metric | Value |
|---|---|
| ROC-AUC | 0.619 |
| PR-AUC | 0.253 |
| Best threshold | 0.95 |
| Precision | 17.88% |
| Recall | 49.00% |
| p95 latency | 69.9 ms |
| Saved | Rs 3,856,675 (92.0%) |

Confusion: TP=49 FP=225 FN=51 TN=4675

Limitation: synthetic data, even hard cases are invented. Next proof step: real labelled dataset (IEEE-CIS / Kaggle credit card fraud).
