# Fin-Swarm Evals

5000 cases, 2% fraud, seed=7. Includes hard cases: low-amount local daytime fraud and high-amount international travel (normal).
Cost: missed fraud = amount lost, false block = Rs 500.

| Metric | Value |
|---|---|
| ROC-AUC | 0.588 |
| PR-AUC | 0.355 |
| Best threshold | 0.95 |
| Precision | 18.63% |
| Recall | 49.00% |
| p95 latency | 66.4 ms |
| Saved | Rs 3,862,175 (92.1%) |

Confusion: TP=49 FP=214 FN=51 TN=4686

Limitation: synthetic data, even hard cases are invented. Next proof step: real labelled dataset (IEEE-CIS / Kaggle credit card fraud).
