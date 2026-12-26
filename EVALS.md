# Fin-Swarm Evals

5000 cases, 2% fraud rate (realistic imbalance), seed=42.
Cost model: missed fraud = full amount lost, false block = Rs 500 friction.

| Metric | Value |
|---|---|
| ROC-AUC | 1.000 |
| PR-AUC | 1.000 |
| Best threshold | 0.9 |
| Precision | 100.00% |
| Recall | 100.00% |
| p95 latency | 62.9 ms |
| Loss without system | Rs 9,304,347 |
| Loss with Fin-Swarm | Rs 0 |
| Saved | Rs 9,304,347 (100.0%) |

Confusion at best threshold: TP=100 FP=0 FN=0 TN=4900

Limitation: synthetic data. Crore-level proof needs a real labelled dataset and live traffic.
