# Fin-Swarm Evals

5000 cases, 2% fraud rate (realistic imbalance), seed=42.
Cost model: missed fraud = full amount lost, false block = Rs 500 friction.

| Metric | Value |
|---|---|
| ROC-AUC | 0.877 |
| PR-AUC | 0.122 |
| Best threshold | 0.55 |
| Precision | 6.84% |
| Recall | 91.00% |
| p95 latency | 50.3 ms |
| Loss without system | Rs 9,304,347 |
| Loss with Fin-Swarm | Rs 1,155,394 |
| Saved | Rs 8,148,953 (87.6%) |

Confusion at best threshold: TP=91 FP=1240 FN=9 TN=3660

Limitation: synthetic data. Crore-level proof needs a real labelled dataset and live traffic.
