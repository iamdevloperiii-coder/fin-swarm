cd D:\dev\fin-swarm
@'
<div align="center">

# Fin-Swarm

### Fraud hides in the combination. So does intelligence.

**One transaction. Nine signals. Three decisions: ALLOW, REVIEW, or BLOCK. Every block is accompanied by a reason.**

[CI](https://github.com/iamdevloperiii-coder/fin-swarm/actions/workflows/ci.yml/badge.svg)
[Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
[FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
[scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
[Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

</div>

---

## The Problem

A fraudster rarely appears fraudulent in any single field. The amount seems
ordinary, the hour unremarkable, the location plausible. It is only in
combination that the pattern becomes unmistakable.

Fin-Swarm therefore reads nine weak signals together, as a swarm, and renders
one considered decision within milliseconds.

## Checkpoint One: The Lie

The first model scored **100 per cent**.

Most would have shipped it. Fin-Swarm instead asked why it was perfect.
The answer was distribution leakage: the test resembled the training data
too closely to constitute a genuine examination.

Hard cases were consequently constructed, fraud that appears legitimate and
legitimate behaviour that appears fraudulent. The score fell to
**ROC-AUC 0.588**. That decline was the true progress.

## Checkpoint Two: The Reason

SHAP was employed to establish why the model blocks a transaction. The
strongest signals were distance, velocity, and amount; the weakest was the
day of the week. More importantly, a signal was missing. An amount of
Rs 95,000 signifies little in isolation. Set against a customer's customary
average of Rs 500, it signifies a great deal.

Two features were therefore introduced, `amount_ratio` and `is_night`, and
performance rose to **ROC-AUC 0.619**. The improvement is modest, measured,
and honestly reported.

## Checkpoint Three: The Proof

| Examination | Result |
| --- | --- |
| Hard-case evaluation, 5,000 cases at 2 per cent fraud | ROC-AUC 0.619, PR-AUC 0.253 |
| Precision and recall at a threshold of 0.95 | 17.88 per cent and 49.00 per cent |
| Latency, 95th percentile | 59.3 milliseconds |
| Fraud loss prevented in evaluation | Rs 38,56,675, or 92.0 per cent |
| Real banking data, 284,807 transactions | ROC-AUC 0.8287, PR-AUC 0.5377 |
| Automated tests | 15 passed |
| Continuous integration | Tests, evaluation, and Docker build on every push |

The full reports are available in [EVALS.md](EVALS.md),
[REAL_EVAL.md](REAL_EVAL.md), [SHAP.md](SHAP.md), and [DEMO.md](DEMO.md).

## How It Thinks

```mermaid
flowchart LR
    A[Transaction] --> B[Nine Risk Signals]
    B --> C[Random Forest]
    C --> D{Fraud Probability}
    D -->|Low| E[ALLOW]
    D -->|Medium| F[REVIEW]
    D -->|High| G[BLOCK]
    C --> S[SHAP Explanation]
    A --> H[(SQLite Log)]
    H --> I[SQL Copilot, SELECT Only]
