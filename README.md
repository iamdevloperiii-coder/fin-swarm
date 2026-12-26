cd D:\dev\fin-swarm
@'
<div align="center">

# Fin-Swarm

### A swarm of signals. One decision: ALLOW, REVIEW, or BLOCK.

**Real-time fraud detection API: FastAPI + Random Forest + SHAP explanations + safe read-only SQL copilot.**

![CI](https://github.com/iamdevloperiii-coder/fin-swarm/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

</div>

---

## The Problem

A fraudster does not look like a fraudster in one field.
He looks normal in amount, normal in time, normal in location.

**Fraud hides in the combination.**

Fin-Swarm reads nine weak signals together, like a swarm, and turns them into one strong decision in milliseconds, with a reason for every block.

## Proof, Not Promises

| Test | Result |
| --- | --- |
| Hard-case eval (5,000 cases, 2% fraud) | ROC-AUC 0.619, PR-AUC 0.253 |
| Precision / Recall at threshold 0.95 | 17.88% / 49.00% |
| Latency p95 | 59.3 ms |
| Fraud loss saved in eval | Rs 38,56,675 (92.0%) |
| Real dataset (284,807 transactions, 0.17% fraud) | ROC-AUC 0.8287, PR-AUC 0.5377 |
| Tests | 15 passed |
| CI | Green: tests + eval + Docker build on every push |

Full reports: [EVALS.md](EVALS.md) | [REAL_EVAL.md](REAL_EVAL.md) | [SHAP.md](SHAP.md) | [DEMO.md](DEMO.md)

## The Honest Story

The first eval scored 100%. That was distribution leakage, not intelligence.
So hard cases were added: fraud that looks normal, normal that looks like fraud.
ROC-AUC fell to 0.588. SHAP showed why: raw amount is weak, amount compared
to the customer's own average is strong. The `amount_ratio` and `is_night`
features were added, and ROC-AUC rose to 0.619, measured, not claimed.

## How It Thinks

```mermaid
flowchart LR
    A[Transaction] --> B[9 Risk Signals]
    B --> C[Random Forest]
    C --> D{Fraud Probability}
    D -->|Low| E[ALLOW]
    D -->|Medium| F[REVIEW]
    D -->|High| G[BLOCK]
    C --> S[SHAP: Why?]
    A --> H[(SQLite Log)]
    H --> I[SQL Copilot]
