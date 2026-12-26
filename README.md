@'
# Fin-Swarm™

### Fraud hides in the combination. So does intelligence.

**One transaction. Nine signals. Three decisions: ALLOW, REVIEW, or BLOCK. Every block is accompanied by a reason.**

CI | Python | FastAPI | scikit-learn | Docker

---

## What is Fin-Swarm?

Fin-Swarm is a real-time financial fraud detection API. It does not look at one signal alone, because fraud rarely looks dangerous in a single field. A large amount can be genuine. A night transaction can be genuine. An international transaction can be genuine. Fraud appears when weak signals combine: high amount + night + international + far from home + unusual spending pattern.

Fin-Swarm reads all signals together, predicts fraud probability with a machine learning model, converts that probability into a business decision, and explains the decision with human-readable risk factors.

## The Problem

- Rule-only systems block genuine customers and miss new fraud patterns.
- Model-only systems give a score, but operations teams ask: why was this blocked?
- Analysts need to query transaction data without waiting for an engineering ticket.

Fin-Swarm solves all three: model + decision + explanation + SQL copilot.

## Dataset

- 50,000 transactions
- 49,000 normal transactions
- 1,000 fraud transactions
- 2% fraud rate, a realistic imbalanced classification problem

## Input Signals

| Signal | Meaning |
|---|---|
| amount | Transaction amount |
| hour | Hour of transaction, 0 to 23 |
| day_of_week | Day of week, 0 to 6 |
| is_international | 1 if international, else 0 |
| num_transactions_last_24h | Recent transaction velocity |
| avg_amount_last_30d | Customer average spending |
| distance_from_home_km | Distance from home location |

## Engineered Features

SHAP analysis showed two derived signals mattered more than raw fields:

- **amount_ratio**: amount divided by avg_amount_last_30d. A 95,000 transaction is normal for one customer and shocking for another. Ratio captures personal abnormality.
- **is_night**: 1 when the transaction happens at night. Night alone is weak, night combined with other signals is strong.

## Decision Logic

| Fraud Probability | Decision | Meaning |
|---|---|---|
| Low | ALLOW | Transaction proceeds |
| Medium | REVIEW | Human analyst checks |
| High | BLOCK | Transaction stopped with reasons |

## Verified Live Examples

### Fraud case: BLOCKED

Input: amount 95000, hour 3, international, far from home, high velocity.

Result: fraud_probability 1.0, decision BLOCK, with risk factors including high_amount, night_transaction, international, far_from_home, high_velocity, and amount_much_higher_than_average.

### Normal case: ALLOWED

Input: amount 500, hour 14, domestic, near home, normal velocity.

Result: fraud_probability 0.0, decision ALLOW.

## API Endpoints

### GET /health
Returns service status, whether the model is loaded, and whether the database is connected.

### POST /predict
Accepts transaction signals and returns fraud_probability, decision, and risk_factors.

### POST /copilot
Accepts a read-only SQL SELECT query over the transactions table and returns columns, rows, and row_count. Non-SELECT queries are rejected for safety.

Example copilot query:

SELECT is_fraud, COUNT(*) AS total FROM transactions GROUP BY is_fraud

Result: 49,000 normal and 1,000 fraud transactions.

## Explainability

- Every BLOCK and REVIEW returns named risk factors, not just a score.
- SHAP analysis in SHAP.md shows which features drive predictions.
- amount_ratio and is_night were added from SHAP insight, not guesswork.

## Evaluation

- EVALS.md: hard-case evaluation with ambiguous fraud and travel-normal cases.
- REAL_EVAL.md: evaluation on a real credit card fraud dataset.
- DEMO.md: a 2-minute demo script.

## Tech Stack

- Python, FastAPI, Uvicorn
- scikit-learn
- SQLite
- Docker
- GitHub Actions CI: builds the Docker image on every push
- pytest: test_main.py

## Run Locally

pip install -r requirements.txt

python train.py

uvicorn main:app --reload

Then open http://127.0.0.1:8000/docs

## Project Structure

- main.py: FastAPI app, predict, health, and copilot endpoints
- train.py: model training and feature engineering
- explain.py: SHAP explainability
- eval.py: hard-case evaluation
- real_eval.py: real dataset evaluation
- test_main.py: automated tests
- Dockerfile: container build
- .github/workflows: CI pipeline

## Why This Project Matters

Fin-Swarm is not a notebook model. It is a deployable decision system: trained model, REST API, explainable decisions, analyst SQL copilot, tests, Docker, and CI. That is the difference between a model and a product.

---

## Ownership and Rights

**Fin-Swarm™** is an original project created by **mdsubhanpasha**.

Copyright © 2026 mdsubhanpasha. All rights reserved.

The Fin-Swarm name, concept, source code, documentation, and design are the intellectual property of the author. No part of this project may be copied, redistributed, or used commercially without prior written permission from the author.

Trademark notice: Fin-Swarm™ is claimed as a trademark of mdsubhanpasha. Registration status may be updated here if formally registered.

Patent notice: No patent is claimed in this repository at this time. If a patent application is filed for the decision and explanation method, its application number will be published here.

Built by mdsubhanpasha.
'@ | Set-Content README.md -Encoding utf8
git add README.md
git commit -m "Explainable README with ownership notice"
git pull --rebase
git push
