# Why Fin-Swarm blocks: SHAP explanations

## Global importance (mean |SHAP|, 2000 transactions)

| Feature | Mean |SHAP| |
|---|---|
| distance_from_home_km | 0.1589 |
| num_transactions_last_24h | 0.1584 |
| amount | 0.1523 |
| is_international | 0.0271 |
| hour | 0.0167 |
| avg_amount_last_30d | 0.0092 |
| day_of_week | 0.0020 |

## Example fraud case

95000 at 3 AM, international, 8000 km from home, usual spend 500.

| Feature | SHAP contribution |
|---|---|
| distance_from_home_km | +0.1617 |
| num_transactions_last_24h | +0.1488 |
| amount | +0.1227 |
| is_international | +0.0398 |
| hour | +0.0231 |
| avg_amount_last_30d | +0.0046 |
| day_of_week | -0.0007 |

Positive SHAP pushes towards BLOCK, negative pushes towards ALLOW.
