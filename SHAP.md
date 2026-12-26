# Why Fin-Swarm blocks: SHAP explanations

## Global importance (mean |SHAP|, 2000 transactions)

| Feature | Mean |SHAP| |
|---|---|
| amount_ratio | 0.2005 |
| num_transactions_last_24h | 0.1132 |
| distance_from_home_km | 0.1078 |
| amount | 0.0644 |
| is_international | 0.0162 |
| is_night | 0.0046 |
| hour | 0.0027 |
| avg_amount_last_30d | 0.0014 |
| day_of_week | 0.0009 |

## Example fraud case

95000 at 3 AM, international, 8000 km from home, usual spend 500.

| Feature | SHAP contribution |
|---|---|
| amount_ratio | +0.1830 |
| distance_from_home_km | +0.1410 |
| num_transactions_last_24h | +0.1026 |
| amount | +0.0420 |
| is_international | +0.0225 |
| is_night | +0.0069 |
| hour | +0.0012 |
| avg_amount_last_30d | +0.0008 |
| day_of_week | +0.0001 |

Positive SHAP pushes towards BLOCK, negative pushes towards ALLOW.
