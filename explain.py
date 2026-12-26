import joblib, pandas as pd, shap, sqlite3
payload = joblib.load("model.joblib")
model, features = payload["model"], payload["features"]
conn = sqlite3.connect("fraud.db")
df = pd.read_sql("SELECT * FROM transactions LIMIT 2000", conn)
df["amount_ratio"] = df["amount"] / (df["avg_amount_last_30d"] + 1)
df["is_night"] = ((df["hour"] <= 5) | (df["hour"] >= 23)).astype(int)
df["amount_ratio"] = df["amount"] / (df["avg_amount_last_30d"] + 1)
df["is_night"] = ((df["hour"] <= 5) | (df["hour"] >= 23)).astype(int)
X = df[features]
explainer = shap.TreeExplainer(model)
values = explainer.shap_values(X)
if isinstance(values, list): values = values[1]
elif values.ndim == 3: values = values[:, :, 1]
importance = pd.Series(abs(values).mean(axis=0), index=features).sort_values(ascending=False)
print("Global feature importance (mean |SHAP|):")
print(importance.round(4).to_string())

case = pd.DataFrame([{"amount":95000,"hour":3,"day_of_week":6,"is_international":1,
  "num_transactions_last_24h":25,"avg_amount_last_30d":500,"distance_from_home_km":8000}])
case["amount_ratio"] = case["amount"] / (case["avg_amount_last_30d"] + 1)
case["is_night"] = 1
case = case[features]
case_values = explainer.shap_values(case)
if isinstance(case_values, list): case_values = case_values[1]
elif case_values.ndim == 3: case_values = case_values[:, :, 1]
reasons = pd.Series(case_values[0], index=features).sort_values(key=abs, ascending=False)
print("\nFraud case reasons (SHAP):")
print(reasons.round(4).to_string())
print("\nProbability:", round(float(model.predict_proba(case)[0][1]),4))

with open("SHAP.md","w") as f:
    f.write("# Why Fin-Swarm blocks: SHAP explanations\n\n")
    f.write("## Global importance (mean |SHAP|, 2000 transactions)\n\n")
    f.write("| Feature | Mean |SHAP| |\n|---|---|\n")
    for k,v in importance.items(): f.write(f"| {k} | {v:.4f} |\n")
    f.write("\n## Example fraud case\n\n")
    f.write("95000 at 3 AM, international, 8000 km from home, usual spend 500.\n\n")
    f.write("| Feature | SHAP contribution |\n|---|---|\n")
    for k,v in reasons.items(): f.write(f"| {k} | {v:+.4f} |\n")
    f.write("\nPositive SHAP pushes towards BLOCK, negative pushes towards ALLOW.\n")
