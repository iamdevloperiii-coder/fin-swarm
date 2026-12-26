import time, random
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from main import app

random.seed(42)
client = TestClient(app)
cases = []

for _ in range(100):
    avg = random.choice([300,500,800,1200,2000,5000])
    cases.append(({"amount": round(avg*random.uniform(5,100),2),
      "hour": random.choice([0,1,2,3,4,5,14,23]), "day_of_week": random.randint(0,6),
      "is_international": random.choice([1,1,0]),
      "num_transactions_last_24h": random.randint(5,30),
      "avg_amount_last_30d": avg,
      "distance_from_home_km": random.randint(100,12000)}, 1))

for _ in range(4900):
    avg = random.choice([300,500,800,1200,2000,5000])
    cases.append(({"amount": round(avg*random.uniform(0.2,3),2),
      "hour": random.randint(6,23), "day_of_week": random.randint(0,6),
      "is_international": random.choice([0,0,0,0,1]),
      "num_transactions_last_24h": random.randint(0,8),
      "avg_amount_last_30d": avg,
      "distance_from_home_km": random.randint(0,300)}, 0))

random.shuffle(cases)
y_true, y_prob, amounts, latencies = [], [], [], []
for payload, actual in cases:
    s = time.time()
    data = client.post("/predict", json=payload).json()
    latencies.append((time.time()-s)*1000)
    y_true.append(actual); y_prob.append(data["fraud_probability"]); amounts.append(payload["amount"])

# Cost model: FN = full amount lost, FP = 500 customer friction cost
best = None
for t in [i/100 for i in range(5,100,5)]:
    pred = [1 if p >= t else 0 for p in y_prob]
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    loss = sum(amounts[i] for i in range(len(cases)) if y_true[i]==1 and pred[i]==0) + fp*500
    if best is None or loss < best[1]: best = (t, loss, tp, fp, fn, tn)

t, loss, tp, fp, fn, tn = best
no_system_loss = sum(amounts[i] for i in range(len(cases)) if y_true[i]==1)
saved = no_system_loss - loss
precision = tp/(tp+fp) if tp+fp else 0
recall = tp/(tp+fn) if tp+fn else 0
latencies.sort(); p95 = latencies[int(len(latencies)*0.95)]

print(f"Cases: 5000 (100 fraud = 2%, 4900 normal)")
print(f"ROC-AUC: {roc_auc_score(y_true,y_prob):.3f}  PR-AUC: {average_precision_score(y_true,y_prob):.3f}")
print(f"Best threshold: {t}  Precision: {precision:.2%}  Recall: {recall:.2%}")
print(f"TP={tp} FP={fp} FN={fn} TN={tn}  p95 latency: {p95:.1f} ms")
print(f"Loss without system: Rs {no_system_loss:,.0f}")
print(f"Loss with Fin-Swarm: Rs {loss:,.0f}")
print(f"Saved: Rs {saved:,.0f} ({saved/no_system_loss:.1%})")

with open("EVALS.md","w") as f:
    f.write("# Fin-Swarm Evals\n\n")
    f.write("5000 cases, 2% fraud rate (realistic imbalance), seed=42.\n")
    f.write("Cost model: missed fraud = full amount lost, false block = Rs 500 friction.\n\n")
    f.write("| Metric | Value |\n|---|---|\n")
    f.write(f"| ROC-AUC | {roc_auc_score(y_true,y_prob):.3f} |\n")
    f.write(f"| PR-AUC | {average_precision_score(y_true,y_prob):.3f} |\n")
    f.write(f"| Best threshold | {t} |\n| Precision | {precision:.2%} |\n| Recall | {recall:.2%} |\n")
    f.write(f"| p95 latency | {p95:.1f} ms |\n")
    f.write(f"| Loss without system | Rs {no_system_loss:,.0f} |\n")
    f.write(f"| Loss with Fin-Swarm | Rs {loss:,.0f} |\n")
    f.write(f"| Saved | Rs {saved:,.0f} ({saved/no_system_loss:.1%}) |\n\n")
    f.write(f"Confusion at best threshold: TP={tp} FP={fp} FN={fn} TN={tn}\n\n")
    f.write("Limitation: synthetic data. Crore-level proof needs a real labelled dataset and live traffic.\n")
