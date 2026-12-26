import time
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

fraud_cases = [
    {"amount": 95000+i*1000, "hour": 3, "day_of_week": 6, "is_international": 1,
     "num_transactions_last_24h": 25, "avg_amount_last_30d": 500,
     "distance_from_home_km": 8000} for i in range(15)
]
normal_cases = [
    {"amount": 450+i*20, "hour": 14, "day_of_week": 2, "is_international": 0,
     "num_transactions_last_24h": 2, "avg_amount_last_30d": 500,
     "distance_from_home_km": 5} for i in range(15)
]

cases = [(c, 1) for c in fraud_cases] + [(c, 0) for c in normal_cases]
tp = fp = tn = fn = 0
latencies = []

for payload, actual in cases:
    start = time.time()
    r = client.post("/predict", json=payload)
    latencies.append((time.time() - start) * 1000)
    decision = r.json()["decision"]
    predicted = 1 if decision in ("BLOCK", "REVIEW") else 0
    if predicted == 1 and actual == 1: tp += 1
    elif predicted == 1 and actual == 0: fp += 1
    elif predicted == 0 and actual == 0: tn += 1
    else: fn += 1

accuracy = (tp + tn) / len(cases)
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
avg_latency = sum(latencies) / len(latencies)

print(f"Total: {len(cases)}")
print(f"Accuracy: {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
print(f"Avg latency: {avg_latency:.1f} ms")

with open("EVALS.md", "w") as f:
    f.write("# Fin-Swarm Evals\n\n")
    f.write(f"- Test cases: {len(cases)} (15 fraud, 15 normal)\n")
    f.write(f"- Accuracy: {accuracy:.2%}\n")
    f.write(f"- Precision: {precision:.2%}\n")
    f.write(f"- Recall: {recall:.2%}\n")
    f.write(f"- Confusion: TP={tp} FP={fp} TN={tn} FN={fn}\n")
    f.write(f"- Avg latency: {avg_latency:.1f} ms\n")
