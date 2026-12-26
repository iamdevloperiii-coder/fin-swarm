import time, random
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from main import app
random.seed(7)
client = TestClient(app)
cases = []
def avg(): return random.choice([300,500,800,1200,2000,5000])
for i in range(100):
    a = avg(); hard = i >= 50
    cases.append(({"amount": round(a*random.uniform(1,4) if hard else a*random.uniform(5,100),2),
      "hour": random.randint(9,18) if hard else random.choice([0,1,2,3,23]),
      "day_of_week": random.randint(0,6),
      "is_international": 0 if hard else random.choice([1,1,0]),
      "num_transactions_last_24h": random.randint(1,5) if hard else random.randint(5,30),
      "avg_amount_last_30d": a,
      "distance_from_home_km": random.randint(0,50) if hard else random.randint(100,12000)},1))
for i in range(4900):
    a = avg(); hard = i >= 4400
    cases.append(({"amount": round(a*random.uniform(3,15) if hard else a*random.uniform(0.2,3),2),
      "hour": random.choice([0,1,23,14]) if hard else random.randint(6,23),
      "day_of_week": random.randint(0,6),
      "is_international": 1 if hard else random.choice([0,0,0,0,1]),
      "num_transactions_last_24h": random.randint(4,10) if hard else random.randint(0,8),
      "avg_amount_last_30d": a,
      "distance_from_home_km": random.randint(500,6000) if hard else random.randint(0,300)},0))
random.shuffle(cases)
y,p,amt,lat = [],[],[],[]
for payload,actual in cases:
    s=time.time(); d=client.post("/predict",json=payload).json()
    lat.append((time.time()-s)*1000); y.append(actual); p.append(d["fraud_probability"]); amt.append(payload["amount"])
best=None
for t in [i/100 for i in range(5,100,5)]:
    pred=[1 if x>=t else 0 for x in p]
    tn,fp,fn,tp=confusion_matrix(y,pred).ravel()
    loss=sum(amt[i] for i in range(len(y)) if y[i]==1 and pred[i]==0)+fp*500
    if best is None or loss<best[1]: best=(t,loss,tp,fp,fn,tn)
t,loss,tp,fp,fn,tn=best
total=sum(amt[i] for i in range(len(y)) if y[i]==1); saved=total-loss
prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
lat.sort(); p95=lat[int(len(lat)*0.95)]
print(f"ROC-AUC {roc_auc_score(y,p):.3f} PR-AUC {average_precision_score(y,p):.3f}")
print(f"Threshold {t} Precision {prec:.2%} Recall {rec:.2%} TP={tp} FP={fp} FN={fn}")
print(f"p95 {p95:.1f} ms Saved Rs {saved:,.0f} ({saved/total:.1%})")
with open("EVALS.md","w") as f:
    f.write("# Fin-Swarm Evals\n\n5000 cases, 2% fraud, seed=7. Includes hard cases: "
            "low-amount local daytime fraud and high-amount international travel (normal).\n"
            "Cost: missed fraud = amount lost, false block = Rs 500.\n\n")
    f.write("| Metric | Value |\n|---|---|\n")
    f.write(f"| ROC-AUC | {roc_auc_score(y,p):.3f} |\n| PR-AUC | {average_precision_score(y,p):.3f} |\n")
    f.write(f"| Best threshold | {t} |\n| Precision | {prec:.2%} |\n| Recall | {rec:.2%} |\n")
    f.write(f"| p95 latency | {p95:.1f} ms |\n| Saved | Rs {saved:,.0f} ({saved/total:.1%}) |\n\n")
    f.write(f"Confusion: TP={tp} FP={fp} FN={fn} TN={tn}\n\n")
    f.write("Limitation: synthetic data, even hard cases are invented. "
            "Next proof step: real labelled dataset (IEEE-CIS / Kaggle credit card fraud).\n")
