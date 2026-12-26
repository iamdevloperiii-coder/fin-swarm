import time
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score

print("downloading real credit card fraud data...")
data = fetch_openml(data_id=1597, as_frame=True)
X, y = data.data, data.target.astype(int)
print("rows:", len(X), "fraud %:", round(y.mean()*100, 3))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
model = HistGradientBoostingClassifier(random_state=42)
t0 = time.time(); model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
lines = [
 "# Real Dataset Eval", "",
 "Dataset: OpenML creditcard (284,807 real transactions, 0.17% fraud)",
 f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}",
 f"PR-AUC: {average_precision_score(y_test, proba):.4f}",
 f"Precision: {precision_score(y_test, pred):.4f}",
 f"Recall: {recall_score(y_test, pred):.4f}",
 f"Train+predict sec: {time.time()-t0:.1f}",
 "", "Note: V1-V28 are PCA-anonymized by the bank, so SHAP reasons",
 "are not human-readable here. That is why the synthetic system",
 "keeps named features for explainability.",
]
open("REAL_EVAL.md", "w").write("\n".join(lines))
print("\n".join(lines))
