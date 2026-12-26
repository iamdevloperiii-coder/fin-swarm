# Real Dataset Eval

Dataset: OpenML creditcard (284,807 real transactions, 0.17% fraud)
ROC-AUC: 0.8287
PR-AUC: 0.5377
Precision: 0.5034
Recall: 0.7551
Train+predict sec: 1.2

Note: V1-V28 are PCA-anonymized by the bank, so SHAP reasons
are not human-readable here. That is why the synthetic system
keeps named features for explainability.