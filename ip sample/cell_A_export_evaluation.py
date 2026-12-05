# ===== NEW CELL A: export hold-out evaluation for the dashboard =====
# INSERT: directly AFTER the cell containing  joblib.dump(pipeline, "fraud_detection_pipeline.pkl")
# and run it in the SAME session (train_test_split has no random_state, so a re-run gives a different split).
# Produces model_metrics.json next to the notebook; copy it into the app folder.
import json
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)

COST_FN, COST_FP = 100.0, 1.0   # ASSUMPTION: relative cost of a missed fraud vs. a false alarm. Edit to your business.

def evaluate_model(fitted_pipeline, X, y, threshold=0.5, deployed=False):
    proba = fitted_pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "deployed": deployed,
        "metrics": {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
                    "recall": recall_score(y, pred), "f1": f1_score(y, pred),
                    "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
                    "specificity": tn / (tn + fp), "mcc": matthews_corrcoef(y, pred)},
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }, proba

results = {}
results["Logistic Regression"], proba = evaluate_model(pipeline, X_test, y_test, deployed=True)
# If you later train other models as full pipelines, add them the same way, e.g.:
# results["Random Forest"], _ = evaluate_model(rf_pipeline, X_test, y_test)

# Threshold sweep for the deployed model (use a separate validation split for the final choice;
# this sweep on the test set is for exploration and is optimistic).
y_arr = np.asarray(y_test).astype(int)
grid = sorted(set(np.round(np.r_[np.arange(0.05, 0.96, 0.05), 0.97, 0.98, 0.99, 0.995, 0.999], 3)))
sweep = []
for t in grid:
    pred = proba >= t
    tp = int((pred & (y_arr == 1)).sum()); fp = int((pred & (y_arr == 0)).sum()); fn = int((~pred & (y_arr == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    sweep.append({"threshold": float(t), "precision": prec, "recall": rec,
                  "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                  "flagged": tp + fp, "false_positives": fp, "false_negatives": fn,
                  "cost": fn * COST_FN + fp * COST_FP})
best = min(sweep, key=lambda r: r["cost"])
payload = {"models": results, "threshold_table": sweep,
           "recommended": {"threshold": best["threshold"], "precision": best["precision"], "recall": best["recall"],
                           "assumption": f"a missed fraud costs {COST_FN:g}x a false alarm"}}
with open("model_metrics.json", "w") as fh:
    json.dump(payload, fh, indent=2, default=float)
print("Saved model_metrics.json | suggested threshold:", best["threshold"])