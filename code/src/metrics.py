"""Evaluation metrics.

Low-level detection = mean of the detection rates at 5% and 10%, using the levels that the
evaluated data contain (e.g. MultiFloral has no 10% samples, so only its 5% rate is used).
Selection score = mean of low-level detection and (1 - false alarm rate).
"""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

LEVELS = [5, 10, 25, 50]
LOW = [5, 10]


def evaluate(y_true, y_pred, conc):
    y_true, y_pred, conc = map(np.asarray, (y_true, y_pred, conc))
    pure = y_true == 0
    out = {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "false_alarm": float((y_pred[pure] == 1).mean()),
    }
    for c in LEVELS:
        m = conc == c
        out[f"detect_{c}"] = float((y_pred[m] == 1).mean()) if m.any() else np.nan
    low = [out[f"detect_{c}"] for c in LOW if not np.isnan(out[f"detect_{c}"])]
    out["low_level_detection"] = float(np.mean(low))
    out["selection_score"] = (out["low_level_detection"] + 1 - out["false_alarm"]) / 2
    return out
