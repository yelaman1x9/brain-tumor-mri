"""Metrics. Macro F1 (the main metric) is the plain mean of the per-class F1 scores,
so every class counts equally even though glioma has twice as many images as meningioma."""
from itertools import permutations

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.dataset import CLASS_NAMES

LABELS = list(range(len(CLASS_NAMES)))


def compute_metrics(y_true, y_pred) -> dict:
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    metrics = {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": per_class.mean()}
    metrics.update({f"f1_{name}": score for name, score in zip(CLASS_NAMES, per_class)})
    return {name: float(value) for name, value in metrics.items()}


def get_confusion_matrix(y_true, y_pred):
    """Rows = true class, columns = predicted class."""
    return confusion_matrix(y_true, y_pred, labels=LABELS)


def confused_pairs(cm) -> pd.DataFrame:
    """All (true, predicted) error types, most frequent first."""
    rows = [
        {
            "true": CLASS_NAMES[t],
            "predicted": CLASS_NAMES[p],
            "count": int(cm[t, p]),
            "share_of_true_class": round(cm[t, p] / max(cm[t].sum(), 1), 4),
        }
        for t, p in permutations(LABELS, 2)
    ]
    return pd.DataFrame(rows).sort_values("count", ascending=False, kind="stable")
