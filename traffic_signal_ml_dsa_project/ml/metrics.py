import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

LOCAL_OCCUPANCY_THRESHOLDS = (0.5, 0.9)


def congestion_metrics(actual, predicted, thresholds, class_names):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    class_ids = np.arange(len(class_names))
    actual_classes = np.digitize(actual, thresholds)
    predicted_classes = np.digitize(predicted, thresholds)

    high_actual = actual_classes == class_ids[-1]
    high_gini = None
    if np.any(high_actual) and np.any(~high_actual):
        high_gini = float(2 * roc_auc_score(high_actual, predicted) - 1)

    matrix = confusion_matrix(
        actual_classes, predicted_classes, labels=class_ids
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        actual_classes,
        predicted_classes,
        labels=class_ids,
        zero_division=0,
    )
    return {
        "classes": list(class_names),
        "confusion_matrix": matrix.tolist(),
        "precision": {
            name: float(value) for name, value in zip(class_names, precision)
        },
        "recall": {
            name: float(value) for name, value in zip(class_names, recall)
        },
        "f1": {name: float(value) for name, value in zip(class_names, f1)},
        "support": {
            name: int(value) for name, value in zip(class_names, support)
        },
        "macro_f1": float(np.mean(f1)),
        "high_congestion_gini": high_gini,
    }