"""Metrics are computed per seed, pooling records within that seed."""
import numpy as np
from sklearn.metrics import confusion_matrix, matthews_corrcoef, precision_recall_fscore_support

METRICS = ("accuracy_percent", "balanced_accuracy_percent", "macro_f1_percent", "N_F1",
           "non_N_F1", "non_N_precision", "non_N_recall", "weighted_f1_percent", "MCC")


def validate_predictions(labels, probabilities):
    y = np.asarray(labels)
    p = np.asarray(probabilities)
    if y.ndim != 1 or p.shape != (len(y), 2) or not len(y):
        raise ValueError("Expected nonempty labels (B,) and probabilities (B,2).")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Labels must be 0/1 and scores must be finite.")
    if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Expected nonnegative two-class softmax scores summing to 1.")
    return y.astype(np.int8), p


def score(labels, probabilities):
    y, p = validate_predictions(labels, probabilities)
    predicted = p.argmax(axis=1)  # Exact ties choose index 0, as in the original software.
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=[0, 1], zero_division=0)
    return {
        "examples": int(len(y)), "class_counts": support.astype(int).tolist(),
        "accuracy_percent": float(100 * np.trace(cm) / len(y)),
        "balanced_accuracy_percent": float(100 * recall.mean()),
        "macro_f1_percent": float(100 * f1.mean()),
        "N_F1": float(100 * f1[0]), "non_N_F1": float(100 * f1[1]),
        "non_N_precision": float(100 * precision[1]), "non_N_recall": float(100 * recall[1]),
        "weighted_f1_percent": float(100 * np.average(f1, weights=support)),
        "MCC": float(matthews_corrcoef(y, predicted)),
        "confusion_matrix_true_rows_predicted_columns": cm.tolist(),
        "absent_true_classes": [name for name, count in zip(["N", "non-N"], support) if not count],
        "absent_class_rule": "Fixed-label macro metrics use zero recall/F1 for an absent class; inspect support.",
    }


def aggregate(rows):
    if len(rows) < 2:
        raise ValueError("At least two seed results are required for sample SD.")
    return {key: {"mean": float(np.mean([r[key] for r in rows])),
                  "sample_sd": float(np.std([r[key] for r in rows], ddof=1))}
            for key in METRICS}
