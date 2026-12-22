"""Four-class classification metrics for BLA / PMO / MYB / MMZ.

Uses fixed label order rather than assuming every class is predicted.
"""

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


CLASS_NAMES = ("BLA", "PMO", "MYB", "MMZ")


def classification_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Compute accuracy, macro-F1, and per-class precision/recall/F1/support."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Nonempty and equally sized label sequences are required")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        average=None,
        zero_division=0,
    )

    per_class = {}
    for index, class_name in enumerate(CLASS_NAMES):
        per_class[class_name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
    }
