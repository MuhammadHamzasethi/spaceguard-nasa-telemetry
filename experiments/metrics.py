"""The same scores the notebook reports."""

from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def score(y_true, probability, threshold=0.5):
    """All scores for one set of predictions. A sample is flagged when its probability reaches the threshold."""
    y_pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": float(fp / (fp + tn)),
        "roc_auc": roc_auc_score(y_true, probability),
        "pr_auc": average_precision_score(y_true, probability),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def flag_everything_f1(y_true):
    """F1 of the laziest possible detector. A useful model has to beat this."""
    share = float(y_true.mean())
    return 2 * share / (share + 1)
