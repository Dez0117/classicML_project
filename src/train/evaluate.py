from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_classification_metrics(y_true: Any, y_pred: Any, y_proba: Any | None) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
    }
    if y_proba is not None:
        if isinstance(y_proba, np.ndarray) and y_proba.ndim == 2:
            positive_class = y_proba[:, 1]
        else:
            positive_class = y_proba
        metrics["roc_auc"] = float(roc_auc_score(y_true, positive_class))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="ClassicML metric helper")
    parser.parse_args()

