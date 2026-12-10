"""Метрики классификации и раннего обнаружения."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from fraudcalls.data import CLASS_TO_ID, NORMAL

NORMAL_ID = CLASS_TO_ID[NORMAL]


def fraud_probability(proba: np.ndarray) -> np.ndarray:
    """P(fraud) = 1 - P(normal): сумма вероятностей всех мошеннических классов."""
    return 1.0 - proba[:, NORMAL_ID]


def classification_metrics(labels: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Многоклассовые метрики плюс бинарные (fraud / normal), которые важны для продукта."""
    predicted = proba.argmax(axis=1)
    is_fraud_true = labels != NORMAL_ID
    is_fraud_pred = predicted != NORMAL_ID
    metrics = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "binary_f1": float(f1_score(is_fraud_true, is_fraud_pred)),
        "fraud_recall": float(is_fraud_pred[is_fraud_true].mean())
        if is_fraud_true.any()
        else np.nan,
        "false_alarm_rate": float(is_fraud_pred[~is_fraud_true].mean())
        if (~is_fraud_true).any()
        else np.nan,
    }
    if is_fraud_true.any() and (~is_fraud_true).any():
        metrics["binary_auc"] = float(roc_auc_score(is_fraud_true, fraud_probability(proba)))
    return metrics


def binary_metrics(is_fraud: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Для cross-domain выборки, где типы мошенничества неизвестны модели."""
    predicted_fraud = proba.argmax(axis=1) != NORMAL_ID
    metrics = {
        "fraud_recall": float(predicted_fraud[is_fraud].mean()),
        "binary_f1": float(f1_score(is_fraud, predicted_fraud)),
    }
    if (~is_fraud).any():
        metrics["false_alarm_rate"] = float(predicted_fraud[~is_fraud].mean())
        metrics["binary_auc"] = float(roc_auc_score(is_fraud, fraud_probability(proba)))
    return metrics
