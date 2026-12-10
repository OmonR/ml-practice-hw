"""Метрики качества агрегации."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def evaluate(predicted: pd.Series, truth: pd.Series, n_classes: int) -> dict[str, float]:
    """Accuracy и macro-F1 по заданиям с известным эталоном."""
    common = predicted.index.intersection(truth.index)
    y_true = truth.loc[common].to_numpy()
    y_pred = predicted.loc[common].to_numpy()
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=range(n_classes))),
        "n_evaluated": len(common),
    }


def expected_calibration_error(proba: pd.DataFrame, truth: pd.Series, n_bins: int = 10) -> float:
    """ECE по уверенности в предсказанной метке: насколько «уверенность 0.9» значит 90% верных."""
    common = proba.index.intersection(truth.index)
    confidence = proba.loc[common].max(axis=1).to_numpy()
    correct = proba.loc[common].idxmax(axis=1).to_numpy() == truth.loc[common].to_numpy()
    bins = np.clip((confidence * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def accuracy_by_difficulty(
    predicted: pd.Series, truth: pd.Series, difficulty: pd.Series, n_bins: int = 4
) -> pd.Series:
    """Точность в квантильных корзинах трудности задания (только для симуляции)."""
    common = predicted.index.intersection(truth.index)
    frame = pd.DataFrame(
        {
            "correct": predicted.loc[common].to_numpy() == truth.loc[common].to_numpy(),
            "bin": pd.qcut(difficulty.loc[common], n_bins, labels=False, duplicates="drop"),
        }
    )
    return frame.groupby("bin")["correct"].mean()
