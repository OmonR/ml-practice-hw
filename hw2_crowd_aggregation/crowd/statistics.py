"""Описательные статистики разметки — по ним сравниваем синтетику с реальными датасетами."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crowd.data import CrowdDataset

MIN_TASKS_FOR_WORKER_ACCURACY = 10


def label_count_matrix(answers: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    """Таблица задание × класс: сколько раз задание получило каждую метку."""
    counts = pd.crosstab(answers["task"], answers["label"])
    return counts.reindex(columns=range(n_classes), fill_value=0)


def gini(values: np.ndarray) -> float:
    """Коэффициент Джини (0 — все поровну, 1 — всё у одного)."""
    sorted_values = np.sort(np.asarray(values, dtype=np.float64))
    n = len(sorted_values)
    if n == 0 or sorted_values.sum() == 0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return float(2 * np.sum(ranks * sorted_values) / (n * sorted_values.sum()) - (n + 1) / n)


def krippendorff_alpha_nominal(counts: np.ndarray) -> float:
    """α Криппендорфа для номинальной шкалы при переменном числе оценок на задание.

    counts — матрица (задания × классы). Задания с одной оценкой не участвуют.
    α = 1 - D_o / D_e, где D_o — наблюдаемое, D_e — ожидаемое по маргиналам несогласие.
    """
    counts = counts[counts.sum(axis=1) >= 2].astype(np.float64)
    pair_weight = 1.0 / (counts.sum(axis=1) - 1.0)
    coincidence = (counts * pair_weight[:, None]).T @ counts
    coincidence -= np.diag((counts * pair_weight[:, None]).sum(axis=0))
    marginals = coincidence.sum(axis=1)
    total = marginals.sum()
    observed = (total - np.trace(coincidence)) / total
    expected = (total**2 - np.sum(marginals**2)) / (total * (total - 1.0))
    return float(1.0 - observed / expected)


def worker_accuracy(dataset: CrowdDataset, min_tasks: int = 1) -> pd.Series:
    """Точность каждого исполнителя относительно эталона (по заданиям, где эталон известен)."""
    merged = dataset.answers.join(dataset.truth.rename("truth"), on="task", how="inner")
    grouped = (merged["label"] == merged["truth"]).groupby(merged["worker"])
    accuracy = grouped.mean()
    return accuracy[grouped.size() >= min_tasks]


def summarize(dataset: CrowdDataset) -> dict[str, float | str | int]:
    """Сводка, сопоставимая между любыми датасетами."""
    answers = dataset.answers
    per_task = answers.groupby("task").size()
    per_worker = answers.groupby("worker").size()
    counts = label_count_matrix(answers, dataset.n_classes).to_numpy()
    top_share = counts.max(axis=1) / counts.sum(axis=1)
    multi = counts.sum(axis=1) >= 2
    accuracy = worker_accuracy(dataset, MIN_TASKS_FOR_WORKER_ACCURACY)
    n_top_workers = max(1, int(np.ceil(0.1 * len(per_worker))))
    label_freq = answers["label"].value_counts(normalize=True)
    truth_freq = dataset.truth.value_counts(normalize=True)

    return {
        "dataset": dataset.name,
        "n_classes": dataset.n_classes,
        "n_tasks": int(answers["task"].nunique()),
        "n_workers": int(answers["worker"].nunique()),
        "n_answers": len(answers),
        "answers_per_task_mean": float(per_task.mean()),
        "answers_per_task_cv": float(per_task.std() / per_task.mean()),
        "tasks_per_worker_median": float(per_worker.median()),
        "tasks_per_worker_mean": float(per_worker.mean()),
        "worker_activity_gini": gini(per_worker.to_numpy()),
        "top10pct_workers_answer_share": float(
            per_worker.sort_values(ascending=False).iloc[:n_top_workers].sum() / len(answers)
        ),
        "unanimous_task_share": float(np.mean(top_share[multi] == 1.0)),
        "krippendorff_alpha": krippendorff_alpha_nominal(counts),
        "worker_acc_mean": float(accuracy.mean()),
        "worker_acc_std": float(accuracy.std()),
        "worker_acc_q10": float(accuracy.quantile(0.1)),
        "worker_acc_q90": float(accuracy.quantile(0.9)),
        "label_vs_truth_tv": 0.5 * float(label_freq.sub(truth_freq, fill_value=0.0).abs().sum()),
    }
