"""Разбор расхождений между Majority Vote и Dawid–Skene."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crowd.aggregation import DawidSkene, majority_vote
from crowd.data import CrowdDataset
from crowd.statistics import label_count_matrix


def disagreement_summary(dataset: CrowdDataset, model: DawidSkene) -> dict[str, float | int]:
    """Сколько заданий MV и DS размечают по-разному и кто из них чаще прав.

    Рассматриваются только задания со строгим большинством (без ничьих): там расхождение —
    это именно «DS переголосовал большинство», а не разный способ разрешать ничью.
    """
    mv = majority_vote(dataset.answers, dataset.n_classes)
    ds = model.predict().loc[mv.index]
    counts = label_count_matrix(dataset.answers, dataset.n_classes).loc[mv.index].to_numpy()
    top = np.sort(counts, axis=1)
    strict = top[:, -1] > top[:, -2]
    disagree = (mv != ds).to_numpy() & strict
    tasks = mv.index[disagree]
    truth = dataset.truth.reindex(tasks).dropna()
    tasks = truth.index
    return {
        "n_tasks": len(mv),
        "n_disagreements": int(disagree.sum()),
        "n_with_truth": len(tasks),
        "mv_correct": float((mv.loc[tasks] == truth).mean()),
        "ds_correct": float((ds.loc[tasks] == truth).mean()),
        "both_wrong": float(((mv.loc[tasks] != truth) & (ds.loc[tasks] != truth)).mean()),
    }


def disagreement_examples(
    dataset: CrowdDataset,
    model: DawidSkene,
    worker_info: pd.DataFrame | None = None,
    n_examples: int = 5,
    seed: int = 0,
) -> list[pd.DataFrame]:
    """Таблицы ответов по заданиям, где строгое большинство за одну метку, а DS — за другую.

    В каждой таблице: кто что ответил, оценка точности исполнителя по DS и (для синтетики)
    его архетип и истинная точность. Атрибуты таблицы: task, truth, mv, ds, posterior.
    """
    mv = majority_vote(dataset.answers, dataset.n_classes)
    ds = model.predict().loc[mv.index]
    counts = label_count_matrix(dataset.answers, dataset.n_classes).loc[mv.index].to_numpy()
    top = np.sort(counts, axis=1)
    candidates = mv.index[(mv != ds).to_numpy() & (top[:, -1] > top[:, -2])]
    candidates = [t for t in candidates if t in dataset.truth.index]
    rng = np.random.default_rng(seed)
    # Половина примеров — где прав DS, половина — где прав MV (если такие есть)
    ds_right = [t for t in candidates if ds[t] == dataset.truth[t]]
    mv_right = [t for t in candidates if mv[t] == dataset.truth[t]]
    chosen = list(
        rng.choice(ds_right, size=min((n_examples + 1) // 2, len(ds_right)), replace=False)
    )
    chosen += list(
        rng.choice(mv_right, size=min(n_examples - len(chosen), len(mv_right)), replace=False)
    )
    accuracy = model.worker_accuracy()
    names = dict(enumerate(dataset.class_names))
    examples = []
    for task in chosen:
        rows = dataset.answers[dataset.answers["task"] == task][["worker", "label"]].copy()
        rows["label"] = rows["label"].map(names)
        rows["ds_worker_accuracy"] = rows["worker"].map(accuracy).round(3)
        if worker_info is not None:
            rows = rows.join(worker_info, on="worker")
        rows.attrs = {
            "task": task,
            "truth": names[int(dataset.truth[task])],
            "mv": names[int(mv[task])],
            "ds": names[int(ds[task])],
            "posterior": model.posterior_.loc[task].round(3).to_dict(),
        }
        examples.append(rows.reset_index(drop=True))
    return examples
