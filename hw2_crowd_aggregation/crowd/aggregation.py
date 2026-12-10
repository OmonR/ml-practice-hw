"""Методы агрегации ответов асессоров: Majority Vote, Weighted Majority Vote, Dawid–Skene.

Все методы принимают DataFrame answers (task, worker, label) и возвращают Series task -> label.
Вероятностные версии (``*_proba``) возвращают DataFrame task × class с апостериорными
вероятностями — они нужны для оценки калибровки и для выбора заданий на доразметку.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crowd.statistics import label_count_matrix

EPS = 1e-12


def majority_vote_proba(answers: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    """Доля голосов за каждый класс. Ничьи разрешаются детерминированно в argmax (меньший класс)."""
    counts = label_count_matrix(answers, n_classes)
    return counts.div(counts.sum(axis=1), axis=0)


def majority_vote(answers: pd.DataFrame, n_classes: int) -> pd.Series:
    return majority_vote_proba(answers, n_classes).idxmax(axis=1).rename("label")


def golden_set_weights(
    golden_answers: pd.DataFrame, prior_correct: float = 1.0, prior_total: float = 2.0
) -> pd.Series:
    """Точность исполнителя на контрольных заданиях со сглаживанием Лапласа.

    golden_answers: worker, label, truth. Исполнители без контрольных ответов получат
    априорную точность prior_correct / prior_total (0.5 по умолчанию).
    """
    correct = (golden_answers["label"] == golden_answers["truth"]).groupby(golden_answers["worker"])
    return (correct.sum() + prior_correct) / (correct.count() + prior_total)


def agreement_weights(answers: pd.DataFrame, n_classes: int) -> pd.Series:
    """Точность исполнителя относительно MV по остальным ответам (leave-one-out).

    Не требует контрольных заданий: веса считаются только по согласию с другими.
    """
    counts = label_count_matrix(answers, n_classes)
    own = np.eye(n_classes)[answers["label"].to_numpy()]
    others = counts.loc[answers["task"]].to_numpy() - own
    has_others = others.sum(axis=1) > 0
    agrees = (others.argmax(axis=1) == answers["label"].to_numpy()) & has_others
    frame = pd.DataFrame({"worker": answers["worker"], "agree": agrees, "valid": has_others})
    grouped = frame.groupby("worker")
    return (grouped["agree"].sum() + 1.0) / (grouped["valid"].sum() + 2.0)


def accuracy_to_log_odds_weight(accuracy: pd.Series, n_classes: int) -> pd.Series:
    """Оптимальный вес WMV для симметричной модели ошибок: w = log(p (C-1) / (1 - p)).

    Это следует из наивного Байеса: если исполнитель прав с вероятностью p, а ошибается
    равновероятно на один из C-1 классов, то логарифм отношения правдоподобия голоса
    за класс y против любого другого класса равен ровно этой величине. При p = 1/C вес 0,
    при p < 1/C вес отрицательный — голос такого исполнителя свидетельствует против метки.
    """
    p = accuracy.clip(EPS, 1 - EPS)
    return np.log(p * (n_classes - 1) / (1 - p))


def weighted_majority_vote_proba(
    answers: pd.DataFrame, weights: pd.Series, n_classes: int
) -> pd.DataFrame:
    """Softmax по взвешенным голосам: при логарифмических весах это апостериорная вероятность
    наивного Байеса с равномерным априором."""
    w = answers["worker"].map(weights).fillna(0.0).to_numpy()
    scores = (
        pd.DataFrame(
            np.eye(n_classes)[answers["label"].to_numpy()] * w[:, None],
            index=answers["task"],
        )
        .groupby(level=0)
        .sum()
    )
    scores = scores.reindex(columns=range(n_classes), fill_value=0.0)
    shifted = scores.sub(scores.max(axis=1), axis=0)
    proba = np.exp(shifted)
    return proba.div(proba.sum(axis=1), axis=0)


def weighted_majority_vote(answers: pd.DataFrame, weights: pd.Series, n_classes: int) -> pd.Series:
    return weighted_majority_vote_proba(answers, weights, n_classes).idxmax(axis=1).rename("label")


class DawidSkene:
    """EM-алгоритм Dawid & Skene (1979).

    Модель: у задания скрытая истинная метка y ~ Categorical(π); исполнитель w, видя истинный
    класс c, ставит метку l с вероятностью Θ_w[c, l] (матрица ошибок). Ответы условно независимы.

    E-шаг: q(y_t = c) ∝ π_c · Π_{(w,l) ∈ ответы t} Θ_w[c, l]
    M-шаг: π_c = mean_t q_tc;  Θ_w[c, l] ∝ Σ_{t: w ответил l} q_tc  (+ сглаживание)

    Инициализация — Majority Vote (в оригинале именно так). Сглаживание Дирихле с параметром
    ``smoothing`` защищает от нулевых вероятностей для редко встречающихся исполнителей.
    """

    def __init__(
        self, n_classes: int, n_iter: int = 50, tol: float = 1e-6, smoothing: float = 0.01
    ) -> None:
        self.n_classes = n_classes
        self.n_iter = n_iter
        self.tol = tol
        self.smoothing = smoothing
        self.class_prior_: np.ndarray | None = None
        self.confusion_: dict[str, np.ndarray] | None = None
        self.posterior_: pd.DataFrame | None = None
        self.log_likelihood_history_: list[float] = []

    def fit(
        self, answers: pd.DataFrame, initial_posterior: pd.DataFrame | None = None
    ) -> DawidSkene:
        tasks = pd.Index(sorted(answers["task"].unique()))
        workers = pd.Index(sorted(answers["worker"].unique()))
        t = tasks.get_indexer(answers["task"])
        w = workers.get_indexer(answers["worker"])
        labels = answers["label"].to_numpy()
        C = self.n_classes

        if initial_posterior is None:
            initial_posterior = majority_vote_proba(answers, C)
        q = initial_posterior.reindex(index=tasks, columns=range(C), fill_value=0.0).to_numpy()
        q = q / q.sum(axis=1, keepdims=True)

        self.log_likelihood_history_ = []
        for _ in range(self.n_iter):
            # M-шаг
            prior = q.mean(axis=0)
            confusion = np.full((len(workers), C, C), self.smoothing)
            np.add.at(confusion, (w, slice(None), labels), q[t])
            # Строка без наблюдений (исполнитель не видел класс c) без сглаживания даёт 0/0:
            # оставляем для неё равномерное распределение
            row_sums = confusion.sum(axis=2, keepdims=True)
            confusion = np.where(row_sums > 0, confusion / np.maximum(row_sums, EPS), 1.0 / C)
            # E-шаг (в логарифмах)
            log_q = np.tile(np.log(prior + EPS), (len(tasks), 1))
            np.add.at(log_q, t, np.log(confusion[w, :, labels] + EPS))
            log_norm = np.logaddexp.reduce(log_q, axis=1)
            new_q = np.exp(log_q - log_norm[:, None])
            self.log_likelihood_history_.append(float(log_norm.sum()))
            converged = np.abs(new_q - q).max() < self.tol
            q = new_q
            if converged:
                break

        self.class_prior_ = prior
        self.confusion_ = dict(zip(workers, confusion, strict=True))
        self.posterior_ = pd.DataFrame(q, index=tasks, columns=range(C))
        return self

    def predict(self) -> pd.Series:
        if self.posterior_ is None:
            raise RuntimeError("DawidSkene is not fitted")
        return self.posterior_.idxmax(axis=1).rename("label")

    def worker_accuracy(self) -> pd.Series:
        """Оценка точности исполнителя из его матрицы ошибок: Σ_c π_c Θ_w[c, c]."""
        if self.confusion_ is None or self.class_prior_ is None:
            raise RuntimeError("DawidSkene is not fitted")
        return pd.Series(
            {w: float(self.class_prior_ @ np.diag(m)) for w, m in self.confusion_.items()}
        )
