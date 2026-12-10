"""Итеративный псевдолейблинг (self-training) на неразмеченных реальных транскриптах."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from fraudcalls.data import Conversation
from fraudcalls.training import Classifier

logger = logging.getLogger(__name__)


@dataclass
class PseudoLabelConfig:
    n_rounds: int = 3
    initial_threshold: float = 0.95  # порог уверенности на первом раунде
    final_threshold: float = 0.80  # порог на последнем раунде (постепенно отпускаем)
    max_per_class_fraction: float = 0.5  # не больше такой доли псевдометок от одного класса
    pseudo_weight: float = 0.5  # вес псевдоразмеченных примеров в функции потерь
    retrain_from_scratch: bool = False  # True — каждый раунд с нуля; False — дообучаем модель
    finetune_stages: int = 1  # сколько стадий дообучать при retrain_from_scratch=False


@dataclass
class PseudoLabelRound:
    round_index: int
    threshold: float
    n_selected: int
    class_histogram: dict[int, int]
    mean_confidence: float


def select_confident(
    proba: np.ndarray, threshold: float, max_per_class_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Индексы и метки уверенных примеров с ограничением доли на класс (против коллапса
    в один класс, который любит self-training)."""
    confidence = proba.max(axis=1)
    labels = proba.argmax(axis=1)
    selected = np.flatnonzero(confidence >= threshold)
    if len(selected) == 0:
        return selected, labels[selected]
    limit = max(1, int(max_per_class_fraction * len(selected)))
    kept = []
    for cls in np.unique(labels[selected]):
        members = selected[labels[selected] == cls]
        members = members[np.argsort(-confidence[members])][:limit]
        kept.append(members)
    selected = np.sort(np.concatenate(kept))
    return selected, labels[selected]


def self_training(
    make_classifier,
    train: list[Conversation],
    train_labels: np.ndarray,
    unlabeled: list[Conversation],
    val: list[Conversation],
    val_labels: np.ndarray,
    config: PseudoLabelConfig,
    initial_classifier: Classifier | None = None,
) -> tuple[Classifier, list[PseudoLabelRound]]:
    """Раунд r: обучаем модель на размеченных + псевдоразмеченных, предсказываем пул,
    отбираем уверенные примеры с порогом, убывающим от initial_threshold к final_threshold.

    initial_classifier — уже обученная на размеченных данных модель (экономит один прогон).
    """
    classifier = initial_classifier or make_classifier()
    if initial_classifier is None:
        classifier.fit(train, train_labels, val, val_labels)
    rounds: list[PseudoLabelRound] = []
    thresholds = np.linspace(config.initial_threshold, config.final_threshold, config.n_rounds)
    for round_index, threshold in enumerate(thresholds):
        proba = classifier.predict_proba(unlabeled)
        selected, pseudo = select_confident(proba, threshold, config.max_per_class_fraction)
        classes, counts = np.unique(pseudo, return_counts=True)
        histogram = dict(zip(classes.tolist(), counts.tolist(), strict=True))
        rounds.append(
            PseudoLabelRound(
                round_index,
                float(threshold),
                len(selected),
                histogram,
                float(proba.max(axis=1)[selected].mean()) if len(selected) else float("nan"),
            )
        )
        logger.info(
            "pseudo-label round %d: threshold=%.2f selected=%d classes=%s",
            round_index,
            threshold,
            len(selected),
            histogram,
        )
        if len(selected) == 0:
            break
        combined = train + [unlabeled[i] for i in selected]
        combined_labels = np.concatenate([train_labels, pseudo])
        weights = np.concatenate(
            [np.ones(len(train)), np.full(len(selected), config.pseudo_weight)]
        )
        if config.retrain_from_scratch:
            classifier = make_classifier()
            classifier.fit(combined, combined_labels, val, val_labels, sample_weights=weights)
        else:
            # Дообучение: последняя стадия расписания (все слои, полная аугментация)
            classifier.continue_training(
                combined,
                combined_labels,
                val,
                val_labels,
                sample_weights=weights,
                n_stages=config.finetune_stages,
            )
    return classifier, rounds
