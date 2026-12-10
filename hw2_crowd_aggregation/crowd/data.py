"""Единый формат краудсорсинговых данных и загрузчики реальных датасетов.

Формат ответов как в crowd-kit: DataFrame со столбцами task, worker, label
(метки — целые числа 0..n_classes-1). Эталон — Series task -> label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ANSWER_COLUMNS = ["task", "worker", "label"]


@dataclass
class CrowdDataset:
    name: str
    answers: pd.DataFrame  # task, worker, label (+ необязательные столбцы, например seconds)
    truth: pd.Series  # task -> истинная метка; может покрывать не все задания
    n_classes: int
    class_names: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        missing = set(ANSWER_COLUMNS) - set(self.answers.columns)
        if missing:
            raise ValueError(f"answers must contain columns {ANSWER_COLUMNS}, missing {missing}")
        if not self.class_names:
            self.class_names = tuple(str(c) for c in range(self.n_classes))


def _encode_labels(answers: pd.DataFrame, truth: pd.Series) -> tuple[pd.DataFrame, pd.Series, int]:
    """Перекодирует произвольные метки в 0..C-1 (общий словарь для ответов и эталона)."""
    classes = sorted(set(answers["label"]) | set(truth))
    mapping = {value: code for code, value in enumerate(classes)}
    answers = answers.assign(label=answers["label"].map(mapping))
    return answers, truth.map(mapping), len(classes)


def load_truth_inference_dataset(directory: Path, name: str | None = None) -> CrowdDataset:
    """Датасеты из бенчмарка Zheng et al. «Truth Inference in Crowdsourcing» (VLDB 2017).

    Файлы answer.csv (question, worker, answer) и truth.csv (question, truth).
    Источник: https://github.com/zhydhkcws/crowd_truth_infer
    """
    answers = pd.read_csv(directory / "answer.csv", dtype={"question": str, "worker": str})
    answers = answers.rename(columns={"question": "task", "answer": "label"})
    truth_frame = pd.read_csv(directory / "truth.csv", dtype={"question": str})
    truth = truth_frame.set_index("question")["truth"].rename_axis("task")
    answers = answers.drop_duplicates(["task", "worker"], keep="last")
    answers, truth, n_classes = _encode_labels(answers[ANSWER_COLUMNS], truth)
    return CrowdDataset(name or directory.name, answers, truth, n_classes)


def load_neteasecrowd(path: Path, capability: int | None = None) -> CrowdDataset:
    """Часть датасета NetEaseCrowd (Liu et al., 2024): ответы с временем и эталоном.

    Источник: https://github.com/fuxiAIlab/NetEaseCrowd-Dataset
    """
    frame = pd.read_csv(path, dtype={"taskId": str, "workerId": str})
    if capability is not None:
        frame = frame[frame["capability"] == capability]
    frame = frame.drop_duplicates(["taskId", "workerId"], keep="last")
    answers = frame.rename(columns={"taskId": "task", "workerId": "worker", "answer": "label"})
    truth = frame.groupby("taskId")["truth"].first().rename_axis("task")
    answers, truth, n_classes = _encode_labels(answers[[*ANSWER_COLUMNS, "completeTime"]], truth)
    return CrowdDataset(f"NetEaseCrowd/{path.stem}", answers, truth, n_classes)
