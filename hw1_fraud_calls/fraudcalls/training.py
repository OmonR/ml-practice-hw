"""Обучение трансформера-классификатора: аугментации, поэтапная разморозка, дискриминативный lr.

Реализовано на «чистом» PyTorch (без HF Trainer), чтобы расписание разморозки и lr было
явным и проверяемым.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel

from fraudcalls.augment import Augmentation, Compose, IterativeAugmentation
from fraudcalls.data import CLASSES, Conversation, format_turns

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    model_path: str
    max_length: int = 256
    batch_size: int = 16
    epochs_per_stage: int = 1
    n_stages: int = 4
    base_lr: float = 3e-4  # как в статье ELECTRA для small-моделей
    classifier_lr: float = 1e-3
    layer_lr_decay: float = 0.8  # дискриминативный lr: lr слоя = base_lr * decay^(глубина от верха)
    warmup_fraction: float = 0.06
    final_lr_fraction: float = 0.1  # lr затухает не до нуля, а до этой доли пика
    weight_decay: float = 0.01
    unfreeze: bool = True  # False — все слои обучаются с самого начала (абляция)
    groups_per_stage: int | None = None  # сколько групп слоёв размораживать за стадию
    augmentation: IterativeAugmentation | None = None  # None — без аугментаций
    max_turns_eval: int | None = None
    num_threads: int = 2
    seed: int = 0
    label_smoothing: float = 0.0


class ConversationDataset(Dataset):
    def __init__(
        self,
        conversations: list[Conversation],
        labels: np.ndarray | None,
        augmentation: Augmentation | None = None,
        max_turns: int | None = None,
        seed: int = 0,
    ) -> None:
        self.conversations = conversations
        self.labels = labels
        self.augmentation = augmentation
        self.max_turns = max_turns
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.conversations)

    def __getitem__(self, index: int) -> tuple[str, int, int]:
        turns = self.conversations[index].turns
        if self.augmentation is not None:
            turns = self.augmentation(turns, self.rng)
        text = format_turns(turns, self.max_turns)
        label = -1 if self.labels is None else int(self.labels[index])
        return text, label, index


class Classifier:
    """Обёртка над AutoModelForSequenceClassification с нужными нам режимами обучения."""

    def __init__(self, config: TrainConfig, n_classes: int = len(CLASSES)) -> None:
        self.config = config
        torch.manual_seed(config.seed)
        torch.set_num_threads(config.num_threads)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path)
        # dtype задаём явно: чекпоинт DeBERTa хранится в fp16, а обучение на CPU в fp16 даёт NaN
        self.model: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
            config.model_path, num_labels=n_classes, dtype=torch.float32
        )
        self.history: list[dict] = []

    # ------------------------------------------------------------------ слои и оптимизатор

    def layer_groups(self) -> list[list[nn.Parameter]]:
        """Группы параметров снизу вверх: эмбеддинги, блоки энкодера по одному, голова."""
        base = self.model.base_model
        groups: list[list[nn.Parameter]] = [list(base.embeddings.parameters())]
        encoder_layers = base.encoder.layer
        groups.extend(list(layer.parameters()) for layer in encoder_layers)
        rest_ids = {id(p) for g in groups for p in g}
        # Всё остальное (pooler, rel_embeddings у DeBERTa, LayerNorm энкодера) — в группу энкодера
        extra_encoder = [p for p in base.parameters() if id(p) not in rest_ids]
        if extra_encoder:
            groups[-1] = groups[-1] + extra_encoder
        head_ids = rest_ids | {id(p) for p in extra_encoder}
        groups.append([p for p in self.model.parameters() if id(p) not in head_ids])
        return groups

    def set_trainable(self, n_top_groups: int) -> int:
        """Размораживает n_top_groups верхних групп (голова всегда среди них). Возвращает число
        обучаемых параметров."""
        groups = self.layer_groups()
        for i, group in enumerate(groups):
            trainable = i >= len(groups) - n_top_groups
            for p in group:
                p.requires_grad_(trainable)
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def make_optimizer(self) -> torch.optim.Optimizer:
        """AdamW с дискриминативным lr: чем ниже слой, тем меньше lr."""
        groups = self.layer_groups()
        param_groups = []
        n_body = len(groups) - 1
        for depth_from_top, group in enumerate(reversed(groups[:-1])):
            params = [p for p in group if p.requires_grad]
            if params:
                lr = self.config.base_lr * self.config.layer_lr_decay**depth_from_top
                param_groups.append({"params": params, "lr": lr, "initial_lr": lr})
        head = [p for p in groups[-1] if p.requires_grad]
        param_groups.append(
            {
                "params": head,
                "lr": self.config.classifier_lr,
                "initial_lr": self.config.classifier_lr,
            }
        )
        logger.debug(
            "optimizer: %d body groups of %d, head lr=%.1e",
            len(param_groups) - 1,
            n_body,
            self.config.classifier_lr,
        )
        return torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)

    # ------------------------------------------------------------------------- обучение

    def fit(
        self,
        train: list[Conversation],
        train_labels: np.ndarray,
        val: list[Conversation],
        val_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> list[dict]:
        """Основное расписание: n_stages стадий, на каждой — своя доля размороженных слоёв
        и своя сила аугментации; внутри стадии lr линейно разогревается и затухает."""
        cfg = self.config
        n_groups = len(self.layer_groups())
        groups_per_stage = cfg.groups_per_stage or math.ceil(
            (n_groups - 1) / max(cfg.n_stages - 1, 1)
        )
        for stage in range(cfg.n_stages):
            if cfg.unfreeze and stage < cfg.n_stages - 1:
                n_top = 1 if stage == 0 else min(1 + stage * groups_per_stage, n_groups)
            else:
                n_top = n_groups
            self._run_stage(stage, n_top, train, train_labels, val, val_labels, sample_weights)
        return self.history

    def continue_training(
        self,
        train: list[Conversation],
        train_labels: np.ndarray,
        val: list[Conversation],
        val_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
        n_stages: int = 1,
    ) -> list[dict]:
        """Дообучение уже обученной модели (все слои, аугментация последней стадии)."""
        n_groups = len(self.layer_groups())
        last_stage = self.config.n_stages - 1
        for extra in range(n_stages):
            self._run_stage(
                last_stage + 1 + extra,
                n_groups,
                train,
                train_labels,
                val,
                val_labels,
                sample_weights,
                augmentation_stage=last_stage,
            )
        return self.history

    def _run_stage(
        self,
        stage: int,
        n_top_groups: int,
        train: list[Conversation],
        train_labels: np.ndarray,
        val: list[Conversation],
        val_labels: np.ndarray,
        sample_weights: np.ndarray | None,
        augmentation_stage: int | None = None,
    ) -> None:
        cfg = self.config
        n_groups = len(self.layer_groups())
        loss_fn = nn.CrossEntropyLoss(reduction="none", label_smoothing=cfg.label_smoothing)
        weights = (
            torch.ones(len(train))
            if sample_weights is None
            else torch.as_tensor(sample_weights, dtype=torch.float32)
        )
        n_trainable = self.set_trainable(n_top_groups)
        aug_stage = stage if augmentation_stage is None else augmentation_stage
        augmentation = cfg.augmentation.for_stage(aug_stage) if cfg.augmentation else Compose([])
        dataset = ConversationDataset(train, train_labels, augmentation, seed=cfg.seed + stage)
        loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=self._collate,
            generator=torch.Generator().manual_seed(cfg.seed + stage),
        )
        optimizer = self.make_optimizer()
        scheduler = self._linear_schedule(optimizer, cfg.epochs_per_stage * len(loader))
        logger.info(
            "stage %d: trainable groups=%d/%d (%.1fM params), aug=%s, n=%d",
            stage + 1,
            n_top_groups,
            n_groups,
            n_trainable / 1e6,
            [type(s).__name__ for s in augmentation.steps]
            if isinstance(augmentation, Compose)
            else type(augmentation).__name__,
            len(train),
        )
        for epoch in range(cfg.epochs_per_stage):
            self.model.train()
            start, running, seen = time.perf_counter(), 0.0, 0
            for batch, labels, indices in loader:
                logits = self.model(**batch).logits
                loss = (loss_fn(logits, labels) * weights[indices]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                running += loss.item() * len(labels)
                seen += len(labels)
            val_metrics = self.evaluate(val, val_labels, cfg.max_turns_eval)
            record = {
                "stage": stage,
                "epoch": epoch,
                "train_loss": running / seen,
                "trainable_params": n_trainable,
                "n_train": len(train),
                "seconds": time.perf_counter() - start,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            self.history.append(record)
            logger.info(
                "  epoch %d: loss=%.4f val_acc=%.4f val_f1=%.4f (%.0fs)",
                epoch,
                record["train_loss"],
                val_metrics["accuracy"],
                val_metrics["macro_f1"],
                record["seconds"],
            )

    def _collate(self, items):
        texts, labels, indices = zip(*items, strict=True)
        batch = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=self.config.max_length,
            padding=True,
            return_tensors="pt",
        )
        return batch, torch.as_tensor(labels), torch.as_tensor(indices)

    def _linear_schedule(self, optimizer, total_steps: int):
        warmup = max(1, int(self.config.warmup_fraction * total_steps))

        floor = self.config.final_lr_fraction

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return max(floor, 1.0 - (1.0 - floor) * progress)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    # ----------------------------------------------------------------------- инференс

    @torch.no_grad()
    def predict_proba(
        self, conversations: list[Conversation], max_turns: int | None = None, batch_size: int = 64
    ) -> np.ndarray:
        self.model.eval()
        texts = [format_turns(c.turns, max_turns) for c in conversations]
        outputs = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                max_length=self.config.max_length,
                padding=True,
                return_tensors="pt",
            )
            outputs.append(torch.softmax(self.model(**batch).logits, dim=-1).numpy())
        return np.concatenate(outputs) if outputs else np.empty((0, self.model.config.num_labels))

    def evaluate(
        self, conversations: list[Conversation], labels: np.ndarray, max_turns: int | None = None
    ) -> dict[str, float]:
        from fraudcalls.metrics import classification_metrics

        proba = self.predict_proba(conversations, max_turns)
        return classification_metrics(labels, proba)
