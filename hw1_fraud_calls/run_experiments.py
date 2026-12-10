"""Эксперименты ДЗ 1: две архитектуры × {база, +аугментация, +разморозка, +псевдолейблинг}.

Запуск из корня репозитория (данные — см. README):
    python hw1_fraud_calls/run_experiments.py --data-dir data/hw1
Результаты пишутся в hw1_fraud_calls/results/: metrics.csv, history.csv, предсказания (.npz),
псевдометки FTC (pseudo_labels_*.csv), сводка по данным.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from fraudcalls.augment import IterativeAugmentation
from fraudcalls.data import (
    CLASSES,
    Conversation,
    load_ftc_robocalls,
    load_icfd,
    load_youtube_scam,
    stratified_resplit,
    to_frame,
)
from fraudcalls.metrics import binary_metrics, classification_metrics
from fraudcalls.pseudolabel import PseudoLabelConfig, self_training
from fraudcalls.training import Classifier, TrainConfig

logger = logging.getLogger(__name__)

MODELS = {"electra-small": "electra-small", "deberta-v3-xsmall": "deberta-v3-xsmall"}
EARLY_DETECTION_TURNS = (2, 4, 6, 8, None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/hw1"))
    parser.add_argument("--ftc-metadata", type=Path, default=Path("data/hw1/ftc/metadata.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("hw1_fraud_calls/results"))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--n-train", type=int, default=1500, help="размеченных диалогов (CPU!)")
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--n-test", type=int, default=1500)
    parser.add_argument("--max-turns", type=int, default=8, help="модель видит первые N реплик")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--n-stages", type=int, default=3)
    parser.add_argument("--epochs-per-stage", type=int, default=2)
    parser.add_argument("--pseudo-rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--control-only",
        action="store_true",
        help="только контроль к псевдолейблингу: лучшая конфигурация + столько же дополнительных "
        "стадий на одних размеченных данных (отделяет эффект псевдометок от эффекта доп. эпох)",
    )
    return parser.parse_args()


def stratified_subsample(
    conversations: list[Conversation], n: int, rng: np.random.Generator
) -> list[Conversation]:
    """Подвыборка с сохранением долей классов (бюджет CPU не позволяет учить на всех 21k)."""
    if n >= len(conversations):
        return conversations
    labels = np.array([c.label_id for c in conversations])
    chosen: list[int] = []
    for cls in np.unique(labels):
        members = np.flatnonzero(labels == cls)
        take = max(1, round(n * len(members) / len(conversations)))
        chosen.extend(rng.choice(members, size=min(take, len(members)), replace=False))
    return [conversations[i] for i in rng.permutation(chosen)]


def labels_of(conversations: list[Conversation]) -> np.ndarray:
    return np.array([c.label_id for c in conversations])


def truncate(conversations: list[Conversation], max_turns: int) -> list[Conversation]:
    """Фиксированный префикс диалога: модель-«слушатель» видит только начало звонка."""
    return [replace(c, turns=c.turns[:max_turns]) for c in conversations]


def evaluate_everything(
    classifier: Classifier,
    test: list[Conversation],
    test_labels: np.ndarray,
    cross: list[Conversation],
    tag: dict,
    output_dir: Path,
) -> tuple[list[dict], list[dict]]:
    """Метрики на test (полный префикс и ранние срезы) и cross-domain; сохраняет вероятности."""
    rows, early_rows = [], []
    proba = classifier.predict_proba(test)
    rows.append({**tag, "split": "test", **classification_metrics(test_labels, proba)})
    cross_proba = classifier.predict_proba(cross)
    cross_fraud = np.array([bool(c.is_fraud) for c in cross])
    rows.append({**tag, "split": "cross_domain", **binary_metrics(cross_fraud, cross_proba)})
    for case_type in sorted({c.meta["case_type"] for c in test}):
        mask = np.array([c.meta["case_type"] == case_type for c in test])
        rows.append(
            {
                **tag,
                "split": f"test/{case_type}",
                **classification_metrics(test_labels[mask], proba[mask]),
            }
        )
    for max_turns in EARLY_DETECTION_TURNS:
        p = proba if max_turns is None else classifier.predict_proba(test, max_turns=max_turns)
        early_rows.append(
            {**tag, "max_turns": max_turns or 0, **classification_metrics(test_labels, p)}
        )
    np.savez_compressed(
        output_dir / f"proba_{tag['model']}_{tag['config']}.npz",
        test=proba,
        cross=cross_proba,
        test_labels=test_labels,
    )
    return rows, early_rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("transformers").setLevel(logging.ERROR)
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    if args.quick:
        args.n_train, args.n_val, args.n_test, args.n_stages, args.pseudo_rounds = 48, 32, 32, 2, 1

    # ---------------------------------------------------------------- данные
    conversations = load_icfd(args.data_dir / "icfd-31k")
    to_frame(conversations).to_csv(args.output_dir / "icfd_official_splits.csv", index=False)
    splits = stratified_resplit(conversations, seed=args.seed)
    cross = [c for c in conversations if c.split == "cross_domain"]
    train = stratified_subsample(splits["train"], args.n_train, rng)
    val = stratified_subsample(splits["validation"], args.n_val, rng)
    test = stratified_subsample(splits["test"], args.n_test, rng)
    unlabeled: list[Conversation] = []
    if args.ftc_metadata.exists():
        unlabeled += load_ftc_robocalls(args.ftc_metadata)
    if (args.data_dir / "youtube-scam").exists():
        unlabeled += load_youtube_scam(args.data_dir / "youtube-scam")
    if args.quick:
        unlabeled = unlabeled[:64]
    train, val, test, cross, unlabeled = (
        truncate(x, args.max_turns) for x in (train, val, test, cross, unlabeled)
    )
    y_train, y_val, y_test = labels_of(train), labels_of(val), labels_of(test)
    pd.concat(
        [
            to_frame(train).assign(subset="train"),
            to_frame(val).assign(subset="validation"),
            to_frame(test).assign(subset="test"),
            to_frame(cross).assign(subset="cross_domain"),
            to_frame(unlabeled).assign(subset="unlabeled"),
        ]
    ).to_csv(args.output_dir / "used_data.csv", index=False)
    logger.info(
        "train=%d val=%d test=%d cross=%d unlabeled=%d",
        len(train),
        len(val),
        len(test),
        len(cross),
        len(unlabeled),
    )

    # ------------------------------------------------------------- эксперименты
    metrics_rows: list[dict] = []
    early_rows: list[dict] = []
    history_rows: list[dict] = []
    pseudo_rows: list[dict] = []
    for model_name in args.models:
        base = TrainConfig(
            model_path=str(args.data_dir / MODELS[model_name]),
            max_length=args.max_length,
            n_stages=args.n_stages,
            epochs_per_stage=args.epochs_per_stage,
            unfreeze=False,
            augmentation=None,
            seed=args.seed,
        )
        configs = {
            "baseline": base,
            "aug": replace(base, augmentation=IterativeAugmentation(n_stages=args.n_stages)),
            "aug+unfreeze": replace(
                base, augmentation=IterativeAugmentation(n_stages=args.n_stages), unfreeze=True
            ),
        }
        if args.control_only:
            run_control(args, model_name, configs, train, y_train, val, y_val, test, y_test, cross)
            continue
        trained: dict[str, Classifier] = {}
        for config_name, config in configs.items():
            logger.info("=== %s / %s", model_name, config_name)
            start = time.perf_counter()
            classifier = Classifier(config)
            classifier.fit(train, y_train, val, y_val)
            tag = {
                "model": model_name,
                "config": config_name,
                "train_seconds": time.perf_counter() - start,
            }
            rows, early = evaluate_everything(classifier, test, y_test, cross, tag, args.output_dir)
            metrics_rows += rows
            early_rows += early
            history_rows += [{**tag, **h} for h in classifier.history]
            trained[config_name] = classifier
            _dump(args.output_dir, metrics_rows, early_rows, history_rows, pseudo_rows)

        # Псевдолейблинг поверх лучшей по валидации конфигурации
        best_name = max(trained, key=lambda n: trained[n].history[-1]["val_macro_f1"])
        logger.info("=== %s / pseudo-label on top of %s", model_name, best_name)
        start = time.perf_counter()
        pseudo_config = PseudoLabelConfig(n_rounds=args.pseudo_rounds)
        classifier, rounds = self_training(
            functools.partial(Classifier, configs[best_name]),
            train,
            y_train,
            unlabeled,
            val,
            y_val,
            pseudo_config,
            initial_classifier=trained[best_name],
        )
        tag = {
            "model": model_name,
            "config": f"{best_name}+pseudo",
            "train_seconds": time.perf_counter() - start,
        }
        rows, early = evaluate_everything(classifier, test, y_test, cross, tag, args.output_dir)
        metrics_rows += rows
        early_rows += early
        history_rows += [{**tag, **h} for h in classifier.history]
        pseudo_rows += [{"model": model_name, **asdict(r)} for r in rounds]
        final_proba = classifier.predict_proba(unlabeled)
        pd.DataFrame(
            {
                "conv_id": [c.conv_id for c in unlabeled],
                "source": [c.meta["source"] for c in unlabeled],
                "text": [" ".join(t for _, t in c.turns)[:300] for c in unlabeled],
                "pseudo_label": [CLASSES[i] for i in final_proba.argmax(axis=1)],
                "confidence": final_proba.max(axis=1),
            }
        ).to_csv(args.output_dir / f"pseudo_labels_{model_name}.csv", index=False)
        _dump(args.output_dir, metrics_rows, early_rows, history_rows, pseudo_rows)

    if not args.control_only:  # контрольный запуск не должен затирать конфигурацию основного
        (args.output_dir / "config.json").write_text(json.dumps(vars(args), indent=1, default=str))


def run_control(args, model_name, configs, train, y_train, val, y_val, test, y_test, cross) -> None:
    """Контроль: та же конфигурация, что под псевдолейблингом, и те же дополнительные стадии,
    но без псевдоразмеченных примеров. Пишет результаты в отдельные файлы control_*.csv."""
    pseudo_rounds = pd.read_csv(args.output_dir / "pseudo_rounds.csv")
    n_extra = int((pseudo_rounds["model"] == model_name).sum())
    metrics = pd.read_csv(args.output_dir / "metrics.csv")
    pseudo_name = metrics.loc[
        (metrics["model"] == model_name) & metrics["config"].str.endswith("+pseudo"), "config"
    ].iloc[0]
    base_name = pseudo_name.replace("+pseudo", "")
    logger.info(
        "=== %s / control: %s + %d extra stages on labeled data only",
        model_name,
        base_name,
        n_extra,
    )
    start = time.perf_counter()
    classifier = Classifier(configs[base_name])
    classifier.fit(train, y_train, val, y_val)
    classifier.continue_training(train, y_train, val, y_val, n_stages=n_extra)
    tag = {
        "model": model_name,
        "config": f"{base_name}+extra_epochs",
        "train_seconds": time.perf_counter() - start,
    }
    rows, early = evaluate_everything(classifier, test, y_test, cross, tag, args.output_dir)
    for name, new_rows in (
        ("metrics", rows),
        ("early_detection", early),
        ("history", [{**tag, **h} for h in classifier.history]),
    ):
        path = args.output_dir / f"{name}.csv"
        pd.concat([pd.read_csv(path), pd.DataFrame(new_rows)]).to_csv(path, index=False)


def _dump(output_dir: Path, metrics, early, history, pseudo) -> None:
    pd.DataFrame(metrics).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame(early).to_csv(output_dir / "early_detection.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    pd.DataFrame(pseudo).to_csv(output_dir / "pseudo_rounds.csv", index=False)


if __name__ == "__main__":
    main()
