"""Эксперименты ДЗ 2: статистики разметки и сравнение MV / WMV / Dawid–Skene.

Запуск из корня репозитория:
    python hw2_crowd_aggregation/run_experiments.py --real-data-dir data/crowd
Без --real-data-dir прогоняется только симуляция.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from crowd.aggregation import (
    DawidSkene,
    accuracy_to_log_odds_weight,
    agreement_weights,
    golden_set_weights,
    majority_vote,
    majority_vote_proba,
    weighted_majority_vote,
    weighted_majority_vote_proba,
)
from crowd.data import CrowdDataset, load_neteasecrowd, load_truth_inference_dataset
from crowd.evaluation import (
    accuracy_by_difficulty,
    evaluate,
    expected_calibration_error,
)
from crowd.simulation import CLASS_NAMES, SimulationConfig, SimulationResult, simulate
from crowd.statistics import summarize, worker_accuracy

logger = logging.getLogger(__name__)

REAL_DATASETS = {
    "Duck": "truth_inference/d_Duck Identification",
    "Product": "truth_inference/d_jn-product",
    "Dog": "truth_inference/s4_Dog data",
    "Face": "truth_inference/s4_Face Sentiment Identification",
}
NETEASE_FILE = "NetEaseCrowd_part_1.csv"
N_SEEDS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("hw2_crowd_aggregation/results"))
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    return parser.parse_args()


def aggregate_all(
    dataset: CrowdDataset, golden_answers: pd.DataFrame | None
) -> tuple[dict[str, pd.Series], dict[str, pd.DataFrame]]:
    """Все методы на одном датасете. Возвращает метки и вероятности по методам."""
    answers, C = dataset.answers, dataset.n_classes
    labels: dict[str, pd.Series] = {}
    probas: dict[str, pd.DataFrame] = {}

    probas["MV"] = majority_vote_proba(answers, C)
    labels["MV"] = majority_vote(answers, C)

    w_agree = accuracy_to_log_odds_weight(agreement_weights(answers, C), C)
    probas["WMV (agreement)"] = weighted_majority_vote_proba(answers, w_agree, C)
    labels["WMV (agreement)"] = weighted_majority_vote(answers, w_agree, C)

    if golden_answers is not None and len(golden_answers):
        w_gold = accuracy_to_log_odds_weight(golden_set_weights(golden_answers), C)
        probas["WMV (golden)"] = weighted_majority_vote_proba(answers, w_gold, C)
        labels["WMV (golden)"] = weighted_majority_vote(answers, w_gold, C)

    ds = DawidSkene(C).fit(answers)
    probas["Dawid-Skene"] = ds.posterior_
    labels["Dawid-Skene"] = ds.predict()
    return labels, probas


def evaluate_dataset(
    dataset: CrowdDataset, golden_answers: pd.DataFrame | None, tag: str
) -> list[dict]:
    labels, probas = aggregate_all(dataset, golden_answers)
    rows = []
    for method, predicted in labels.items():
        metrics = evaluate(predicted, dataset.truth, dataset.n_classes)
        metrics["ece"] = expected_calibration_error(probas[method], dataset.truth)
        rows.append({"dataset": tag, "method": method, **metrics})
        logger.info(
            "%-28s %-16s acc=%.4f f1=%.4f ece=%.3f",
            tag,
            method,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["ece"],
        )
    return rows


def run_simulation_study(n_seeds: int, output_dir: Path) -> SimulationResult:
    """Основная симуляция + разбор по трудности и по архетипам + абляции по сидам."""
    base = simulate(SimulationConfig(seed=0))
    rows = evaluate_dataset(base.dataset, base.golden_answers, "synthetic (seed 0)")
    pd.DataFrame(rows).to_csv(output_dir / "synthetic_seed0_metrics.csv", index=False)

    labels, _ = aggregate_all(base.dataset, base.golden_answers)
    difficulty = base.tasks.set_index("task")["difficulty"]
    by_difficulty = pd.DataFrame(
        {m: accuracy_by_difficulty(p, base.dataset.truth, difficulty) for m, p in labels.items()}
    )
    by_difficulty.to_csv(output_dir / "synthetic_accuracy_by_difficulty.csv")

    # Насколько хорошо методы восстанавливают точность исполнителей
    true_acc = worker_accuracy(base.dataset, min_tasks=10)
    ds = DawidSkene(len(CLASS_NAMES)).fit(base.dataset.answers)
    estimates = pd.DataFrame(
        {
            "true": true_acc,
            "golden": golden_set_weights(base.golden_answers).reindex(true_acc.index),
            "agreement": agreement_weights(base.dataset.answers, 3).reindex(true_acc.index),
            "dawid_skene": ds.worker_accuracy().reindex(true_acc.index),
        }
    ).dropna()
    estimates.corr(method="spearman").to_csv(output_dir / "synthetic_worker_acc_correlation.csv")
    estimates.join(base.workers.set_index("worker")["archetype"]).to_csv(
        output_dir / "synthetic_worker_estimates.csv"
    )

    ablations = {
        "default": {},
        "no_spammers_no_bias": {
            "archetypes": _archetypes_without(("spammer", "paranoid", "gullible"))
        },
        "no_decoys": {"difficulty_b": 1e6},  # трудность ≈ 0: ловушек нет, ошибки независимы
        "overlap_3_fixed": {"base_overlap": 3, "max_overlap": 3},
        "overlap_7_fixed": {"base_overlap": 7, "max_overlap": 7},
        "many_spammers": {"archetypes": _archetypes_with_spammer_share(0.35)},
    }
    rows = []
    for name, overrides in ablations.items():
        for seed in range(n_seeds):
            result = simulate(SimulationConfig(seed=seed, **overrides))
            for row in evaluate_dataset(result.dataset, result.golden_answers, name):
                rows.append({**row, "seed": seed})
    ablation = pd.DataFrame(rows)
    ablation.to_csv(output_dir / "synthetic_ablations_raw.csv", index=False)
    summary = ablation.groupby(["dataset", "method"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summary.to_csv(output_dir / "synthetic_ablations_summary.csv")
    logger.info("Ablations:\n%s", summary.round(4).to_string())
    return base


def _archetypes_without(names: tuple[str, ...]):
    from crowd.simulation import DEFAULT_ARCHETYPES

    return tuple(a for a in DEFAULT_ARCHETYPES if a.name not in names)


def _archetypes_with_spammer_share(share: float):
    from dataclasses import replace

    from crowd.simulation import DEFAULT_ARCHETYPES

    others = [a for a in DEFAULT_ARCHETYPES if not a.is_spammer]
    rest = sum(a.share for a in others)
    scaled = [replace(a, share=a.share / rest * (1 - share)) for a in others]
    spammer = next(a for a in DEFAULT_ARCHETYPES if a.is_spammer)
    return (*scaled, replace(spammer, share=share))


def load_real(real_dir: Path) -> list[CrowdDataset]:
    datasets = [load_truth_inference_dataset(real_dir / p, n) for n, p in REAL_DATASETS.items()]
    netease = real_dir / NETEASE_FILE
    if netease.exists():
        ds = load_neteasecrowd(netease)
        ds.name = "NetEase"
        datasets.append(ds)
    return datasets


def plot_statistics(base: SimulationResult, real: list[CrowdDataset], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    datasets = [base.dataset, *real]
    for ds in datasets:
        per_worker = ds.answers.groupby("worker").size().sort_values(ascending=False)
        axes[0].plot(
            np.arange(1, len(per_worker) + 1) / len(per_worker),
            per_worker.cumsum() / per_worker.sum(),
            label=ds.name,
        )
        acc = worker_accuracy(ds, min_tasks=10)
        axes[1].hist(acc, bins=20, range=(0, 1), histtype="step", density=True, label=ds.name)
    axes[0].set(
        xlabel="доля исполнителей (по убыванию активности)",
        ylabel="доля ответов",
        title="Кривая Лоренца активности",
    )
    axes[1].set(xlabel="точность исполнителя", title="Распределение точности (≥10 заданий)")
    answers = base.dataset.answers.join(base.workers.set_index("worker")["archetype"], on="worker")
    for name, group in answers.groupby("archetype"):
        axes[2].hist(np.log10(group["seconds"]), bins=30, histtype="step", density=True, label=name)
    axes[2].set(xlabel="log10(секунд на ответ)", title="Время ответа по архетипам (синтетика)")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "statistics.png", dpi=130)
    plt.close(fig)


def plot_metrics(output_dir: Path) -> None:
    summary = pd.read_csv(
        output_dir / "synthetic_ablations_summary.csv", header=[0, 1], index_col=[0, 1]
    )
    acc = summary[("accuracy", "mean")].unstack("method")
    err = summary[("accuracy", "std")].unstack("method")
    ax = acc.plot.bar(yerr=err, figsize=(11, 4), rot=15, capsize=2)
    ax.set(
        ylabel="accuracy",
        title="Синтетика: точность агрегации в разных режимах (среднее ± std по сидам)",
    )
    ax.set_ylim(acc.min().min() - 0.05, 1.0)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "synthetic_ablations.png", dpi=130)
    plt.close()

    real_path = output_dir / "real_metrics.csv"
    if real_path.exists():
        real = pd.read_csv(real_path).pivot(index="dataset", columns="method", values="accuracy")
        ax = real.plot.bar(figsize=(9, 4), rot=0)
        ax.set(ylabel="accuracy", title="Реальные датасеты: точность агрегации")
        ax.set_ylim(real.min().min() - 0.05, 1.0)
        plt.tight_layout()
        plt.savefig(output_dir / "real_metrics.png", dpi=130)
        plt.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base = run_simulation_study(args.n_seeds, args.output_dir)
    real = load_real(args.real_data_dir) if args.real_data_dir else []

    stats = pd.DataFrame([summarize(d) for d in [base.dataset, *real]])
    stats.to_csv(args.output_dir / "dataset_statistics.csv", index=False)
    logger.info("Statistics:\n%s", stats.set_index("dataset").T.round(3).to_string())
    base.workers.groupby("archetype").agg(
        n=("worker", "size"),
        banned=("banned", "mean"),
        skill=("skill", "mean"),
        golden_accuracy=("golden_accuracy", "mean"),
    ).to_csv(args.output_dir / "synthetic_archetypes.csv")
    base.dataset.answers.to_csv(args.output_dir / "synthetic_answers.csv", index=False)
    base.tasks.to_csv(args.output_dir / "synthetic_tasks.csv", index=False)

    if real:
        rows = [row for ds in real for row in evaluate_dataset(ds, None, ds.name)]
        pd.DataFrame(rows).to_csv(args.output_dir / "real_metrics.csv", index=False)

    plot_statistics(base, real, args.output_dir)
    plot_metrics(args.output_dir)
    (args.output_dir / "config.json").write_text(
        json.dumps({"n_seeds": args.n_seeds, "simulation": str(SimulationConfig())}, indent=1)
    )


if __name__ == "__main__":
    main()
