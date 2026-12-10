"""Сравнение PQ / AQ / TQ (+ бейзлайны OPQ и RVQ) на четырёх наборах векторов.

Пример запуска из корня репозитория:
    python hw3_quantization/run_experiments.py --glove-path data/glove-wiki-gigaword-100.gz
Быстрый прогон для проверки, что всё работает:
    python hw3_quantization/run_experiments.py --glove-path ... --quick
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from quantization import (
    AdditiveQuantizer,
    OptimizedProductQuantizer,
    OptimizedTreeQuantizer,
    ProductQuantizer,
    Quantizer,
    ResidualQuantizer,
    TreeQuantizer,
)
from vector_datasets import (
    GLOVE_URL,
    Dataset,
    background_vocabulary,
    load_glove,
    make_blobs,
    make_gaussian,
    make_pseudo_texts,
    make_semantic_word_clusters,
    train_test_split,
)

logger = logging.getLogger(__name__)

N_DIMS = 100  # совпадает с размерностью GloVe, чтобы наборы были сравнимы
RECALL_AT = (1, 10)
MAX_QUERIES = 1000
SILHOUETTE_SAMPLE = 3000


@dataclass(frozen=True)
class Config:
    n_points: int
    n_test: int
    codebook_counts: tuple[int, ...]
    codebook_size: int
    aq_iter: int
    tq_iter: int
    opq_iter: int
    beam_size: int
    kmeans_iter: int
    seed: int


QuantizerFactory = Callable[[int, Config], Quantizer]

METHODS: dict[str, QuantizerFactory] = {
    "PQ": lambda m, c: ProductQuantizer(m, c.codebook_size, c.kmeans_iter, c.seed),
    "OPQ": lambda m, c: OptimizedProductQuantizer(
        m, c.codebook_size, c.opq_iter, kmeans_iter=c.kmeans_iter // 2, seed=c.seed
    ),
    "RVQ": lambda m, c: ResidualQuantizer(m, c.codebook_size, c.kmeans_iter, c.seed),
    "AQ": lambda m, c: AdditiveQuantizer(
        m,
        c.codebook_size,
        c.aq_iter,
        c.beam_size,
        encode_beam_size=2 * c.beam_size,
        kmeans_iter=c.kmeans_iter,
        seed=c.seed,
    ),
    "TQ": lambda m, c: TreeQuantizer(
        m, c.codebook_size, c.tq_iter, kmeans_iter=c.kmeans_iter, seed=c.seed
    ),
    "OTQ": lambda m, c: OptimizedTreeQuantizer(
        m, c.codebook_size, c.tq_iter, c.opq_iter, kmeans_iter=c.kmeans_iter, seed=c.seed
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glove-path", type=Path, default=Path("data/glove-wiki-gigaword-100.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("hw3_quantization/results"))
    parser.add_argument("--codebooks", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="маленький прогон для проверки")
    return parser.parse_args()


def build_datasets(glove_path: Path, n_points: int, rng: np.random.Generator) -> list[Dataset]:
    if not glove_path.exists():
        logger.info("Downloading GloVe to %s", glove_path)
        glove_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(GLOVE_URL, glove_path)
    words, vectors = load_glove(glove_path, vocab_limit=200_000)
    glove_words = make_semantic_word_clusters(words, vectors)
    background = background_vocabulary(words, vectors, size=5000)
    n_topics = int(glove_words.labels.max()) + 1
    return [
        make_gaussian(n_points, N_DIMS, rng),
        make_blobs(n_points, N_DIMS, n_clusters=n_topics, noise_std=0.25, rng=rng),
        glove_words,
        make_pseudo_texts(glove_words, background, n_points, rng),
    ]


def describe_dataset(dataset: Dataset, rng: np.random.Generator) -> dict[str, float | str]:
    """Проверка «кластеризуемости»: k-means против разметки по построению и силуэт."""
    X = dataset.X
    sample = rng.choice(len(X), size=min(SILHOUETTE_SAMPLE, len(X)), replace=False)
    n_clusters = int(dataset.labels.max()) + 1 if dataset.labels is not None else 50
    kmeans_labels = KMeans(n_clusters, n_init=1, random_state=0).fit_predict(X)
    row: dict[str, float | str] = {
        "dataset": dataset.name,
        "n_points": len(X),
        "n_dims": X.shape[1],
        "n_clusters": n_clusters,
        "silhouette_kmeans": silhouette_score(X[sample], kmeans_labels[sample]),
    }
    if dataset.labels is not None:
        row["silhouette_true"] = silhouette_score(X[sample], dataset.labels[sample])
        row["ari_kmeans_vs_true"] = adjusted_rand_score(dataset.labels, kmeans_labels)
    return row


def relative_error(X: np.ndarray, X_hat: np.ndarray, mean: np.ndarray) -> float:
    """Доля необъяснённой дисперсии: Σ||x - x̂||² / Σ||x - μ||² (μ — среднее train)."""
    X64 = X.astype(np.float64)
    return float(np.sum((X64 - X_hat) ** 2) / np.sum((X64 - mean) ** 2))


def nn_recall(
    queries: np.ndarray, database: np.ndarray, database_hat: np.ndarray
) -> dict[str, float]:
    """Recall@R: доля запросов, чей точный ближайший сосед попал в top-R по восстановленной базе."""

    def sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sum(b**2, axis=1)[None, :] - 2.0 * a @ b.T

    true_nn = np.argmin(sq_dist(queries, database), axis=1)
    ranking = np.argsort(sq_dist(queries, database_hat), axis=1)[:, : max(RECALL_AT)]
    return {
        f"recall@{r}": float(np.mean(np.any(ranking[:, :r] == true_nn[:, None], axis=1)))
        for r in RECALL_AT
    }


def run(config: Config, methods: list[str], glove_path: Path, output_dir: Path) -> None:
    rng = np.random.default_rng(config.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = build_datasets(glove_path, config.n_points, rng)
    stats = pd.DataFrame([describe_dataset(d, rng) for d in datasets])
    stats.to_csv(output_dir / "dataset_stats.csv", index=False)
    logger.info("Dataset stats:\n%s", stats.to_string())

    rows, histories = [], {}
    for dataset in datasets:
        n_test = min(config.n_test, len(dataset.X) // 5)
        X_train, X_test = train_test_split(dataset, n_test, rng)
        mean = X_train.mean(axis=0, dtype=np.float64)
        queries = X_test[:MAX_QUERIES].astype(np.float64)
        for n_codebooks in config.codebook_counts:
            for method in methods:
                quantizer = METHODS[method](n_codebooks, config)
                start = time.perf_counter()
                quantizer.fit(X_train)
                fit_seconds = time.perf_counter() - start
                train_hat = quantizer.reconstruct(X_train).astype(np.float64)
                start = time.perf_counter()
                test_hat = quantizer.reconstruct(X_test).astype(np.float64)
                encode_ms = 1000 * (time.perf_counter() - start) / len(X_test)
                row = {
                    "dataset": dataset.name,
                    "method": method,
                    "n_codebooks": n_codebooks,
                    "bits": quantizer.bits_per_vector,
                    "train_rel_error": relative_error(X_train, train_hat, mean),
                    "test_rel_error": relative_error(X_test, test_hat, mean),
                    "test_mse": float(np.mean(np.sum((X_test - test_hat) ** 2, axis=1))),
                    **nn_recall(queries, X_train.astype(np.float64), train_hat),
                    "fit_seconds": fit_seconds,
                    "encode_ms_per_vector": encode_ms,
                }
                rows.append(row)
                total_var = float(np.mean(np.sum((X_train - mean) ** 2, axis=1)))
                histories[f"{dataset.name}|{method}|{n_codebooks}"] = [
                    e / total_var for e in quantizer.train_error_history
                ]
                logger.info(
                    "%-14s %-3s M=%d  train=%.4f test=%.4f R@10=%.3f  fit=%.0fs",
                    dataset.name,
                    method,
                    n_codebooks,
                    row["train_rel_error"],
                    row["test_rel_error"],
                    row["recall@10"],
                    fit_seconds,
                )
                # Сохраняем после каждого прогона, чтобы долгий запуск не терял результаты
                pd.DataFrame(rows).to_csv(output_dir / "results.csv", index=False)
                (output_dir / "histories.json").write_text(json.dumps(histories, indent=1))
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=1))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    config = Config(
        n_points=3000 if args.quick else 12_000,
        n_test=500 if args.quick else 2000,
        codebook_counts=tuple(args.codebooks),
        codebook_size=16 if args.quick else args.codebook_size,
        aq_iter=2 if args.quick else 6,
        tq_iter=2 if args.quick else 6,
        opq_iter=2 if args.quick else 6,
        beam_size=4 if args.quick else 16,
        kmeans_iter=10 if args.quick else 25,
        seed=args.seed,
    )
    run(config, args.methods, args.glove_path, args.output_dir)


if __name__ == "__main__":
    main()
