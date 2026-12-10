"""Три датасета для сравнения квантизаторов.

1. gaussian — изотропный гауссов шум: структуры нет, кластеризоваться нечему.
2. glove_semantic — эмбеддинги слов GloVe, собранные «гнёздами» вокруг слов-затравок из
   разных тематик (в т.ч. фрод: fraud, scam, bank, password, ...). Каждое гнездо — ближайшие
   соседи затравки, поэтому кластерная структура заложена по построению.
3. blobs — случайные центры кластеров плюс гауссов шум.
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GLOVE_URL = (
    "https://github.com/RaRe-Technologies/gensim-data/releases/download/"
    "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"
)

# Затравки из разных тематик; первые шесть — «фродовые», ради интереса
SEED_WORDS: tuple[str, ...] = tuple(
    """
    fraud scam bank password lottery telephone football tennis golf boxing chess guitar violin
    jazz chemistry physics galaxy mathematics volcano river ocean mountain desert forest weather
    flower tree dog bird fish insect horse snake pasta wine cheese bread fruit coffee chocolate
    surgery virus dentist painting poetry movie theater dance photography airport church hospital
    kitchen prison hotel election army diplomat computer internet robot satellite car ship train
    bicycle dress shoe jewelry perfume furniture garden school university court tax oil wedding
    baby purple seven january germany john teacher engineer
    """.split()
)

_WORD_PATTERN = re.compile(r"^[a-z]+$")


@dataclass(frozen=True)
class Dataset:
    name: str
    X: np.ndarray  # (N, D), float32
    labels: np.ndarray | None  # номер кластера «по построению», если он есть


def make_gaussian(n_points: int, n_dims: int, rng: np.random.Generator) -> Dataset:
    X = rng.standard_normal((n_points, n_dims)).astype(np.float32)
    return Dataset("gaussian", X, labels=None)


def make_blobs(
    n_points: int,
    n_dims: int,
    n_clusters: int,
    noise_std: float,
    rng: np.random.Generator,
) -> Dataset:
    """Центры ~ N(0, I), точки = центр + N(0, noise_std^2 I); кластеры одного размера."""
    centers = rng.standard_normal((n_clusters, n_dims))
    labels = rng.permutation(np.arange(n_points) % n_clusters)
    X = centers[labels] + noise_std * rng.standard_normal((n_points, n_dims))
    return Dataset("blobs", X.astype(np.float32), labels)


def load_glove(path: Path, vocab_limit: int) -> tuple[list[str], np.ndarray]:
    """Читает первые vocab_limit строк GloVe в формате word2vec (.gz, первая строка — шапка).

    Слова в GloVe отсортированы по частоте, поэтому берём самые частотные.
    """
    words: list[str] = []
    vectors: list[np.ndarray] = []
    with gzip.open(path, "rt", encoding="utf-8") as file:
        next(file)  # шапка "<vocab_size> <dim>"
        for line in file:
            if len(words) >= vocab_limit:
                break
            word, *values = line.rstrip().split(" ")
            words.append(word)
            vectors.append(np.asarray(values, dtype=np.float32))
    return words, np.stack(vectors)


def make_semantic_word_clusters(
    words: list[str],
    vectors: np.ndarray,
    seeds: tuple[str, ...] = SEED_WORDS,
    neighbours_per_seed: int = 700,
    min_margin: float = 0.1,
) -> Dataset:
    """Кластеры слов вокруг затравок; векторы нормируются на единичную длину.

    Слово попадает в кластер затравки s, если (1) s — самая похожая на него затравка (косинус),
    (2) слово входит в neighbours_per_seed ближайших соседей s и (3) сходство с s больше
    сходства со второй по близости затравкой хотя бы на min_margin. Условие (3) выкидывает
    слова «на границе» тематик — так кластерная структура гарантируется построением.
    """
    is_word = np.array([bool(_WORD_PATTERN.match(word)) for word in words])
    normed = _normalize(vectors)
    index = {word: i for i, word in enumerate(words)}
    missing = [seed for seed in seeds if seed not in index]
    if missing:
        raise KeyError(f"Seed words not in vocabulary: {missing}")

    similarity = normed[[index[seed] for seed in seeds]] @ normed.T  # (S, V)
    similarity[:, ~is_word] = -1.0
    sorted_similarity = np.sort(similarity, axis=0)
    best, second = sorted_similarity[-1], sorted_similarity[-2]
    owner = np.argmax(similarity, axis=0)
    rank_threshold = -np.sort(-similarity, axis=1)[:, neighbours_per_seed - 1]
    keep = (best >= rank_threshold[owner]) & (best - second >= min_margin) & is_word
    return Dataset("glove_words", normed[keep].astype(np.float32), owner[keep])


def make_pseudo_texts(
    topic_words: Dataset,
    background: np.ndarray,
    n_texts: int,
    rng: np.random.Generator,
    mean_length: float = 20.0,
    topic_share: float = 0.6,
) -> Dataset:
    """Эмбеддинги «текстов» как средние векторы слов (классический bag-of-embeddings).

    Текст относится к одной теме (кластеру слов из topic_words): каждое его слово с
    вероятностью topic_share берётся из темы, иначе — из фоновой лексики (частотные слова).
    Усреднение подавляет шум отдельных слов, поэтому тексты одной темы группируются
    плотнее, чем сами слова.
    """
    assert topic_words.labels is not None
    n_topics = int(topic_words.labels.max()) + 1
    members = [np.flatnonzero(topic_words.labels == t) for t in range(n_topics)]
    labels = rng.integers(0, n_topics, size=n_texts)
    lengths = 5 + rng.poisson(mean_length - 5, size=n_texts)
    X = np.empty((n_texts, topic_words.X.shape[1]), dtype=np.float64)
    for i, (topic, length) in enumerate(zip(labels, lengths, strict=True)):
        from_topic = rng.random(length) < topic_share
        n_topic = int(from_topic.sum())
        tokens = np.concatenate(
            [
                topic_words.X[rng.choice(members[topic], size=n_topic)],
                background[rng.integers(0, len(background), size=length - n_topic)],
            ]
        )
        X[i] = tokens.mean(axis=0)
    return Dataset("glove_texts", _normalize(X).astype(np.float32), labels)


def background_vocabulary(words: list[str], vectors: np.ndarray, size: int) -> np.ndarray:
    """Нормированные векторы size самых частотных буквенных слов (фоновая лексика)."""
    is_word = np.array([bool(_WORD_PATTERN.match(word)) for word in words])
    return _normalize(vectors[np.flatnonzero(is_word)[:size]])


def _normalize(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def train_test_split(
    dataset: Dataset, n_test: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    order = rng.permutation(len(dataset.X))
    return dataset.X[order[n_test:]], dataset.X[order[:n_test]]
