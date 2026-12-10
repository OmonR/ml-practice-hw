"""Residual VQ и Additive Quantization (Babenko & Lempitsky, CVPR 2014).

В аддитивной квантизации все M словарей полноразмерные (живут в R^D),
а вектор приближается суммой x ≈ c_1(i_1) + ... + c_M(i_M).
Точное кодирование NP-трудно, поэтому используется beam search;
словари при фиксированных кодах пересчитываются МНК (задача линейна по словарям).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import scipy.linalg
import scipy.sparse

from quantization.base import CodeArray, FloatArray, Quantizer, squared_error
from quantization.kmeans import assign_to_nearest, fit_kmeans

_HASH_SEED = 20140623  # фиксированный: хеши нужны только для поиска дубликатов в луче


class ResidualQuantizer(Quantizer):
    """Residual VQ: k-means на остатках, кодирование — жадно по стадиям.

    Используется как инициализация AQ и как бейзлайн «AQ без совместной оптимизации».
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        kmeans_iter: int = 25,
        seed: int = 0,
    ) -> None:
        super().__init__(n_codebooks, codebook_size)
        self.kmeans_iter = kmeans_iter
        self.seed = seed
        self.codebooks: FloatArray | None = None  # (M, K, D)

    def fit(self, X: FloatArray) -> Self:
        residual = X.copy()
        codebooks = []
        for m in range(self.n_codebooks):
            codebook = fit_kmeans(residual, self.codebook_size, self.kmeans_iter, self.seed + m)
            residual -= codebook[assign_to_nearest(residual, codebook)]
            codebooks.append(codebook)
        self.codebooks = np.stack(codebooks)
        self.train_error_history = [squared_error(X, self.reconstruct(X))]
        return self

    def encode(self, X: FloatArray) -> CodeArray:
        self._check_fitted("codebooks")
        assert self.codebooks is not None
        residual = X.copy()
        codes = np.empty((len(X), self.n_codebooks), dtype=np.int64)
        for m, codebook in enumerate(self.codebooks):
            codes[:, m] = assign_to_nearest(residual, codebook)
            residual -= codebook[codes[:, m]]
        return codes

    def decode(self, codes: CodeArray) -> FloatArray:
        self._check_fitted("codebooks")
        assert self.codebooks is not None
        return decode_additive(self.codebooks, codes)


class AdditiveQuantizer(Quantizer):
    """Additive Quantization: чередование beam search-кодирования и МНК-обновления словарей.

    Args:
        n_codebooks: число словарей M.
        codebook_size: размер словаря K.
        n_iter: число итераций (кодирование + обновление словарей).
        beam_size: ширина луча при обучении.
        encode_beam_size: ширина луча при кодировании новых данных (по умолчанию = beam_size).
        kmeans_iter: итерации k-means при RVQ-инициализации.
        ridge: относительная L2-регуляризация в МНК (система вырождена: константу можно
            перекладывать между словарями).
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        n_iter: int = 10,
        beam_size: int = 16,
        encode_beam_size: int | None = None,
        kmeans_iter: int = 25,
        ridge: float = 1e-6,
        batch_size: int = 256,
        seed: int = 0,
    ) -> None:
        super().__init__(n_codebooks, codebook_size)
        self.n_iter = n_iter
        self.beam_size = beam_size
        self.encode_beam_size = encode_beam_size or beam_size
        self.kmeans_iter = kmeans_iter
        self.ridge = ridge
        self.batch_size = batch_size
        self.seed = seed
        self.codebooks: FloatArray | None = None  # (M, K, D)

    def fit(self, X: FloatArray) -> Self:
        rvq = ResidualQuantizer(self.n_codebooks, self.codebook_size, self.kmeans_iter, self.seed)
        codebooks = rvq.fit(X).codebooks
        assert codebooks is not None
        codes = rvq.encode(X)
        self.train_error_history = [
            float(_point_errors(X, decode_additive(codebooks, codes)).mean())
        ]

        for _ in range(self.n_iter):
            codebooks = solve_codebooks_least_squares(X, codes, self.codebook_size, self.ridge)
            # После смены словарей старые коды остаются допустимыми, поэтому берём лучший
            # из двух вариантов для каждой точки — так ошибка на train не растёт.
            point_errors = _point_errors(X, decode_additive(codebooks, codes))
            for candidate in (
                beam_search_encode(X, codebooks, self.beam_size, self.batch_size),
                greedy_residual_encode(X, codebooks),
            ):
                candidate_errors = _point_errors(X, decode_additive(codebooks, candidate))
                improved = candidate_errors < point_errors
                codes = np.where(improved[:, None], candidate, codes)
                point_errors = np.where(improved, candidate_errors, point_errors)
            self.train_error_history.append(float(point_errors.mean()))

        self.codebooks = codebooks
        return self

    def encode(self, X: FloatArray) -> CodeArray:
        """Лучшее из двух кодирований: beam search и жадное в порядке словарей.

        Узкий луч (8–16) иногда проигрывает жадному кодированию «по остаткам»: он берёт первым
        глобально лучшее одиночное слово, которое может быть из «мелкого» словаря, и теряет
        грубое приближение. Жадный путь стоит O(MKD) и страхует от этого.
        """
        self._check_fitted("codebooks")
        assert self.codebooks is not None
        beam_codes = beam_search_encode(X, self.codebooks, self.encode_beam_size, self.batch_size)
        greedy_codes = greedy_residual_encode(X, self.codebooks)
        beam_errors = _point_errors(X, decode_additive(self.codebooks, beam_codes))
        greedy_errors = _point_errors(X, decode_additive(self.codebooks, greedy_codes))
        return np.where((beam_errors <= greedy_errors)[:, None], beam_codes, greedy_codes)

    def decode(self, codes: CodeArray) -> FloatArray:
        self._check_fitted("codebooks")
        assert self.codebooks is not None
        return decode_additive(self.codebooks, codes)


def greedy_residual_encode(X: FloatArray, codebooks: FloatArray) -> CodeArray:
    """Жадное кодирование в порядке словарей: каждый следующий словарь приближает остаток."""
    residual = X.astype(np.float64).copy()
    codes = np.empty((len(X), codebooks.shape[0]), dtype=np.int64)
    for m, codebook in enumerate(codebooks):
        codes[:, m] = assign_to_nearest(residual, codebook.astype(np.float64))
        residual -= codebook[codes[:, m]]
    return codes


def decode_additive(codebooks: FloatArray, codes: CodeArray) -> FloatArray:
    """x_hat = sum_m codebooks[m, codes[:, m]]."""
    result = np.zeros((len(codes), codebooks.shape[2]), dtype=codebooks.dtype)
    for m in range(codebooks.shape[0]):
        result += codebooks[m, codes[:, m]]
    return result


def solve_codebooks_least_squares(
    X: FloatArray, codes: CodeArray, codebook_size: int, ridge: float = 1e-6
) -> FloatArray:
    """Оптимальные словари при фиксированных кодах: min_C ||X - B C||^2.

    B — разреженная бинарная матрица (N, M*K) с ровно M единицами в строке.
    Решаем нормальные уравнения (B^T B + λI) C = B^T X; размер системы M*K × M*K.
    """
    n_points, n_codebooks = codes.shape
    n_words = n_codebooks * codebook_size
    columns = (codes + np.arange(n_codebooks) * codebook_size).ravel()
    rows = np.repeat(np.arange(n_points), n_codebooks)
    B = scipy.sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(n_points, n_words))
    gram = (B.T @ B).toarray()
    rhs = np.asarray(B.T @ X.astype(np.float64))
    regularization = ridge * max(np.trace(gram) / n_words, 1.0)
    gram[np.diag_indices_from(gram)] += regularization
    words = scipy.linalg.solve(gram, rhs, assume_a="pos")
    return words.reshape(n_codebooks, codebook_size, -1).astype(X.dtype)


def beam_search_encode(
    X: FloatArray, codebooks: FloatArray, beam_size: int, batch_size: int = 256
) -> CodeArray:
    """Кодирование для AQ лучевым поиском (алгоритм из статьи Babenko & Lempitsky, 2014).

    На каждом шаге каждая гипотеза в луче расширяется одним словом из ещё не использованного
    словаря; оставляем beam_size лучших уникальных гипотез. Скалярные произведения остатка
    со всеми словами обновляются через предпосчитанную матрицу Грама словаря,
    поэтому шаг стоит O(beam * M * K), а не O(beam * M * K * D).
    """
    n_codebooks, codebook_size, _ = codebooks.shape
    words = codebooks.reshape(n_codebooks * codebook_size, -1).astype(np.float64)
    context = _BeamContext(
        words=words,
        word_norms=np.sum(words**2, axis=1),
        gram=words @ words.T,
        word_book=np.repeat(np.arange(n_codebooks), codebook_size),
        hashes=np.random.default_rng(_HASH_SEED).integers(
            1, np.iinfo(np.int64).max, size=len(words), dtype=np.uint64
        ),
        n_codebooks=n_codebooks,
        codebook_size=codebook_size,
    )
    codes = np.empty((len(X), n_codebooks), dtype=np.int64)
    for start in range(0, len(X), batch_size):
        batch = X[start : start + batch_size].astype(np.float64)
        codes[start : start + len(batch)] = _beam_search_batch(batch, context, beam_size)
    return codes


@dataclass(frozen=True)
class _BeamContext:
    """Предпосчитанные для beam search величины, общие для всех батчей."""

    words: np.ndarray  # (M*K, D) все слова всех словарей подряд
    word_norms: np.ndarray  # (M*K,)
    gram: np.ndarray  # (M*K, M*K) попарные скалярные произведения слов
    word_book: np.ndarray  # (M*K,) номер словаря, которому принадлежит слово
    hashes: np.ndarray  # (M*K,) случайные uint64 для поиска одинаковых гипотез
    n_codebooks: int
    codebook_size: int


def _beam_search_batch(batch: np.ndarray, ctx: _BeamContext, beam_size: int) -> np.ndarray:
    n_points = len(batch)
    n_words = len(ctx.words)
    point_idx = np.arange(n_points)[:, None]

    x_dots = batch @ ctx.words.T  # <x, w_j>, (b, MK)
    first_scores = np.sum(batch**2, axis=1)[:, None] - 2.0 * x_dots + ctx.word_norms[None, :]
    width = min(beam_size, n_words)
    selected = _smallest_sorted(first_scores, width)  # (b, L) индексы слов
    distances = np.take_along_axis(first_scores, selected, axis=1)
    beam_idx = np.arange(width)[None, :]

    # Состояние гипотез: <r, w_j> для остатка r, использованные словари, выбранные коды, хеш
    residual_dots = x_dots[:, None, :] - ctx.gram[selected]  # (b, L, MK)
    used = np.zeros((n_points, width, ctx.n_codebooks), dtype=bool)
    used[point_idx, beam_idx, ctx.word_book[selected]] = True
    chosen = np.full((n_points, width, ctx.n_codebooks), -1, dtype=np.int64)
    chosen[point_idx, beam_idx, ctx.word_book[selected]] = selected % ctx.codebook_size
    hyp_hash = ctx.hashes[selected]

    for _ in range(1, ctx.n_codebooks):
        scores = distances[:, :, None] - 2.0 * residual_dots + ctx.word_norms[None, None, :]
        scores[used[:, :, ctx.word_book]] = np.inf
        flat_scores = scores.reshape(n_points, -1)

        n_candidates = min(2 * width, flat_scores.shape[1])
        candidates = _smallest_sorted(flat_scores, n_candidates)
        candidate_scores = np.take_along_axis(flat_scores, candidates, axis=1)
        parents, new_words = np.divmod(candidates, n_words)
        candidate_hash = np.take_along_axis(hyp_hash, parents, axis=1) + ctx.hashes[new_words]

        # Одну и ту же комбинацию слов можно получить в разном порядке — оставляем первую
        same = candidate_hash[:, :, None] == candidate_hash[:, None, :]
        earlier = np.tri(n_candidates, k=-1, dtype=bool)  # earlier[i, j] = j < i
        duplicate = np.any(same & earlier[None], axis=2)
        candidate_scores = np.where(duplicate, np.inf, candidate_scores)
        keep = np.argsort(candidate_scores, axis=1, kind="stable")[:, :width]

        parents = np.take_along_axis(parents, keep, axis=1)
        new_words = np.take_along_axis(new_words, keep, axis=1)
        distances = np.take_along_axis(candidate_scores, keep, axis=1)
        hyp_hash = np.take_along_axis(candidate_hash, keep, axis=1)
        residual_dots = residual_dots[point_idx, parents] - ctx.gram[new_words]
        used = used[point_idx, parents]
        used[point_idx, beam_idx, ctx.word_book[new_words]] = True
        chosen = chosen[point_idx, parents]
        chosen[point_idx, beam_idx, ctx.word_book[new_words]] = new_words % ctx.codebook_size

    best = np.argmin(distances, axis=1)
    return chosen[np.arange(n_points), best]


def _smallest_sorted(values: np.ndarray, k: int) -> np.ndarray:
    """Индексы k наименьших элементов в каждой строке, отсортированные по возрастанию."""
    if k < values.shape[1]:
        part = np.argpartition(values, k - 1, axis=1)[:, :k]
    else:
        part = np.tile(np.arange(values.shape[1]), (len(values), 1))
    order = np.argsort(np.take_along_axis(values, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def _point_errors(X: FloatArray, X_hat: FloatArray) -> np.ndarray:
    return np.sum((X.astype(np.float64) - X_hat) ** 2, axis=1)
