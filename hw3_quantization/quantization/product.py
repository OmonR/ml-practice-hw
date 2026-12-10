"""Product Quantization (Jégou et al., 2011) и его вариант с поворотом OPQ (Ge et al., 2013)."""

from __future__ import annotations

from typing import Self

import numpy as np

from quantization.base import CodeArray, FloatArray, Quantizer, squared_error
from quantization.kmeans import assign_to_nearest, fit_kmeans


class ProductQuantizer(Quantizer):
    """Разбивает R^D на M подпространств и в каждом независимо обучает k-means с K центроидами.

    Вектор кодируется M индексами ближайших центроидов, восстановление — конкатенация.
    Если D не делится на M, подпространства получаются разной ширины (np.array_split).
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
        self.subspaces: list[np.ndarray] | None = None
        self.codebooks: list[FloatArray] | None = None

    def fit(self, X: FloatArray) -> Self:
        n_dims = X.shape[1]
        if n_dims < self.n_codebooks:
            raise ValueError(f"Cannot split {n_dims} dims into {self.n_codebooks} subspaces")
        self.subspaces = np.array_split(np.arange(n_dims), self.n_codebooks)
        self.codebooks = [
            fit_kmeans(X[:, dims], self.codebook_size, self.kmeans_iter, self.seed + m)
            for m, dims in enumerate(self.subspaces)
        ]
        self.train_error_history = [squared_error(X, self.reconstruct(X))]
        return self

    def encode(self, X: FloatArray) -> CodeArray:
        self._check_fitted("codebooks")
        assert self.subspaces is not None and self.codebooks is not None
        codes = np.empty((len(X), self.n_codebooks), dtype=np.int64)
        for m, (dims, codebook) in enumerate(zip(self.subspaces, self.codebooks, strict=True)):
            codes[:, m] = assign_to_nearest(X[:, dims], codebook)
        return codes

    def decode(self, codes: CodeArray) -> FloatArray:
        self._check_fitted("codebooks")
        assert self.codebooks is not None
        parts = [codebook[codes[:, m]] for m, codebook in enumerate(self.codebooks)]
        return np.concatenate(parts, axis=1)


class OptimizedProductQuantizer(Quantizer):
    """OPQ (непараметрический вариант): ищем ортогональный поворот R, после которого PQ точнее.

    Чередуем: (1) PQ на X @ R; (2) R — решение ортогональной задачи Прокруста
    min_R ||X R - Y||, где Y — PQ-восстановление. Используется как дополнительный бейзлайн,
    чтобы отделить эффект «PQ режет коррелированные признаки» от эффекта структуры данных.
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        n_iter: int = 10,
        kmeans_iter: int = 10,
        seed: int = 0,
    ) -> None:
        super().__init__(n_codebooks, codebook_size)
        self.n_iter = n_iter
        self.kmeans_iter = kmeans_iter
        self.seed = seed
        self.rotation: FloatArray | None = None
        self.pq: ProductQuantizer | None = None

    def fit(self, X: FloatArray) -> Self:
        rotation = np.eye(X.shape[1], dtype=X.dtype)
        self.train_error_history = []
        for iteration in range(self.n_iter):
            X_rotated = X @ rotation
            pq = ProductQuantizer(
                self.n_codebooks, self.codebook_size, self.kmeans_iter, self.seed + iteration
            ).fit(X_rotated)
            Y = pq.reconstruct(X_rotated)
            # Поворот ортогонален, поэтому ошибка в повёрнутом пространстве равна исходной
            self.train_error_history.append(squared_error(X_rotated, Y))
            u, _, vt = np.linalg.svd(X.T @ Y)
            rotation = (u @ vt).astype(X.dtype)
        self.rotation = rotation
        self.pq = ProductQuantizer(
            self.n_codebooks, self.codebook_size, self.kmeans_iter, self.seed
        ).fit(X @ rotation)
        self.train_error_history.append(self.pq.train_error_history[-1])
        return self

    def encode(self, X: FloatArray) -> CodeArray:
        self._check_fitted("pq")
        assert self.pq is not None and self.rotation is not None
        return self.pq.encode(X @ self.rotation)

    def decode(self, codes: CodeArray) -> FloatArray:
        self._check_fitted("pq")
        assert self.pq is not None and self.rotation is not None
        return self.pq.decode(codes) @ self.rotation.T
