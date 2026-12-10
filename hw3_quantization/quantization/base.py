"""Общий интерфейс векторных квантизаторов."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]
CodeArray = NDArray[np.integer]


class Quantizer(ABC):
    """Кодирует вектор из R^D набором из M индексов, каждый — из словаря размера K.

    Все методы этой работы используют одинаковый бюджет: M * log2(K) бит на вектор,
    поэтому их ошибки сравнимы напрямую.
    """

    def __init__(self, n_codebooks: int, codebook_size: int = 256) -> None:
        if n_codebooks < 1:
            raise ValueError(f"n_codebooks must be positive, got {n_codebooks}")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be at least 2, got {codebook_size}")
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.train_error_history: list[float] = []

    @property
    def bits_per_vector(self) -> float:
        return self.n_codebooks * float(np.log2(self.codebook_size))

    @abstractmethod
    def fit(self, X: FloatArray) -> Self:
        """Обучает словари на выборке X формы (N, D)."""

    @abstractmethod
    def encode(self, X: FloatArray) -> CodeArray:
        """Возвращает коды формы (N, M)."""

    @abstractmethod
    def decode(self, codes: CodeArray) -> FloatArray:
        """Восстанавливает векторы формы (N, D) по кодам."""

    def reconstruct(self, X: FloatArray) -> FloatArray:
        return self.decode(self.encode(X))

    def _check_fitted(self, attribute: str) -> None:
        if getattr(self, attribute, None) is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted yet, call fit() first")


def squared_error(X: FloatArray, X_hat: FloatArray) -> float:
    """Средняя по объектам квадратичная ошибка восстановления ||x - x_hat||^2."""
    return float(np.mean(np.sum((X - X_hat) ** 2, axis=1)))
