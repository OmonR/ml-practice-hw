"""Вспомогательные функции k-means, общие для всех квантизаторов."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from quantization.base import CodeArray, FloatArray

_ASSIGN_BATCH = 4096


def fit_kmeans(X: FloatArray, n_clusters: int, n_iter: int, seed: int) -> FloatArray:
    """Обучает k-means и возвращает центроиды формы (n_clusters, D)."""
    if len(X) < n_clusters:
        raise ValueError(f"Need at least {n_clusters} points for k-means, got {len(X)}")
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=1,
        max_iter=n_iter,
        random_state=seed,
    )
    return model.fit(X).cluster_centers_.astype(X.dtype, copy=False)


def assign_to_nearest(X: FloatArray, centroids: FloatArray) -> CodeArray:
    """Индекс ближайшего (по L2) центроида для каждой строки X."""
    centroid_norms = np.sum(centroids**2, axis=1)
    labels = np.empty(len(X), dtype=np.int64)
    for start in range(0, len(X), _ASSIGN_BATCH):
        batch = X[start : start + _ASSIGN_BATCH]
        # ||x - c||^2 = ||x||^2 - 2<x, c> + ||c||^2; ||x||^2 не влияет на argmin
        distances = centroid_norms[None, :] - 2.0 * batch @ centroids.T
        labels[start : start + len(batch)] = np.argmin(distances, axis=1)
    return labels
