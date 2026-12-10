"""Tree Quantization (Babenko & Lempitsky, CVPR 2015).

Как и в AQ, x ≈ c_1(i_1) + ... + c_M(i_M), но на словари наложено ограничение:
словари — вершины остовного дерева T, каждое измерение d закреплено ровно за одним ребром (m, n),
и только словари m и n имеют ненулевые значения по измерению d. Тогда

    ||x - Σ c_m(i_m)||^2 = const + Σ_m U_m(i_m) + Σ_{(m,n)∈T} V_mn(i_m, i_n),
    U_m(i) = -2<x, c_m(i)> + ||c_m(i)||^2,   V_mn(i, j) = 2<c_m(i), c_n(j)>,

то есть кодирование — это MAP-вывод в древесной MRF, который точно решается динамическим
программированием за O(M K^2). Обучение чередует три шага:
    1) МНК-словари для каждого возможного ребра (по измерениям задача распадается);
    2) выбор дерева и привязки измерений к рёбрам — целочисленная программа (ILP);
    3) точное перекодирование обучающей выборки DP.
Каждый шаг не увеличивает ошибку, а инициализация кодами PQ гарантирует ошибку не хуже PQ.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass
from typing import Self

import numpy as np
import scipy.linalg
import scipy.sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from quantization.base import CodeArray, FloatArray, Quantizer, squared_error
from quantization.product import OptimizedProductQuantizer, ProductQuantizer

Edge = tuple[int, int]


@dataclass(frozen=True)
class PairFit:
    """МНК-решение для пары словарей (m, n) по всем измерениям сразу."""

    values: np.ndarray  # (2K, D): первые K строк — значения словаря m, последние K — словаря n
    errors: np.ndarray  # (D,): ошибка по каждому измерению, если отдать его ребру (m, n)


class TreeQuantizer(Quantizer):
    """Tree Quantization с обучением структуры дерева через ILP (scipy.optimize.milp / HiGHS).

    Args:
        n_codebooks: число словарей M (вершин дерева), M >= 2.
        codebook_size: размер словаря K.
        n_iter: максимум итераций обучения.
        tol: остановка, если относительное улучшение ошибки за итерацию меньше tol.
        kmeans_iter: итерации k-means в PQ-инициализации.
        ridge: относительная L2-регуляризация в МНК.
        batch_size: размер батча при кодировании (память ~ batch_size * K^2).
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        n_iter: int = 10,
        tol: float = 1e-4,
        kmeans_iter: int = 25,
        ridge: float = 1e-6,
        batch_size: int = 128,
        seed: int = 0,
    ) -> None:
        if n_codebooks < 2:
            raise ValueError("Tree quantization needs at least two codebooks")
        super().__init__(n_codebooks, codebook_size)
        self.n_iter = n_iter
        self.tol = tol
        self.kmeans_iter = kmeans_iter
        self.ridge = ridge
        self.batch_size = batch_size
        self.seed = seed
        self.edges: list[Edge] | None = None
        self.dim_to_edge: np.ndarray | None = None  # (D,) индекс ребра в self.edges
        self.codebooks: FloatArray | None = None  # (M, K, D), нули вне «своих» измерений
        self._schedule: _MessageSchedule | None = None
        self._pairwise: dict[Edge, np.ndarray] = {}

    def fit(self, X: FloatArray) -> Self:
        pq = ProductQuantizer(self.n_codebooks, self.codebook_size, self.kmeans_iter, self.seed)
        codes = pq.fit(X).encode(X)
        self.train_error_history = [pq.train_error_history[-1]]
        pairs = list(itertools.combinations(range(self.n_codebooks), 2))

        for _ in range(self.n_iter):
            fits = {
                pair: fit_pair_least_squares(X, codes, pair, self.codebook_size, self.ridge)
                for pair in pairs
            }
            pair_errors = np.stack([fits[pair].errors for pair in pairs])
            tree_pairs, dim_to_pair = learn_coding_tree(pair_errors, pairs, self.n_codebooks)
            self._set_structure(X.shape[1], X.dtype, pairs, tree_pairs, dim_to_pair, fits)
            codes = self.encode(X)
            self.train_error_history.append(squared_error(X, self.decode(codes)))
            previous, current = self.train_error_history[-2:]
            if previous - current <= self.tol * previous:
                break
        return self

    def encode(self, X: FloatArray) -> CodeArray:
        self._check_fitted("codebooks")
        assert self.codebooks is not None and self._schedule is not None
        codes = np.empty((len(X), self.n_codebooks), dtype=np.int64)
        for start in range(0, len(X), self.batch_size):
            batch = X[start : start + self.batch_size].astype(np.float64)
            codes[start : start + len(batch)] = self._encode_batch(batch)
        return codes

    def decode(self, codes: CodeArray) -> FloatArray:
        self._check_fitted("codebooks")
        assert self.codebooks is not None
        result = np.zeros((len(codes), self.codebooks.shape[2]), dtype=self.codebooks.dtype)
        for m in range(self.n_codebooks):
            result += self.codebooks[m, codes[:, m]]
        return result

    def _set_structure(
        self,
        n_dims: int,
        dtype: np.dtype,
        pairs: list[Edge],
        tree_pairs: list[int],
        dim_to_pair: np.ndarray,
        fits: dict[Edge, PairFit],
    ) -> None:
        K = self.codebook_size
        codebooks = np.zeros((self.n_codebooks, K, n_dims), dtype=np.float64)
        for d in range(n_dims):
            m, n = pairs[dim_to_pair[d]]
            values = fits[(m, n)].values[:, d]
            codebooks[m, :, d] = values[:K]
            codebooks[n, :, d] = values[K:]
        self.edges = [pairs[p] for p in tree_pairs]
        edge_index = {pair_idx: i for i, pair_idx in enumerate(tree_pairs)}
        self.dim_to_edge = np.array([edge_index[p] for p in dim_to_pair])
        self.codebooks = codebooks.astype(dtype)
        self._schedule = _MessageSchedule.from_edges(self.n_codebooks, self.edges)
        self._pairwise = {
            (child, parent): 2.0 * codebooks[child] @ codebooks[parent].T
            for child, parent in self._schedule.child_parent_pairs()
        }

    def _encode_batch(self, batch: np.ndarray) -> np.ndarray:
        """Min-sum DP на дереве: сообщения от листьев к корню, затем обратный проход."""
        assert self.codebooks is not None and self._schedule is not None
        codebooks = self.codebooks.astype(np.float64)
        norms = np.sum(codebooks**2, axis=2)  # (M, K)
        beliefs = norms[None, :, :] - 2.0 * np.einsum("bd,mkd->bmk", batch, codebooks)
        n_points = len(batch)
        best_child_given_parent: dict[int, np.ndarray] = {}

        for child in reversed(self._schedule.order[1:]):
            parent = self._schedule.parent[child]
            # cost[b, i_child, i_parent] = belief_child(i_child) + V(i_child, i_parent)
            cost = beliefs[:, child, :, None] + self._pairwise[(child, parent)][None, :, :]
            best_child_given_parent[child] = np.argmin(cost, axis=1)
            beliefs[:, parent, :] += np.min(cost, axis=1)

        codes = np.empty((n_points, self.n_codebooks), dtype=np.int64)
        root = self._schedule.order[0]
        codes[:, root] = np.argmin(beliefs[:, root, :], axis=1)
        rows = np.arange(n_points)
        for child in self._schedule.order[1:]:
            parent_codes = codes[:, self._schedule.parent[child]]
            codes[:, child] = best_child_given_parent[child][rows, parent_codes]
        return codes


@dataclass(frozen=True)
class _MessageSchedule:
    """Порядок обхода дерева (BFS от корня 0) и родитель каждой вершины."""

    order: list[int]
    parent: dict[int, int]

    @classmethod
    def from_edges(cls, n_nodes: int, edges: list[Edge]) -> _MessageSchedule:
        neighbours: dict[int, list[int]] = {v: [] for v in range(n_nodes)}
        for m, n in edges:
            neighbours[m].append(n)
            neighbours[n].append(m)
        order, parent = [0], {}
        queue = deque([0])
        while queue:
            node = queue.popleft()
            for neighbour in neighbours[node]:
                if neighbour != 0 and neighbour not in parent:
                    parent[neighbour] = node
                    order.append(neighbour)
                    queue.append(neighbour)
        if len(order) != n_nodes:
            raise ValueError("Edges do not form a spanning tree")
        return cls(order=order, parent=parent)

    def child_parent_pairs(self) -> list[Edge]:
        return [(child, self.parent[child]) for child in self.order[1:]]


def fit_pair_least_squares(
    X: FloatArray, codes: CodeArray, pair: Edge, codebook_size: int, ridge: float = 1e-6
) -> PairFit:
    """МНК для ребра (m, n): x_d ≈ c_m(i_m)[d] + c_n(i_n)[d] независимо для каждого d.

    Матрица плана A = [onehot(i_m) | onehot(i_n)] общая для всех измерений,
    поэтому решаем одну систему 2K × 2K с D правыми частями.
    """
    m, n = pair
    K = codebook_size
    X64 = X.astype(np.float64)
    codes_m, codes_n = codes[:, m], codes[:, n]
    counts_m = np.bincount(codes_m, minlength=K)
    counts_n = np.bincount(codes_n, minlength=K)
    cooccurrence = np.bincount(codes_m * K + codes_n, minlength=K * K).reshape(K, K)

    gram = np.block([[np.diag(counts_m), cooccurrence], [cooccurrence.T, np.diag(counts_n)]])
    gram = gram.astype(np.float64)
    rhs = np.vstack([_sum_by_code(X64, codes_m, K), _sum_by_code(X64, codes_n, K)])

    regularized = gram.copy()
    regularized[np.diag_indices_from(regularized)] += ridge * max(np.trace(gram) / (2 * K), 1.0)
    values = scipy.linalg.solve(regularized, rhs, assume_a="pos")

    # ||x_d - A θ_d||^2 = x_d^T x_d - 2 θ_d^T A^T x_d + θ_d^T A^T A θ_d
    errors = (
        np.sum(X64**2, axis=0)
        - 2.0 * np.sum(values * rhs, axis=0)
        + np.sum(values * (gram @ values), axis=0)
    )
    return PairFit(values=values, errors=np.maximum(errors, 0.0))


def learn_coding_tree(
    pair_errors: np.ndarray, pairs: list[Edge], n_nodes: int, max_rounds: int = 100
) -> tuple[list[int], np.ndarray]:
    """Совместно выбирает остовное дерево и привязку измерений к его рёбрам.

    ILP из статьи: min Σ_{p,d} r_p[d] a_p[d]
        s.t. Σ_p a_p[d] = 1 для каждого d;  a_p[d] <= e_p;  Σ_p e_p = M - 1;
             Σ_{p ⊂ S} e_p <= |S| - 1 для подмножеств вершин S (запрет циклов).
    Ограничения на циклы добавляются лениво (delayed constraint generation):
    решаем, ищем цикл в ответе, добавляем отсечение и повторяем.

    Returns:
        Индексы рёбер дерева в списке pairs и для каждого измерения — индекс выбранной пары.
    """
    n_pairs, n_dims = pair_errors.shape
    n_vars = n_pairs + n_pairs * n_dims  # [e_p | a_{p,d}], a индексируется как p * D + d
    objective = np.concatenate([np.zeros(n_pairs), pair_errors.ravel()])
    scale = max(float(np.abs(objective).max()), 1e-12)  # нормируем для численной устойчивости

    a_index = (np.arange(n_pairs)[:, None] * n_dims + np.arange(n_dims)[None, :]) + n_pairs
    one_edge_per_dim = scipy.sparse.csr_matrix(
        (np.ones(n_pairs * n_dims), (np.tile(np.arange(n_dims), n_pairs), a_index.ravel())),
        shape=(n_dims, n_vars),
    )
    rows = np.arange(n_pairs * n_dims)
    link = scipy.sparse.csr_matrix(
        (
            np.concatenate([np.ones(n_pairs * n_dims), -np.ones(n_pairs * n_dims)]),
            (
                np.concatenate([rows, rows]),
                np.concatenate([a_index.ravel(), np.repeat(np.arange(n_pairs), n_dims)]),
            ),
        ),
        shape=(n_pairs * n_dims, n_vars),
    )
    edge_count = np.zeros((1, n_vars))
    edge_count[0, :n_pairs] = 1.0
    constraints = [
        LinearConstraint(one_edge_per_dim, 1.0, 1.0),
        LinearConstraint(link, -np.inf, 0.0),
        LinearConstraint(edge_count, n_nodes - 1, n_nodes - 1),
    ]
    integrality = np.concatenate([np.ones(n_pairs), np.zeros(n_pairs * n_dims)])

    for _ in range(max_rounds):
        result = milp(
            objective / scale,
            constraints=constraints,
            integrality=integrality,
            bounds=Bounds(0.0, 1.0),
        )
        if not result.success:
            raise RuntimeError(f"ILP for the coding tree failed: {result.message}")
        chosen = [p for p in range(n_pairs) if result.x[p] > 0.5]
        cyclic_components = _components_with_cycles(n_nodes, [pairs[p] for p in chosen])
        if not cyclic_components:
            tree_errors = pair_errors[chosen]
            dim_to_pair = np.asarray(chosen)[np.argmin(tree_errors, axis=0)]
            return chosen, dim_to_pair
        for component in cyclic_components:
            cut = np.zeros((1, n_vars))
            for p, (m, n) in enumerate(pairs):
                if m in component and n in component:
                    cut[0, p] = 1.0
            constraints.append(LinearConstraint(cut, -np.inf, len(component) - 1))
    raise RuntimeError("Constraint generation did not converge to a tree")


def _components_with_cycles(n_nodes: int, edges: list[Edge]) -> list[set[int]]:
    """Компоненты связности, в которых рёбер не меньше, чем вершин (т.е. есть цикл)."""
    parent = list(range(n_nodes))

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for m, n in edges:
        parent[find(m)] = find(n)
    components: dict[int, set[int]] = {}
    for v in range(n_nodes):
        components.setdefault(find(v), set()).add(v)
    edge_counts: dict[int, int] = {}
    for m, _ in edges:
        root = find(m)
        edge_counts[root] = edge_counts.get(root, 0) + 1
    return [nodes for root, nodes in components.items() if edge_counts.get(root, 0) >= len(nodes)]


def _sum_by_code(X: np.ndarray, codes: np.ndarray, n_codes: int) -> np.ndarray:
    """Сумма строк X по каждому значению кода: результат (n_codes, D)."""
    result = np.zeros((n_codes, X.shape[1]), dtype=X.dtype)
    np.add.at(result, codes, X)
    return result


class OptimizedTreeQuantizer(Quantizer):
    """OTQ в упрощённом виде: TQ в пространстве, повёрнутом поворотом из OPQ.

    В статье поворот дообучается совместно с деревом; здесь он фиксирован после OPQ —
    этого достаточно, чтобы ошибка гарантированно была не хуже OPQ (TQ инициализируется PQ-кодами
    в том же повёрнутом пространстве), и вдвое дешевле.
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        n_iter: int = 10,
        opq_iter: int = 8,
        kmeans_iter: int = 25,
        seed: int = 0,
    ) -> None:
        super().__init__(n_codebooks, codebook_size)
        self.n_iter = n_iter
        self.opq_iter = opq_iter
        self.kmeans_iter = kmeans_iter
        self.seed = seed
        self.rotation: FloatArray | None = None
        self.tree: TreeQuantizer | None = None

    def fit(self, X: FloatArray) -> Self:
        opq = OptimizedProductQuantizer(
            self.n_codebooks,
            self.codebook_size,
            self.opq_iter,
            kmeans_iter=max(self.kmeans_iter // 2, 1),
            seed=self.seed,
        ).fit(X)
        assert opq.rotation is not None
        self.rotation = opq.rotation
        self.tree = TreeQuantizer(
            self.n_codebooks,
            self.codebook_size,
            self.n_iter,
            kmeans_iter=self.kmeans_iter,
            seed=self.seed,
        ).fit(X @ self.rotation)
        self.train_error_history = self.tree.train_error_history
        return self

    def encode(self, X: FloatArray) -> CodeArray:
        self._check_fitted("tree")
        assert self.tree is not None and self.rotation is not None
        return self.tree.encode(X @ self.rotation)

    def decode(self, codes: CodeArray) -> FloatArray:
        self._check_fitted("tree")
        assert self.tree is not None and self.rotation is not None
        return self.tree.decode(codes) @ self.rotation.T
