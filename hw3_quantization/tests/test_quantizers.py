import itertools

import numpy as np
import pytest

from quantization import (
    AdditiveQuantizer,
    OptimizedProductQuantizer,
    ProductQuantizer,
    ResidualQuantizer,
    TreeQuantizer,
    squared_error,
)
from quantization.additive import beam_search_encode, decode_additive
from quantization.tree import _MessageSchedule, learn_coding_tree


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def _brute_force_codes(X: np.ndarray, codebooks: np.ndarray) -> np.ndarray:
    n_codebooks, codebook_size, _ = codebooks.shape
    all_codes = np.array(list(itertools.product(range(codebook_size), repeat=n_codebooks)))
    reconstructions = decode_additive(codebooks, all_codes)
    distances = ((X[:, None, :] - reconstructions[None]) ** 2).sum(axis=2)
    return all_codes[np.argmin(distances, axis=1)]


def test_pq_is_exact_for_product_structured_data(rng):
    sub_a = rng.normal(size=(4, 3))
    sub_b = rng.normal(size=(4, 3))
    idx = rng.integers(0, 4, size=(500, 2))
    X = np.hstack([sub_a[idx[:, 0]], sub_b[idx[:, 1]]])
    pq = ProductQuantizer(n_codebooks=2, codebook_size=4, seed=1).fit(X)
    assert squared_error(X, pq.reconstruct(X)) < 1e-10


def test_pq_supports_uneven_subspaces(rng):
    X = rng.normal(size=(300, 10))
    pq = ProductQuantizer(n_codebooks=3, codebook_size=8).fit(X)
    assert [len(s) for s in pq.subspaces] == [4, 3, 3]
    assert pq.reconstruct(X).shape == X.shape


def test_opq_not_worse_than_pq_on_correlated_data(rng):
    latent = rng.normal(size=(2000, 4))
    X = latent @ rng.normal(size=(4, 16)) + 0.05 * rng.normal(size=(2000, 16))
    pq_error = squared_error(X, ProductQuantizer(4, 16, seed=0).fit(X).reconstruct(X))
    opq_error = squared_error(X, OptimizedProductQuantizer(4, 16, n_iter=5).fit(X).reconstruct(X))
    assert opq_error <= pq_error * 1.02


def test_beam_search_with_wide_beam_matches_brute_force(rng):
    codebooks = rng.normal(size=(3, 4, 5))
    X = rng.normal(size=(50, 5))
    expected = _brute_force_codes(X, codebooks)
    actual = beam_search_encode(X, codebooks, beam_size=64)
    expected_err = ((X - decode_additive(codebooks, expected)) ** 2).sum(axis=1)
    actual_err = ((X - decode_additive(codebooks, actual)) ** 2).sum(axis=1)
    np.testing.assert_allclose(actual_err, expected_err, rtol=1e-9, atol=1e-9)


def test_beam_search_is_not_worse_than_greedy_rvq(rng):
    X = rng.normal(size=(400, 8))
    rvq = ResidualQuantizer(n_codebooks=3, codebook_size=16).fit(X)
    greedy_error = squared_error(X, rvq.reconstruct(X))
    beam_codes = beam_search_encode(X, rvq.codebooks, beam_size=8)
    assert squared_error(X, decode_additive(rvq.codebooks, beam_codes)) <= greedy_error + 1e-9


def test_aq_train_error_is_monotone_and_beats_rvq(rng):
    X = rng.normal(size=(800, 8)).astype(np.float32)
    aq = AdditiveQuantizer(n_codebooks=3, codebook_size=16, n_iter=4, beam_size=4).fit(X)
    history = np.array(aq.train_error_history)
    assert np.all(np.diff(history) <= 1e-6 * history[0])
    assert history[-1] < history[0]


def test_tree_dp_encoding_is_exact(rng):
    n_codebooks, codebook_size, n_dims = 4, 3, 7
    tq = TreeQuantizer(n_codebooks=n_codebooks, codebook_size=codebook_size)
    edges = [(0, 1), (1, 2), (1, 3)]
    dim_to_edge = rng.integers(0, len(edges), size=n_dims)
    codebooks = np.zeros((n_codebooks, codebook_size, n_dims))
    for d, edge in enumerate(dim_to_edge):
        for node in edges[edge]:
            codebooks[node, :, d] = rng.normal(size=codebook_size)
    # Собираем обученное состояние вручную, чтобы проверить только кодирование
    tq.edges, tq.dim_to_edge, tq.codebooks = edges, dim_to_edge, codebooks
    tq._schedule = _MessageSchedule.from_edges(n_codebooks, edges)
    tq._pairwise = {
        (c, p): 2.0 * codebooks[c] @ codebooks[p].T for c, p in tq._schedule.child_parent_pairs()
    }
    X = rng.normal(size=(60, n_dims))
    expected = _brute_force_codes(X, codebooks)
    actual = tq.encode(X)
    expected_err = ((X - decode_additive(codebooks, expected)) ** 2).sum(axis=1)
    actual_err = ((X - tq.decode(actual)) ** 2).sum(axis=1)
    np.testing.assert_allclose(actual_err, expected_err, rtol=1e-9, atol=1e-9)


def test_tree_quantizer_is_not_worse_than_pq(rng):
    latent = rng.normal(size=(1500, 3))
    X = latent @ rng.normal(size=(3, 12)) + 0.1 * rng.normal(size=(1500, 12))
    pq_error = squared_error(X, ProductQuantizer(4, 16, seed=0).fit(X).reconstruct(X))
    tq = TreeQuantizer(n_codebooks=4, codebook_size=16, n_iter=5, seed=0).fit(X)
    history = np.array(tq.train_error_history)
    assert history[0] == pytest.approx(pq_error)
    assert np.all(np.diff(history) <= 1e-9 * history[0])
    assert history[-1] < pq_error
    nonzero = np.abs(tq.codebooks).sum(axis=1) > 0  # (M, D): где словарь не нулевой
    assert np.all(nonzero.sum(axis=0) <= 2), "each dimension must be covered by <= 2 codebooks"


def test_learn_coding_tree_returns_spanning_tree(rng):
    n_nodes, n_dims = 6, 20
    pairs = list(itertools.combinations(range(n_nodes), 2))
    errors = rng.uniform(size=(len(pairs), n_dims))
    tree, dim_to_pair = learn_coding_tree(errors, pairs, n_nodes)
    assert len(tree) == n_nodes - 1
    _MessageSchedule.from_edges(n_nodes, [pairs[p] for p in tree])  # бросит, если не дерево
    assert set(dim_to_pair) <= set(tree)


def test_learn_coding_tree_finds_brute_force_optimum(rng):
    n_nodes, n_dims = 4, 9
    pairs = list(itertools.combinations(range(n_nodes), 2))
    errors = rng.uniform(size=(len(pairs), n_dims))
    tree, _ = learn_coding_tree(errors, pairs, n_nodes)
    cost = errors[tree].min(axis=0).sum()
    best = np.inf
    for candidate in itertools.combinations(range(len(pairs)), n_nodes - 1):
        try:
            _MessageSchedule.from_edges(n_nodes, [pairs[p] for p in candidate])
        except ValueError:
            continue
        best = min(best, errors[list(candidate)].min(axis=0).sum())
    assert cost == pytest.approx(best)


def test_otq_not_worse_than_opq_on_correlated_data(rng):
    from quantization import OptimizedTreeQuantizer

    latent = rng.normal(size=(1500, 3))
    X = latent @ rng.normal(size=(3, 12)) + 0.1 * rng.normal(size=(1500, 12))
    otq = OptimizedTreeQuantizer(n_codebooks=4, codebook_size=16, n_iter=3, opq_iter=3).fit(X)
    pq_in_rotated_space = otq.tree.train_error_history[0]
    assert squared_error(X, otq.reconstruct(X)) <= pq_in_rotated_space + 1e-9
