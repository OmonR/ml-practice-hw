import numpy as np
import pandas as pd
import pytest
from crowdkit.aggregation import DawidSkene as CrowdKitDawidSkene
from crowdkit.aggregation import MajorityVote as CrowdKitMajorityVote

from crowd.aggregation import (
    DawidSkene,
    accuracy_to_log_odds_weight,
    agreement_weights,
    golden_set_weights,
    majority_vote,
    weighted_majority_vote,
    weighted_majority_vote_proba,
)
from crowd.data import CrowdDataset
from crowd.evaluation import evaluate, expected_calibration_error
from crowd.simulation import CLASS_NAMES, SimulationConfig, simulate
from crowd.statistics import gini, krippendorff_alpha_nominal, summarize


@pytest.fixture(scope="module")
def small_simulation():
    return simulate(SimulationConfig(n_tasks=400, n_workers=60, seed=1))


def _to_crowdkit(answers: pd.DataFrame) -> pd.DataFrame:
    return answers.rename(columns={"worker": "performer"})[["task", "performer", "label"]].rename(
        columns={"performer": "worker"}
    )


def test_majority_vote_basic():
    answers = pd.DataFrame(
        {"task": ["a", "a", "a", "b", "b"], "worker": list("xyzxy"), "label": [1, 1, 0, 2, 0]}
    )
    result = majority_vote(answers, n_classes=3)
    assert result["a"] == 1
    assert result["b"] == 0  # ничья 2 vs 0 разрешается в пользу меньшего класса


def test_majority_vote_matches_crowdkit(small_simulation):
    answers = small_simulation.dataset.answers
    ours = majority_vote(answers, len(CLASS_NAMES))
    theirs = CrowdKitMajorityVote().fit_predict(_to_crowdkit(answers))
    # crowd-kit разрешает ничьи случайно, поэтому сравниваем только задания без ничьих
    counts = pd.crosstab(answers["task"], answers["label"])
    top = np.sort(counts.to_numpy(), axis=1)
    decisive = counts.index[top[:, -1] > top[:, -2]] if top.shape[1] > 1 else counts.index
    assert (ours.loc[decisive] == theirs.loc[decisive]).all()


def test_log_odds_weight_is_zero_at_chance():
    weights = accuracy_to_log_odds_weight(pd.Series({"w": 1 / 3}), n_classes=3)
    assert weights["w"] == pytest.approx(0.0, abs=1e-9)
    assert accuracy_to_log_odds_weight(pd.Series({"w": 0.9}), 3)["w"] > 0
    assert accuracy_to_log_odds_weight(pd.Series({"w": 0.1}), 3)["w"] < 0


def test_wmv_lets_one_expert_outvote_two_spammers():
    answers = pd.DataFrame(
        {"task": ["t"] * 3, "worker": ["expert", "s1", "s2"], "label": [0, 1, 1]}
    )
    weights = accuracy_to_log_odds_weight(
        pd.Series({"expert": 0.99, "s1": 0.4, "s2": 0.4}), n_classes=2
    )
    assert majority_vote(answers, 2)["t"] == 1
    assert weighted_majority_vote(answers, weights, 2)["t"] == 0
    proba = weighted_majority_vote_proba(answers, weights, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_golden_and_agreement_weights_rank_spammers_low(small_simulation):
    result = small_simulation
    golden = golden_set_weights(result.golden_answers)
    agreement = agreement_weights(result.dataset.answers, len(CLASS_NAMES))
    workers = result.workers.set_index("worker")
    for weights in (golden, agreement):
        by_type = weights.groupby(workers.loc[weights.index, "archetype"]).mean()
        assert by_type["careful"] > by_type["spammer"]


def test_dawid_skene_likelihood_is_nondecreasing(small_simulation):
    model = DawidSkene(len(CLASS_NAMES), n_iter=30).fit(small_simulation.dataset.answers)
    history = np.array(model.log_likelihood_history_)
    assert np.all(np.diff(history) >= -1e-6 * abs(history[0]))


def test_dawid_skene_matches_crowdkit(small_simulation):
    answers = small_simulation.dataset.answers
    ours = DawidSkene(len(CLASS_NAMES), n_iter=100, smoothing=0.0, tol=1e-9).fit(answers)
    theirs = CrowdKitDawidSkene(n_iter=100, tol=1e-9).fit(_to_crowdkit(answers))
    agreement = (ours.predict() == theirs.labels_.loc[ours.predict().index]).mean()
    assert agreement > 0.98


def test_dawid_skene_recovers_confusion_of_a_paranoid_worker():
    rng = np.random.default_rng(0)
    n_tasks, n_workers = 2000, 15
    truth = rng.integers(0, 3, n_tasks)
    rows = []
    for w in range(n_workers):
        for t in range(n_tasks):
            if w == 0:  # «параноик»: легитимное часто называет мошенничеством
                label = 2 if truth[t] == 0 and rng.random() < 0.5 else truth[t]
            else:
                label = truth[t] if rng.random() < 0.8 else rng.integers(0, 3)
            rows.append((t, f"w{w}", label))
    answers = pd.DataFrame(rows, columns=["task", "worker", "label"])
    model = DawidSkene(3).fit(answers)
    assert model.confusion_["w0"][0, 2] == pytest.approx(0.5, abs=0.05)
    assert evaluate(model.predict(), pd.Series(truth), 3)["accuracy"] > 0.99


def test_gini_and_alpha_edge_cases():
    assert gini(np.array([5, 5, 5])) == pytest.approx(0.0)
    assert gini(np.array([0, 0, 10])) > 0.6
    perfect = np.array([[3, 0], [0, 3], [3, 0]])
    assert krippendorff_alpha_nominal(perfect) == pytest.approx(1.0)
    random = np.array([[1, 1], [1, 1], [1, 1]])
    assert krippendorff_alpha_nominal(random) < 0.0


def test_summary_and_ece_run_on_simulation(small_simulation):
    summary = summarize(small_simulation.dataset)
    assert 0.0 < summary["worker_acc_mean"] < 1.0
    assert summary["n_classes"] == 3
    model = DawidSkene(3).fit(small_simulation.dataset.answers)
    ece = expected_calibration_error(model.posterior_, small_simulation.dataset.truth)
    assert 0.0 <= ece <= 1.0


def test_crowd_dataset_validates_columns():
    with pytest.raises(ValueError, match="missing"):
        CrowdDataset("x", pd.DataFrame({"task": [1], "worker": [1]}), pd.Series(dtype=int), 2)
