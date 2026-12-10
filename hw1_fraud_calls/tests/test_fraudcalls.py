import random

import numpy as np
import pytest

from fraudcalls.augment import (
    AsrNoise,
    Compose,
    IterativeAugmentation,
    TurnDropout,
    TurnShuffle,
    TurnTruncation,
)
from fraudcalls.data import (
    CLASSES,
    NORMAL,
    Conversation,
    format_turns,
    parse_icfd_record,
    split_into_turns,
    stratified_resplit,
)
from fraudcalls.metrics import classification_metrics
from fraudcalls.pseudolabel import select_confident

TURNS = [
    ("Agent", "Hello, this is Rohan from the bank security team."),
    ("Customer", "Haan, what happened?"),
    ("Agent", "Your account 1234 is blocked, please share the OTP."),
    ("Customer", "I will not share the OTP."),
]


def _record(verdict: str, domain: str, case_type: str = "Clear Fraud") -> dict:
    return {
        "transcript": [{"speaker": s, "text": t, "timestamp_end": 1.0} for s, t in TURNS],
        "final_verdict": verdict,
        "session_id": 7,
        "scenario": {"scenario_id": 3, "case_type": case_type},
        "release_metadata": {"domain": domain},
    }


def test_parse_icfd_record_labels():
    fraud = parse_icfd_record(_record("YES", "bank_payment_fraud"), "train", 0)
    normal = parse_icfd_record(_record("NO", "bank_payment_fraud", "Clear Normal"), "train", 1)
    cross = parse_icfd_record(_record("YES", "cross_domain_1", "Clear_Fraud"), "cross_domain", 2)
    assert fraud.label == "bank_payment_fraud" and fraud.label_id == CLASSES.index(fraud.label)
    assert normal.label == NORMAL and normal.is_fraud is False
    assert cross.label is None and cross.is_fraud is True
    assert cross.meta["case_type"] == "Clear Fraud"
    assert len(fraud.turns) == 4


def test_format_turns_prefix():
    text = format_turns(TURNS, max_turns=2)
    assert text.startswith("Agent: Hello") and "OTP" not in text
    assert format_turns(TURNS).count("Customer:") == 2


def test_split_into_turns_detects_speakers():
    turns = split_into_turns("Scammer: give me the code\nVictim: no way\nScammer: now!")
    assert [s for s, _ in turns] == ["Agent", "Customer", "Agent"]
    assert split_into_turns("plain robocall text") == [("Agent", "plain robocall text")]


def test_stratified_resplit_keeps_proportions():
    convs = []
    for i in range(200):
        label = "normal" if i % 2 else "tech_support_account"
        convs.append(Conversation(f"c{i}", TURNS, label, "train", meta={"case_type": "x"}))
    splits = stratified_resplit(convs, seed=1)
    assert sorted(len(v) for v in splits.values()) == [30, 30, 140]
    for items in splits.values():
        share = np.mean([c.label == "normal" for c in items])
        assert share == pytest.approx(0.5, abs=0.05)


def test_truncation_returns_prefix():
    rng = random.Random(0)
    out = TurnTruncation(min_turns=2, probability=1.0)(TURNS, rng)
    assert 2 <= len(out) <= len(TURNS) and out == TURNS[: len(out)]


def test_asr_noise_changes_text_but_keeps_speakers():
    rng = random.Random(0)
    noisy = AsrNoise(strength=0.5)(TURNS, rng)
    assert [s for s, _ in noisy] == [s for s, _ in TURNS]
    assert any(a != b for a, b in zip(noisy, TURNS, strict=True))
    assert AsrNoise(strength=0.0, lowercase_probability=0.0)(TURNS, rng) == TURNS


def test_dropout_and_shuffle_bounds():
    rng = random.Random(0)
    dropped = TurnDropout(rate=1.0)(TURNS, rng)
    assert dropped == [TURNS[0]]
    shuffled = TurnShuffle(rate=1.0)(TURNS, rng)
    assert sorted(shuffled) == sorted(TURNS)


def test_iterative_schedule_grows():
    schedule = IterativeAugmentation(n_stages=4)
    stage_steps = [schedule.for_stage(s) for s in range(4)]
    assert isinstance(stage_steps[0], Compose) and stage_steps[0].steps == []
    assert len(stage_steps[1].steps) < len(stage_steps[2].steps) < len(stage_steps[3].steps)
    strengths = [
        step.strength for s in stage_steps for step in s.steps if isinstance(step, AsrNoise)
    ]
    assert strengths == sorted(strengths)


def test_select_confident_caps_class_share():
    proba = np.zeros((10, 3))
    proba[:8, 0] = 0.99  # восемь уверенных «класс 0»
    proba[8:, 1] = 0.97
    proba += 0.005
    selected, labels = select_confident(proba, threshold=0.9, max_per_class_fraction=0.5)
    assert (labels == 0).sum() <= 5 and (labels == 1).sum() == 2
    assert np.all(proba[selected].max(axis=1) >= 0.9)
    none, _ = select_confident(proba, threshold=0.999, max_per_class_fraction=0.5)
    assert len(none) == 0


def test_classification_metrics_binary_view():
    labels = np.array([0, 0, 1, 2])
    proba = np.eye(len(CLASSES))[[0, 1, 1, 2]]
    m = classification_metrics(labels, proba)
    assert m["accuracy"] == 0.75
    assert m["fraud_recall"] == 1.0 and m["false_alarm_rate"] == 0.5


@pytest.mark.slow
def test_layer_groups_cover_all_parameters(tmp_path):
    pytest.importorskip("torch")
    from pathlib import Path

    from fraudcalls.training import Classifier, TrainConfig

    model_dir = Path("data/hw1/electra-small")
    if not model_dir.exists():
        pytest.skip("model weights are not available")
    clf = Classifier(TrainConfig(model_path=str(model_dir)))
    groups = clf.layer_groups()
    n_in_groups = sum(p.numel() for g in groups for p in g)
    assert n_in_groups == sum(p.numel() for p in clf.model.parameters())
    assert clf.set_trainable(1) < clf.set_trainable(len(groups))
