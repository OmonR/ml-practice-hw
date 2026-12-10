"""Аугментации диалогов и итеративный (curriculum) план их применения.

Три семейства, каждое мотивировано тем, как диалог выглядит для дуплексной голосовой модели,
слушающей звонок в реальном времени:

* ``TurnTruncation`` — модель видит только начало разговора (раннее обнаружение);
* ``AsrNoise`` — транскрипт приходит из ASR: потеря слов, замены на похожие по звучанию,
  склейки/разрывы слов, пропавшая пунктуация и регистр, цифры словами;
* ``TurnDropout`` / ``TurnShuffle`` — потерянные фрагменты и перепутанный порядок реплик
  при наложении речи.

``IterativeAugmentation`` — расписание: на каждой стадии обучения сила аугментации растёт,
а набор семейств расширяется. Так модель сначала учится на чистых данных, а потом
постепенно привыкает к шуму (обратный порядок даёт медленную сходимость на малых данных).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from fraudcalls.data import Turn

# Пары, которые ASR путает в английской/хинглиш речи (подмены в обе стороны)
CONFUSABLE_PAIRS = [
    ("to", "two"),
    ("for", "four"),
    ("one", "won"),
    ("there", "their"),
    ("your", "you're"),
    ("account", "a count"),
    ("otp", "o t p"),
    ("pin", "pen"),
    ("card", "cart"),
    ("bank", "bang"),
    ("block", "blog"),
    ("refund", "re fund"),
    ("verify", "very fine"),
    ("upi", "you pee eye"),
    ("rupees", "rupee's"),
    ("ji", "jee"),
    ("haan", "han"),
    ("thik", "theek"),
    ("sir", "sure"),
    ("ma'am", "mam"),
    ("kyc", "k y c"),
    ("aadhaar", "adhar"),
    ("number", "numbers"),
    ("police", "please"),
    ("loan", "lone"),
    ("prize", "price"),
    ("link", "ling"),
]
CONFUSIONS: dict[str, str] = {}
for a, b in CONFUSABLE_PAIRS:
    CONFUSIONS.setdefault(a, b)
    CONFUSIONS.setdefault(b, a)

DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}
FILLERS = ("uh", "um", "haan", "achha", "okay", "hmm")


class Augmentation:
    def __call__(self, turns: list[Turn], rng: random.Random) -> list[Turn]:
        raise NotImplementedError


@dataclass(frozen=True)
class TurnTruncation(Augmentation):
    """Оставляет случайный префикс диалога длиной от min_turns до всех реплик."""

    min_turns: int = 2
    probability: float = 0.5

    def __call__(self, turns: list[Turn], rng: random.Random) -> list[Turn]:
        if len(turns) <= self.min_turns or rng.random() > self.probability:
            return turns
        return turns[: rng.randint(self.min_turns, len(turns))]


@dataclass(frozen=True)
class AsrNoise(Augmentation):
    """Пословный шум как от распознавания речи; strength — доля затронутых слов."""

    strength: float = 0.1
    lowercase_probability: float = 0.5

    def __call__(self, turns: list[Turn], rng: random.Random) -> list[Turn]:
        lowercase = rng.random() < self.lowercase_probability
        return [(speaker, self._noise_text(text, rng, lowercase)) for speaker, text in turns]

    def _noise_text(self, text: str, rng: random.Random, lowercase: bool) -> str:
        if lowercase:
            text = re.sub(r"[^\w\s']", " ", text.lower())
        words = text.split()
        result: list[str] = []
        for word in words:
            if rng.random() >= self.strength:
                result.append(word)
                continue
            action = rng.random()
            key = word.lower().strip(".,!?")
            if action < 0.3:
                continue  # слово потеряно
            if action < 0.55 and key in CONFUSIONS:
                result.append(CONFUSIONS[key])
            elif action < 0.7 and any(ch.isdigit() for ch in word):
                result.append(" ".join(DIGIT_WORDS.get(ch, ch) for ch in word))
            elif action < 0.8 and result:
                result[-1] = result[-1] + word  # склейка с предыдущим словом
            elif action < 0.9 and len(word) > 5:
                cut = rng.randint(2, len(word) - 2)
                result.extend([word[:cut], word[cut:]])  # разрыв слова
            else:
                result.extend([rng.choice(FILLERS), word])
        return " ".join(result) if result else text


@dataclass(frozen=True)
class TurnDropout(Augmentation):
    """Выбрасывает реплики (кроме первой) с вероятностью rate — пропавшие фрагменты звука."""

    rate: float = 0.1

    def __call__(self, turns: list[Turn], rng: random.Random) -> list[Turn]:
        kept = [turns[0]] + [t for t in turns[1:] if rng.random() >= self.rate]
        return kept


@dataclass(frozen=True)
class TurnShuffle(Augmentation):
    """Меняет местами соседние реплики с вероятностью rate — наложение речи, ошибки диаризации."""

    rate: float = 0.1

    def __call__(self, turns: list[Turn], rng: random.Random) -> list[Turn]:
        turns = list(turns)
        for i in range(len(turns) - 1):
            if rng.random() < self.rate:
                turns[i], turns[i + 1] = turns[i + 1], turns[i]
        return turns


@dataclass
class Compose(Augmentation):
    steps: list[Augmentation] = field(default_factory=list)

    def __call__(self, turns: list[Turn], rng: random.Random) -> list[Turn]:
        for step in self.steps:
            turns = step(turns, rng)
        return turns or [("Agent", "")]


@dataclass
class IterativeAugmentation:
    """Расписание аугментаций по стадиям обучения.

    stage 0: без аугментаций (чистый старт);
    stage 1: только обрезка диалога (учим раннее обнаружение);
    stage 2: + лёгкий ASR-шум;
    stage 3+: сильный ASR-шум, выпадение и перестановка реплик.
    """

    n_stages: int = 4
    max_asr_strength: float = 0.25

    def for_stage(self, stage: int) -> Augmentation:
        if stage <= 0:
            return Compose([])
        progress = min(stage, self.n_stages - 1) / max(self.n_stages - 1, 1)
        steps: list[Augmentation] = [TurnTruncation(probability=0.5)]
        if stage >= 2:
            steps.append(AsrNoise(strength=self.max_asr_strength * progress))
        if stage >= 3:
            steps.append(TurnDropout(rate=0.1 * progress))
            steps.append(TurnShuffle(rate=0.1 * progress))
        return Compose(steps)
