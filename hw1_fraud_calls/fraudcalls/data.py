"""Загрузка данных: ICFD-31k (размеченные диалоги) и неразмеченные реальные транскрипты.

Единый формат диалога — список реплик ``[(speaker, text), ...]``. Класс задачи:
``normal`` для легитимных звонков и название домена мошенничества (banking, ecommerce, ...)
для мошеннических — итого 11 классов на основной выборке. Cross-domain выборка содержит
мошенничество неизвестных типов, поэтому на ней оценивается только бинарное качество
(fraud / normal), как и в статье.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard

NORMAL = "normal"
# Домены из release_summary.json датасета (main_batch_domains)
FRAUD_DOMAINS = (
    "bank_payment_fraud",
    "ecommerce_marketplace",
    "utility_bill_service",
    "job_employment",
    "loan_shark_harassment",
    "tech_support_account",
    "personal_emergency_extortion",
    "insurance_healthcare",
    "travel_lottery",
    "government_impersonation",
)
CLASSES: tuple[str, ...] = (NORMAL, *FRAUD_DOMAINS)
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
SPLITS = ("train", "validation", "test", "cross_domain")

Turn = tuple[str, str]


@dataclass
class Conversation:
    conv_id: str
    turns: list[Turn]
    label: str | None  # None для неразмеченных данных
    split: str
    domain: str | None = None
    is_fraud: bool | None = None
    meta: dict = field(default_factory=dict)

    @property
    def label_id(self) -> int:
        if self.label is None:
            raise ValueError(f"{self.conv_id} is unlabeled")
        return CLASS_TO_ID[self.label]


def format_turns(turns: list[Turn], max_turns: int | None = None) -> str:
    """Текст для модели: «Agent: ... Customer: ...», при max_turns — только первые реплики."""
    selected = turns if max_turns is None else turns[:max_turns]
    return " ".join(f"{speaker}: {text.strip()}" for speaker, text in selected)


# ----------------------------------------------------------------------------- ICFD-31k


def _read_jsonl_zst(path: Path):
    with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def _domain_from_record(record: dict) -> str | None:
    """Домен берём из release_metadata, иначе из явного поля или пути источника."""
    release = record.get("release_metadata")
    if isinstance(release, dict) and isinstance(release.get("domain"), str):
        return release["domain"].lower()
    for key in ("domain", "fraud_umbrella", "umbrella", "category", "source_domain"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value.lower()
    scenario = record.get("scenario")
    if isinstance(scenario, dict):
        for key in ("domain", "category", "umbrella"):
            if isinstance(scenario.get(key), str):
                return scenario[key].lower()
    for key in ("source_file", "file", "path", "source_path"):
        value = record.get(key)
        if isinstance(value, str):
            for domain in FRAUD_DOMAINS:
                if re.search(rf"(^|/|_){domain}(/|_|\.)", value):
                    return domain
    return None


def parse_icfd_record(record: dict, split: str, index: int) -> Conversation:
    verdict = str(record.get("final_verdict", "")).strip().upper()
    is_fraud = verdict in {"YES", "FRAUD", "1", "TRUE"}
    domain = _domain_from_record(record)
    turns = [(t["speaker"], t["text"]) for t in record["transcript"] if t.get("text")]
    conv_id = str(record.get("session_id", record.get("id", f"{split}_{index}")))
    # cross_domain: неизвестные типы мошенничества, метки класса нет — только бинарная оценка
    label = None if split == "cross_domain" else (domain if is_fraud else NORMAL)
    scenario = record.get("scenario") if isinstance(record.get("scenario"), dict) else {}
    case_type = str(scenario.get("case_type", record.get("case_type", ""))).replace("_", " ")
    return Conversation(
        conv_id=f"icfd_{split}_{conv_id}",
        turns=turns,
        label=label,
        split=split,
        domain=domain,
        is_fraud=is_fraud,
        meta={"case_type": case_type, "scenario_id": scenario.get("scenario_id")},
    )


def load_icfd(root: Path, splits: tuple[str, ...] = SPLITS) -> list[Conversation]:
    """Читает source_conversations/<split>-*.jsonl.zst (и .jsonl / .parquet, если такие есть)."""
    base = root / "source_conversations" if (root / "source_conversations").exists() else root
    conversations: list[Conversation] = []
    for split in splits:
        files = sorted(base.glob(f"{split}-*.jsonl.zst")) + sorted(base.glob(f"{split}-*.jsonl"))
        parquet = sorted(base.glob(f"{split}-*.parquet"))
        if not files and not parquet:
            raise FileNotFoundError(f"No files for split {split!r} in {base}")
        index = 0
        for path in files:
            reader = (
                _read_jsonl_zst(path)
                if path.suffix == ".zst"
                else map(json.loads, path.read_text(encoding="utf-8").splitlines())
            )
            for record in reader:
                conversations.append(parse_icfd_record(record, split, index))
                index += 1
        for path in parquet:
            for record in pd.read_parquet(path).to_dict("records"):
                conversations.append(parse_icfd_record(_normalize_parquet(record), split, index))
                index += 1
    return conversations


def _normalize_parquet(record: dict) -> dict:
    transcript = record.get("transcript")
    if isinstance(transcript, str):
        record["transcript"] = json.loads(transcript)
    elif transcript is not None and not isinstance(transcript, list):
        record["transcript"] = list(transcript)
    return record


# --------------------------------------------------------------- неразмеченные реальные данные


def load_ftc_robocalls(metadata_csv: Path, language: str = "en") -> list[Conversation]:
    """Транскрипты робозвонков из расследования FTC (wspr-ncsu/robocall-audio-dataset).

    Это монологи автоответчика без собеседника, поэтому вся запись — одна реплика Agent.
    """
    frame = pd.read_csv(metadata_csv)
    frame = frame[(frame["language"] == language) & frame["transcript"].notna()]
    return [
        Conversation(
            conv_id=f"ftc_{Path(row.file_name).stem}",
            turns=[("Agent", str(row.transcript))],
            label=None,
            split="unlabeled",
            meta={"source": "ftc"},
        )
        for row in frame.itertuples()
    ]


def load_youtube_scam(root: Path) -> list[Conversation]:
    """BothBosu/youtube-scam-conversations: транскрипты реальных разговоров со скамерами.

    Формат на Hugging Face может быть csv/parquet/jsonl; берём первый подходящий столбец
    с диалогом. Разбиваем на реплики по маркерам говорящих, если они есть.
    """
    files = [p for ext in ("*.parquet", "*.csv", "*.jsonl", "*.json") for p in root.rglob(ext)]
    if not files:
        raise FileNotFoundError(f"No data files under {root}")
    frames = []
    for path in files:
        if path.suffix == ".parquet":
            frames.append(pd.read_parquet(path))
        elif path.suffix == ".csv":
            frames.append(pd.read_csv(path))
        else:
            frames.append(pd.read_json(path, lines=path.suffix == ".jsonl"))
    frame = pd.concat(frames, ignore_index=True)
    text_column = next(
        c for c in ("dialogue", "conversation", "transcript", "text") if c in frame.columns
    )
    conversations = []
    for i, text in enumerate(frame[text_column].astype(str)):
        conversations.append(
            Conversation(
                conv_id=f"yt_{i}",
                turns=split_into_turns(text),
                label=None,
                split="unlabeled",
                meta={"source": "youtube"},
            )
        )
    return conversations


_SPEAKER_RE = re.compile(r"(?:^|\n)\s*([A-Za-z][A-Za-z ]{0,20}?)\s*:\s*")


def split_into_turns(text: str) -> list[Turn]:
    """«Scammer: ... Victim: ...» -> список реплик; без маркеров — одна реплика Agent."""
    parts = _SPEAKER_RE.split(text)
    if len(parts) < 3:
        return [("Agent", text.strip())]
    turns = []
    for speaker, utterance in zip(parts[1::2], parts[2::2], strict=False):
        role = (
            "Customer" if re.search(r"victim|customer|user|caller|me\b", speaker, re.I) else "Agent"
        )
        if utterance.strip():
            turns.append((role, utterance.strip()))
    return turns or [("Agent", text.strip())]


def to_frame(conversations: list[Conversation]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "conv_id": [c.conv_id for c in conversations],
            "split": [c.split for c in conversations],
            "label": [c.label for c in conversations],
            "domain": [c.domain for c in conversations],
            "is_fraud": [c.is_fraud for c in conversations],
            "case_type": [c.meta.get("case_type") for c in conversations],
            "n_turns": [len(c.turns) for c in conversations],
            "n_words": [sum(len(t.split()) for _, t in c.turns) for c in conversations],
        }
    )


def stratified_resplit(
    conversations: list[Conversation],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, list[Conversation]]:
    """Собственное разбиение train/validation/test основной выборки.

    Официальные validation и test ICFD-31k почти целиком состоят из мошенничества
    (23 легитимных диалога из 4500 в test), поэтому для оценки непригодны: константный
    ответ «мошенничество» даёт на них 99.5 % accuracy. Здесь все 30 000 диалогов основной
    выборки перемешиваются и делятся со стратификацией по (класс, тип сценария).
    """
    rng = np.random.default_rng(seed)
    main = [c for c in conversations if c.split != "cross_domain"]
    strata: dict[tuple, list[Conversation]] = {}
    for conv in main:
        strata.setdefault((conv.label, conv.meta.get("case_type")), []).append(conv)
    result: dict[str, list[Conversation]] = {"train": [], "validation": [], "test": []}
    for members in strata.values():
        order = rng.permutation(len(members))
        n_train = round(fractions[0] * len(members))
        n_val = round(fractions[1] * len(members))
        for i, idx in enumerate(order):
            split = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
            result[split].append(members[idx])
    for split, items in result.items():
        rng.shuffle(items)  # type: ignore[arg-type]
        for conv in items:
            conv.split = split
    return result
