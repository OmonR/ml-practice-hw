"""Симуляция асессорской разметки телефонных звонков: «легитимный» / «спам» / «мошенничество».

Сценарий: антифрод-система отправляет на ручную проверку фрагменты транскриптов звонков,
асессоры краудсорсинговой платформы ставят одну из трёх меток. Модель повторяет механизмы,
из-за которых реальная разметка шумная, и которые разобраны в отчёте:

* архетипы исполнителей: внимательные, средние, «параноики» (всюду видят мошенничество),
  «доверчивые» (пропускают мошенничество) и спамеры, отвечающие наугад;
* несимметричные ошибки: спам путают с мошенничеством чаще, чем легитимный звонок с ним;
* трудность заданий и «ловушки»: на трудном задании правдоподобная ошибочная метка
  (например, мошенник хорошо имитирует службу безопасности банка) ловит многих сразу, то есть
  ошибки разных людей коррелированы — это нарушает предпосылку независимости в Dawid-Skene;
* тяжёлый хвост активности: немногие исполнители делают большую часть работы;
* контрольные задания (ханипоты) и бан за низкую точность на них;
* динамическое перекрытие: 3 ответа, при несогласии добираем по одному, максимум 5;
* время ответа: логнормальное, спамеры отвечают подозрительно быстро.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from crowd.data import CrowdDataset

CLASS_NAMES = ("legit", "spam", "fraud")
LEGIT, SPAM, FRAUD = range(len(CLASS_NAMES))

# Насколько «соседние» классы: строка — истинный класс, столбец — куда уходит ошибка
ERROR_AFFINITY = np.array(
    [
        [0.0, 0.7, 0.3],  # легитимный звонок чаще примут за спам, чем за мошенничество
        [0.4, 0.0, 0.6],  # спам и мошенничество путают друг с другом чаще всего
        [0.2, 0.8, 0.0],
    ]
)


@dataclass(frozen=True)
class Archetype:
    """Тип исполнителя. Параметры задают априорные распределения, из которых сэмплируется
    конкретный человек: точность ~ Beta(skill_a, skill_b), подверженность ловушкам ~ Beta(...)."""

    name: str
    share: float
    skill_a: float
    skill_b: float
    susceptibility_a: float
    susceptibility_b: float
    error_bias: tuple[float, float, float] = (1.0, 1.0, 1.0)  # множитель к ERROR_AFFINITY
    seconds_median: float = 20.0
    is_spammer: bool = False


DEFAULT_ARCHETYPES: tuple[Archetype, ...] = (
    Archetype("careful", 0.42, 16.0, 2.0, 2.0, 6.0, seconds_median=28.0),
    Archetype("average", 0.30, 6.0, 3.0, 3.0, 4.0, seconds_median=18.0),
    Archetype("paranoid", 0.08, 6.0, 3.0, 2.0, 5.0, error_bias=(0.3, 1.0, 5.0)),
    Archetype("gullible", 0.08, 6.0, 3.0, 5.0, 2.0, error_bias=(5.0, 1.0, 0.3)),
    Archetype("spammer", 0.12, 1.0, 1.0, 1.0, 1.0, seconds_median=4.0, is_spammer=True),
)


@dataclass(frozen=True)
class SimulationConfig:
    n_tasks: int = 3000
    n_workers: int = 400
    class_prior: tuple[float, float, float] = (0.55, 0.25, 0.20)
    archetypes: tuple[Archetype, ...] = DEFAULT_ARCHETYPES
    difficulty_a: float = 1.2  # трудность задания ~ Beta(a, b): большинство лёгкие, хвост трудных
    difficulty_b: float = 5.0
    base_overlap: int = 3
    max_overlap: int = 5
    stop_margin: int = 2  # отрыв лидирующей метки, после которого ответы больше не собираем
    golden_share: float = 0.03  # доля контрольных заданий с известным ответом
    golden_rate: float = 0.1  # доля контрольных заданий в каждой «странице» работы
    page_size: int = 5  # сколько заданий исполнитель берёт за один заход
    ban_min_golden: int = 5  # бан проверяем после стольких контрольных ответов
    ban_threshold: float = 0.5  # точность на контрольных ниже порога — бан
    activity_sigma: float = 1.4  # разброс логнормальной активности исполнителей
    seconds_sigma: float = 0.6
    seed: int = 0
    worker_overrides: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulationResult:
    dataset: CrowdDataset  # ответы на обычных заданиях + эталон для них
    golden_answers: pd.DataFrame  # ответы на контрольных заданиях (task, worker, label, truth)
    tasks: pd.DataFrame  # task, truth, difficulty, decoy, is_golden
    workers: pd.DataFrame  # worker, archetype, skill, susceptibility, banned, ...


def simulate(config: SimulationConfig | None = None) -> SimulationResult:
    config = config or SimulationConfig()
    rng = np.random.default_rng(config.seed)
    tasks = _sample_tasks(config, rng)
    workers, confusion = _sample_workers(config, rng)
    answers = _run_platform(config, tasks, workers, confusion, rng)

    golden_ids = set(tasks.loc[tasks["is_golden"], "task"])
    is_golden = answers["task"].isin(golden_ids)
    truth = tasks.set_index("task")["truth"]
    golden_answers = answers[is_golden].join(truth.rename("truth"), on="task")
    regular = answers[~is_golden].reset_index(drop=True)
    regular_truth = truth[truth.index.isin(regular["task"].unique())]
    dataset = CrowdDataset(
        "synthetic_fraud_calls", regular, regular_truth, len(CLASS_NAMES), CLASS_NAMES
    )
    return SimulationResult(dataset, golden_answers.reset_index(drop=True), tasks, workers)


def _sample_tasks(config: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    truth = rng.choice(len(CLASS_NAMES), size=config.n_tasks, p=config.class_prior)
    decoy = np.array([rng.choice(len(CLASS_NAMES), p=ERROR_AFFINITY[y]) for y in truth])
    n_golden = round(config.golden_share * config.n_tasks)
    is_golden = np.zeros(config.n_tasks, dtype=bool)
    is_golden[rng.choice(config.n_tasks, size=n_golden, replace=False)] = True
    difficulty = rng.beta(config.difficulty_a, config.difficulty_b, size=config.n_tasks)
    # Контрольные задания на практике подбирают однозначными
    difficulty[is_golden] *= 0.3
    return pd.DataFrame(
        {
            "task": [f"call_{i:05d}" for i in range(config.n_tasks)],
            "truth": truth,
            "difficulty": difficulty,
            "decoy": decoy,
            "is_golden": is_golden,
        }
    )


def _sample_workers(
    config: SimulationConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray]:
    """Возвращает таблицу исполнителей и их матрицы ответов (W, C, C) без учёта ловушек."""
    shares = np.array([a.share for a in config.archetypes])
    kinds = rng.choice(len(config.archetypes), size=config.n_workers, p=shares / shares.sum())
    n_classes = len(CLASS_NAMES)
    confusion = np.empty((config.n_workers, n_classes, n_classes))
    rows = []
    for w, kind in enumerate(kinds):
        archetype = config.archetypes[kind]
        skill = rng.beta(archetype.skill_a, archetype.skill_b)
        susceptibility = rng.beta(archetype.susceptibility_a, archetype.susceptibility_b)
        if archetype.is_spammer:
            # Спамер не смотрит на задание: у него одно распределение ответов на все случаи
            preference = rng.dirichlet(np.full(n_classes, 0.7))
            confusion[w] = np.tile(preference, (n_classes, 1))
            susceptibility = 0.0
        else:
            errors = ERROR_AFFINITY * np.asarray(archetype.error_bias)[None, :]
            errors /= errors.sum(axis=1, keepdims=True)
            confusion[w] = skill * np.eye(n_classes) + (1.0 - skill) * errors
        rows.append(
            {
                "worker": f"w{w:04d}",
                "archetype": archetype.name,
                "skill": skill,
                "susceptibility": susceptibility,
                "activity": rng.lognormal(0.0, config.activity_sigma),
                "seconds_median": archetype.seconds_median * rng.lognormal(0.0, 0.3),
            }
        )
    return pd.DataFrame(rows), confusion


def _respond(
    worker: int,
    task_row: pd.Series,
    workers: pd.DataFrame,
    confusion: np.ndarray,
    rng: np.random.Generator,
) -> int:
    fooled_probability = task_row["difficulty"] * workers.at[worker, "susceptibility"]
    if rng.random() < fooled_probability:
        return int(task_row["decoy"])
    return int(rng.choice(confusion.shape[1], p=confusion[worker, task_row["truth"]]))


def _run_platform(
    config: SimulationConfig,
    tasks: pd.DataFrame,
    workers: pd.DataFrame,
    confusion: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Пул заданий с динамическим перекрытием, контрольными заданиями и баном."""
    regular = deque(tasks.index[~tasks["is_golden"]])
    golden = tasks.index[tasks["is_golden"]].to_numpy()
    needed = {t: config.base_overlap for t in regular}
    labels: dict[int, list[int]] = {t: [] for t in tasks.index}
    done_by: dict[int, set[int]] = {t: set() for t in tasks.index}
    golden_stats = np.zeros((len(workers), 2), dtype=int)  # [верных, всего]
    banned = np.zeros(len(workers), dtype=bool)
    activity = workers["activity"].to_numpy()
    records = []

    while regular:
        active = np.flatnonzero(~banned)
        weights = activity[active] / activity[active].sum()
        worker = int(rng.choice(active, p=weights))
        page = _take_page(config, regular, golden, done_by, worker, rng)
        for task in page:
            row = tasks.loc[task]
            label = _respond(worker, row, workers, confusion, rng)
            seconds = workers.at[worker, "seconds_median"] * rng.lognormal(0, config.seconds_sigma)
            records.append((row["task"], workers.at[worker, "worker"], label, seconds))
            done_by[task].add(worker)
            labels[task].append(label)
            if row["is_golden"]:
                golden_stats[worker] += (int(label == row["truth"]), 1)
            elif len(labels[task]) >= needed[task]:
                _finish_or_extend(config, task, labels[task], needed, regular)
        correct, total = golden_stats[worker]
        if total >= config.ban_min_golden and correct / total < config.ban_threshold:
            banned[worker] = True

    workers["banned"] = banned
    workers["golden_answers"] = golden_stats[:, 1]
    workers["golden_accuracy"] = np.divide(
        golden_stats[:, 0],
        golden_stats[:, 1],
        out=np.full(len(workers), np.nan),
        where=golden_stats[:, 1] > 0,
    )
    return pd.DataFrame(records, columns=["task", "worker", "label", "seconds"])


def _take_page(
    config: SimulationConfig,
    regular: deque,
    golden: np.ndarray,
    done_by: dict[int, set[int]],
    worker: int,
    rng: np.random.Generator,
) -> list[int]:
    """Страница из page_size заданий: обычные из очереди (не сделанные этим исполнителем)
    плюс с вероятностью golden_rate каждое место занимает контрольное задание."""
    page: list[int] = []
    taken: list[int] = []
    skipped: list[int] = []
    while len(page) < config.page_size and regular:
        if rng.random() < config.golden_rate:
            unseen = [g for g in golden if worker not in done_by[g] and g not in page]
            if unseen:
                page.append(int(rng.choice(unseen)))
                continue
        task = regular.popleft()
        if worker in done_by[task]:
            skipped.append(task)
            continue
        page.append(task)
        taken.append(task)
    # Взятые обычные задания возвращаем в конец очереди: если нужно больше ответов, их доберут
    regular.extend(taken)
    regular.extendleft(reversed(skipped))
    return page


def _finish_or_extend(
    config: SimulationConfig,
    task: int,
    task_labels: list[int],
    needed: dict[int, int],
    regular: deque,
) -> None:
    """Динамическое перекрытие: задание закрыто, если лидирующая метка опережает вторую
    хотя бы на config.stop_margin голосов или набрано max_overlap ответов; иначе +1 ответ."""
    counts = np.sort(np.bincount(task_labels, minlength=len(CLASS_NAMES)))[::-1]
    if counts[0] - counts[1] >= config.stop_margin or needed[task] >= config.max_overlap:
        if task in regular:
            regular.remove(task)
        return
    needed[task] += 1
