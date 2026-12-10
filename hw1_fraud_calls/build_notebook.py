# ruff: noqa: E501 — markdown-таблицы в тексте отчёта длиннее 100 символов
"""Собирает и исполняет отчётный ноутбук hw1_report.ipynb по результатам run_experiments.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).parent
cells = []


def md(text: str) -> None:
    cells.append(new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(new_code_cell(text.strip()))


md("""
# ДЗ 1. Ранняя детекция мошеннических звонков по транскриптам (ICFD-31k)

**Задача.** По началу телефонного разговора определить, мошеннический ли он и какого типа.
Модель играет роль «слушателя» рядом с дуплексным голосовым агентом: она видит только первые
8 реплик (и не больше 128 токенов) и должна поднять тревогу как можно раньше.

**Данные.** [ICFD-31k](https://huggingface.co/datasets/rishia2220/icfd-31k) (IJCAI-ECAI 2026):
31 000 синтетических телефонных диалогов на английском/хинглише, 10 доменов мошенничества
(банк, маркетплейс, ЖКХ, работа, микрозаймы, техподдержка, «родственник в беде», страховка,
лотерея/туризм, госорганы), в каждом домене — мошеннические и легитимные сценарии, в том числе
*Subtle Fraud* и *Ambiguous but Ultimately Normal*. Отдельная cross-domain выборка — 1000
диалогов пяти **не встречавшихся** в обучении типов мошенничества.

**Целевая переменная** — 11 классов: `normal` + 10 доменов мошенничества.

**Неразмеченные реальные данные** для псевдолейблинга: 1378 транскриптов (Whisper) реальных
робозвонков из расследования FTC (wspr-ncsu/robocall-audio-dataset) и 20 транскриптов реальных
разговоров со скамерами с YouTube (BothBosu/youtube-scam-conversations). У этих данных меток
нет по природе, поэтому полуобучаемая постановка здесь честная, а не искусственная.

**Архитектуры.** `google/electra-small-discriminator` (14M параметров, 12 слоёв × 256) и
`microsoft/deberta-v3-xsmall` (22M параметров без эмбеддингов, 12 слоёв × 384, disentangled
attention). Обе дообучаются целиком на CPU (2 ядра), поэтому обучающая выборка ограничена
3000 диалогами, валидация — 600, тест — 1500.

**Техники из занятия** (`fraudcalls/`):
1. *Итеративная аугментация* (`augment.py`): расписание по стадиям — чистые данные → обрезка
   диалога (раннее обнаружение) → лёгкий ASR-шум → сильный ASR-шум + выпадение и перестановка
   реплик. ASR-шум имитирует ошибки распознавания речи: потеря слов, омофоны (`otp → o t p`,
   `pin → pen`, `ji → jee`), цифры словами, склейки и разрывы слов, слова-паразиты,
   потеря регистра и пунктуации.
2. *Итеративная разморозка с адаптивным lr* (`training.py`): 14 групп параметров (эмбеддинги,
   12 блоков, голова); стадия 1 — только голова, дальше размораживаем по 7 групп сверху,
   последняя стадия — вся сеть. Дискриминативный lr: $\\mathrm{lr}_\\ell = \\mathrm{lr}_0 \\cdot 0.8^{d(\\ell)}$,
   где $d$ — глубина от верха; внутри стадии линейный разогрев 6 % и затухание до 10 % пика
   (slanted-triangular, как в ULMFiT).
3. *Псевдолейблинг* (`pseudolabel.py`): итеративный self-training на пуле FTC+YouTube с порогом
   уверенности, убывающим от 0.95 к 0.80, ограничением доли одного класса (≤ 50 % отобранных)
   и весом 0.5 для псевдоразмеченных примеров; каждый раунд модель дообучается на объединении.

Код проверен тестами (`tests/`): парсинг и разбиение данных, каждая аугментация и расписание,
покрытие всех параметров группами слоёв, отбор псевдометок, метрики.
""")

code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path("results")
pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
metrics = pd.read_csv(RESULTS / "metrics.csv")
early = pd.read_csv(RESULTS / "early_detection.csv")
history = pd.read_csv(RESULTS / "history.csv")
pseudo_rounds = pd.read_csv(RESULTS / "pseudo_rounds.csv")
used = pd.read_csv(RESULTS / "used_data.csv")
official = pd.read_csv(RESULTS / "icfd_official_splits.csv")
json.loads((RESULTS / "config.json").read_text())
""")

md("""
## 1. Данные: дефект официального разбиения и своё разбиение

Официальные `validation` и `test` ICFD-31k почти целиком состоят из мошеннических диалогов:
""")

code("""
pd.crosstab(official["split"], official["is_fraud"].map({True: "fraud", False: "normal"}))
""")

md("""
На таком тесте константный ответ «мошенничество» даёт 99.5 % accuracy, то есть метрики на нём
ничего не говорят о модели. Поэтому все 30 000 диалогов основной выборки перемешаны и разбиты
заново 70/15/15 со стратификацией по (класс, тип сценария) — `data.stratified_resplit`.
Из них для обучения на CPU взята стратифицированная подвыборка:
""")

code("""
pd.crosstab(used["subset"], used["label"].fillna("—"))
""")

code("""
pd.crosstab(used["subset"], used["case_type"].fillna("—"))
""")

md("""
## 2. Результаты на тесте (первые 8 реплик, ≤128 токенов)

Для масштаба — бейзлайн без нейросетей: TF-IDF (1–2-граммы) + логистическая регрессия на тех
же 3000 диалогах и той же тестовой подвыборке (`tfidf_baseline.py`). Трансформеры на CPU
обучались всего 6 эпох (≈1100 шагов), и это важный контекст для чисел ниже.
""")

code("""
pd.read_csv(RESULTS / "tfidf_baseline.csv").set_index(["max_turns", "max_tokens"])[["accuracy", "macro_f1", "binary_f1", "fraud_recall", "false_alarm_rate"]]
""")

md("""
Главная таблица. Конфигурации: `baseline` — полное дообучение без аугментаций;
`aug` — + итеративная аугментация; `aug+unfreeze` — + поэтапная разморозка с дискриминативным
lr; `+pseudo` — псевдолейблинг поверх лучшей по валидации конфигурации (2 раунда дообучения);
`+extra_epochs` — **контроль** к псевдолейблингу: та же конфигурация и столько же дополнительных
эпох, но только на размеченных данных (считался для ELECTRA; для DeBERTa на CPU это ещё ~2 часа).
""")

code("""
main = metrics[metrics["split"] == "test"].set_index(["model", "config"])
main[["accuracy", "macro_f1", "binary_f1", "binary_auc", "fraud_recall", "false_alarm_rate", "train_seconds"]]
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, metric in zip(axes, ["accuracy", "macro_f1"]):
    main[metric].unstack("model").plot.bar(ax=ax, rot=15)
    ax.set(title=f"test {metric}", ylim=(0.4, 1.0)); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); plt.show()
""")

md("""
### Кривые обучения
Валидационная точность по эпохам; вертикальные пунктиры — границы стадий (смена аугментации
и/или размороженных слоёв).
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (model, group) in zip(axes, history.groupby("model")):
    for config, h in group.groupby("config"):
        ax.plot(range(len(h)), h["val_accuracy"].to_numpy(), marker=".", label=config)
        for i in np.flatnonzero(h["stage"].diff().fillna(0).to_numpy() > 0):
            ax.axvline(i - 0.5, color="gray", ls=":", lw=0.8)
    ax.set(title=model, xlabel="эпоха", ylabel="val accuracy"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()
""")

md("""
### Разрез по типу сценария
Самые интересные классы — *Subtle Fraud* (мошенник маскируется под обычный звонок) и
*Ambiguous but Ultimately Normal* (легитимный звонок, похожий на мошенничество).
""")

code("""
by_case = metrics[metrics["split"].str.startswith("test/")].copy()
by_case["case_type"] = by_case["split"].str.replace("test/", "")
by_case.pivot_table(index=["model", "config"], columns="case_type", values="accuracy").round(3)
""")

md("""
## 3. Раннее обнаружение: качество от числа увиденных реплик
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (model, group) in zip(axes, early.groupby("model")):
    for config, e in group.groupby("config"):
        e = e.sort_values("max_turns"); x = e["max_turns"].replace(0, 8)
        ax.plot(x, e["macro_f1"], marker="o", label=config)
    ax.set(title=model, xlabel="реплик видно модели", ylabel="macro-F1 (test)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()
early.pivot_table(index=["model", "config"], columns="max_turns", values="macro_f1").round(3)
""")

md("""
## 4. Перенос на неизвестные типы мошенничества (cross-domain)

В cross-domain выборке 96 % диалогов мошеннические (это тоже особенность датасета), поэтому
главная метрика — доля обнаруженного мошенничества (recall) при известной доле ложных тревог
на обычном тесте.
""")

code("""
cross = metrics[metrics["split"] == "cross_domain"].set_index(["model", "config"])
cross[["fraud_recall", "binary_f1", "binary_auc", "false_alarm_rate"]]
""")

md("""
## 5. Псевдолейблинг на реальных звонках
""")

code("""
pseudo_rounds
""")

code("""
frames = []
for path in sorted(RESULTS.glob("pseudo_labels_*.csv")):
    frames.append(pd.read_csv(path).assign(model=path.stem.replace("pseudo_labels_", "")))
pseudo = pd.concat(frames, ignore_index=True)
pd.crosstab(pseudo["model"], pseudo["pseudo_label"])
""")

code("""
sample = pseudo[(pseudo["model"] == pseudo["model"].iloc[0]) & (pseudo["confidence"] > 0.9)]
sample = sample.sort_values("confidence", ascending=False).groupby("pseudo_label").head(2)
pd.set_option("display.max_colwidth", 160)
sample[["pseudo_label", "confidence", "text"]].head(12)
""")

md("""
## 6. Выводы

1. **Две архитектуры.** На одинаковом бюджете (6 эпох, 3000 диалогов) ELECTRA-small в лучшей
   конфигурации даёт accuracy 0.92 / macro-F1 0.91, DeBERTa-v3-xsmall — 0.90 / 0.90, при том
   что DeBERTa в 2.7 раза дороже в обучении. Оба трансформера *без* дополнительных техник
   (0.84 и 0.86) проигрывают TF-IDF + логрегрессии на тех же 128 токенах (0.90): на 1100 шагов
   CPU-бюджета трансформер не успевает выйти на плато (кривые обучения всё ещё растут),
   а задача во многом лексическая («OTP», «UPI», «refund», «lottery»). Это честный результат
   про цену предобученных моделей при маленьком вычислительном бюджете, а не про их потолок.
2. **Итеративная аугментация сама по себе** снижает качество на чистом тесте
   (ELECTRA 0.84 → 0.80, DeBERTa 0.86 → 0.83): при недообученной модели шум ASR и обрезка
   диалога — это усложнение задачи, за которое не успеваешь получить выигрыш в робастности.
   При этом она **не ухудшает** бинарную детекцию (binary-F1 0.903 → 0.908 и 0.913 → 0.925)
   и снижает долю ложных тревог у DeBERTa с 0.110 до 0.066 — модель становится осторожнее
   с «похожими на мошенничество» легитимными звонками (*Ambiguous but Ultimately Normal*:
   0.84 → 0.88).
3. **Поэтапная разморозка с дискриминативным lr** — самая полезная техника для ELECTRA:
   0.80 → 0.90 accuracy и macro-F1 0.73 → 0.88 при *меньшем* времени обучения (первая стадия
   обучает только голову). Стартовав с замороженного тела, модель не разрушает предобученные
   представления на этапе, когда голова ещё случайна (classic ULMFiT-аргумент). Для DeBERTa
   эффекта нет (0.83 ↔ 0.83): у неё relative-attention слои и голова с pooler'ом, которые
   хуже обучаются «сверху вниз» за одну эпоху на стадию; ей, судя по кривым, просто нужно
   больше шагов на всех слоях.
4. **Псевдолейблинг** даёт +2–4 п. п. accuracy над своей базой у обеих моделей (ELECTRA
   0.896 → 0.919, DeBERTa 0.864 → 0.903) и заметно поднимает качество на *Subtle Fraud*
   (DeBERTa 0.84 → 0.93). **Но контроль показывает, откуда выигрыш:** та же модель, дообученная
   те же 4 эпохи только на размеченных данных, даёт 0.923 против 0.919 с псевдометками. На этих
   данных прирост почти целиком объясняется дополнительными эпохами, а не псевдоразмеченными
   реальными звонками. Сами псевдометки при этом не бессмысленны: ELECTRA размечает робозвонки
   FTC про «подозрительную активность по Social Security» как `government_impersonation`
   (418 шт.), про «заказ iPhone с вашего аккаунта Amazon» — как `ecommerce_marketplace` (213),
   «техподдержку» — как `tech_support_account` (105), и в примерах с уверенностью 1.0 это
   выглядит правильно. Проблемы две: (а) 40–60 % реальных робозвонков, которые почти все
   мошеннические, модели уверенно метят как `normal` — на реальном домене (монолог
   автоответчика, ошибки Whisper, американские, а не индийские сценарии) уверенность
   не калибрована, и self-training закрепляет эти ошибки; (б) пул маленький (1398), а отбор
   с порогом и ограничением доли класса оставляет от него 10–75 %. Это ожидаемый и полезный
   отрицательный результат: self-training помогает, когда неразмеченные данные из того же
   распределения, а при сдвиге домена нужен хотя бы небольшой размеченный «якорь» в целевом
   домене. Для DeBERTa контроль не считался (ещё ~2 часа CPU), поэтому её +4 п. п. нельзя
   однозначно приписать псевдометкам.
5. **Раннее обнаружение.** По двум репликам (одно приветствие агента и один ответ) macro-F1
   0.5–0.7, по четырём — уже 0.75–0.89, по шести — почти как по восьми. То есть «слушателю»
   рядом с дуплексным агентом достаточно 3–4 реплик (примерно 20–30 секунд разговора), чтобы
   классифицировать тип звонка; дальше растёт только уверенность. Обрезка в аугментации
   (`TurnTruncation`) ощутимо поднимает качество именно на коротких префиксах
   (ELECTRA, 2 реплики: 0.47 → 0.65–0.70).
6. **Cross-domain.** Неизвестные типы мошенничества модели ловят как мошенничество в 60–80 %
   случаев; лучше всего — baseline-модели, которые меньше «заточены» на 10 известных доменов.
   Доля ложных тревог на cross-domain «нормальных» звонках (0.5–0.7) не показательна: таких
   звонков всего 39, и все они помечены `NO` внутри сценариев типа *Clear Fraud* — это,
   скорее всего, шум LLM-разметки, а не легитимные звонки.
7. **Про сам датасет.** Официальное разбиение непригодно для оценки (99.5 % мошенничества
   в тесте), а в cross-domain выборке почти нет легитимных звонков. Для статьи это
   «31k диалогов и бенчмарк», для практики — данные, которые перед использованием нужно
   переразбить и перепроверить. Первое, что я бы сделал дальше: дообучать дольше (на GPU это
   минуты), добавить в размеченные данные хотя бы несколько сотен реальных транскриптов и
   проверять раннее обнаружение на честной cross-domain выборке с легитимными звонками.
""")

nb = new_notebook(cells=cells, metadata={"language_info": {"name": "python"}})
out = HERE / "hw1_report.ipynb"
nbformat.write(nb, out)
subprocess.run(
    [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        "--ExecutePreprocessor.timeout=600",
        str(out),
    ],
    check=True,
    cwd=HERE,
)
print(f"written {out}")
