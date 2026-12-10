# Практика машинного обучения — домашние задания

Три работы в одном репозитории, общая тема — машинное обучение в антифроде
(мошеннические звонки, разметка звонков асессорами, сжатие эмбеддингов для поиска).

| Папка | Задание | Отчёт |
|---|---|---|
| `hw1_fraud_calls/` | ДЗ 1. Ранняя детекция мошеннических звонков: две архитектуры, итеративная аугментация, итеративная разморозка с адаптивным lr, псевдолейблинг | `hw1_fraud_calls/hw1_report.ipynb` |
| `hw2_crowd_aggregation/` | ДЗ 2. Асессорские оценки: симулятор платформы, статистики против реальных датасетов, MV / WMV / Dawid–Skene | `hw2_crowd_aggregation/hw2_report.ipynb` |
| `hw3_quantization/` | ДЗ 3. Product / Additive / Tree Quantization на четырёх наборах векторов | `hw3_quantization/hw3_report.ipynb` |

В каждой папке: пакет с кодом (`fraudcalls/`, `crowd/`, `quantization/`), тесты `tests/`,
скрипт экспериментов `run_experiments.py`, папка `results/` с таблицами и графиками,
`build_notebook.py`, который собирает и исполняет отчётный ноутбук по результатам.
Ноутбуки только показывают результаты; вся логика — в пакетах, она покрыта тестами.

## Окружение

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ruff check . && pytest -q          # линтер и тесты (≈ 2 мин на CPU)
```

Python 3.11+. Все эксперименты считались на 2 ядрах CPU без GPU — это определило размеры
выборок (см. отчёты).

## Данные

Данные не хранятся в git; ожидаемая раскладка — папка `data/`:

```
data/
  hw1/icfd-31k/source_conversations/*.jsonl.zst   # hf download rishia2220/icfd-31k --repo-type dataset
  hw1/youtube-scam/youtube_scam_conversations.csv # hf download BothBosu/youtube-scam-conversations --repo-type dataset
  hw1/ftc/metadata.csv                            # github.com/wspr-ncsu/robocall-audio-dataset (только metadata.csv)
  hw1/electra-small/, hw1/deberta-v3-xsmall/      # hf download google/electra-small-discriminator, microsoft/deberta-v3-xsmall
  crowd/truth_inference/<dataset>/{answer,truth}.csv  # github.com/zhydhkcws/crowd_truth_infer, папка datasets/
  crowd/NetEaseCrowd_part_1.csv                   # github.com/fuxiAIlab/NetEaseCrowd-Dataset
  glove-wiki-gigaword-100.gz                      # скачивается скриптом ДЗ 3 автоматически
```

## Как воспроизвести

```bash
# ДЗ 1 (≈ 5 часов на 2 CPU; на GPU — минуты)
python hw1_fraud_calls/run_experiments.py --n-train 3000 --n-val 600 --n-test 1500
python hw1_fraud_calls/run_experiments.py --control-only --n-train 3000 --n-val 600 --n-test 1500
python hw1_fraud_calls/tfidf_baseline.py
python hw1_fraud_calls/build_notebook.py

# ДЗ 2 (≈ 3 минуты)
python hw2_crowd_aggregation/run_experiments.py --real-data-dir data/crowd
python hw2_crowd_aggregation/build_notebook.py

# ДЗ 3 (≈ 1.5 часа)
python hw3_quantization/run_experiments.py
python hw3_quantization/build_notebook.py
```

Все случайности фиксированы сидом (`--seed`, по умолчанию 0).

## Кратко о результатах

**ДЗ 1.** ELECTRA-small и DeBERTa-v3-xsmall, 11 классов (10 типов мошенничества + легитимные),
модель видит первые 8 реплик / 128 токенов. Лучшие конфигурации: ELECTRA с итеративной
аугментацией и поэтапной разморозкой — accuracy 0.92 / macro-F1 0.91 на тесте, DeBERTa — 0.90 / 0.90.
Поэтапная разморозка с дискриминативным lr дала ELECTRA +10 п. п.; аугментация сама по себе
на чистом тесте вредит, но снижает ложные тревоги; псевдолейблинг на реальных робозвонках FTC
даёт +2–4 п. п., однако контрольный запуск с теми же дополнительными эпохами без псевдометок даёт
столько же — выигрыш объясняется доп. обучением, а не псевдометками (сдвиг домена синтетика →
реальные звонки). Попутно найдено, что официальные validation/test ICFD-31k на 99.5 % состоят
из мошенничества и для оценки непригодны.

**ДЗ 2.** Симулятор краудсорсинговой платформы (архетипы асессоров, ловушки с коррелированными
ошибками, контрольные задания и бан, динамическое перекрытие). Статистики синтетики лежат внутри
диапазонов пяти реальных датасетов (Джини активности 0.62, α Криппендорфа 0.36, средняя точность
0.66). Собственные реализации MV, WMV (веса по контрольным и по согласию) и Dawid–Skene сверены
с crowd-kit. WMV по согласию — лучший «дешёвый» метод; Dawid–Skene выигрывает при большом
перекрытии и независимых ошибках (на реальном Duck 0.76 → 0.90) и проигрывает MV при малом числе
ответов на исполнителя (NetEaseCrowd).

**ДЗ 3.** PQ, OPQ, RVQ, AQ (beam search + МНК), TQ (DP на дереве + ILP для структуры), OTQ —
всё с нуля на numpy/scipy, корректность проверена против полного перебора. На случайных векторах
PQ ≈ TQ (0.50 при 64 битах), а AQ/RVQ переобучаются (0.83); на кластерах и эмбеддингах текстов
лучше аддитивные словари (RVQ 0.154 против PQ 0.206); на эмбеддингах слов — поворот + дерево
(OTQ 0.376 против PQ 0.426).
