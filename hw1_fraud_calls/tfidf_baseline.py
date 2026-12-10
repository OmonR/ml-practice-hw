"""Бейзлайн без нейросетей: TF-IDF (1–2-граммы) + логистическая регрессия.

Нужен как ориентир «сколько информации в первых 8 репликах / 128 токенах» — на тех же
подвыборках, что и трансформеры в run_experiments.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

from fraudcalls.data import format_turns, load_icfd, stratified_resplit
from fraudcalls.metrics import classification_metrics
from run_experiments import labels_of, stratified_subsample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/hw1"))
    parser.add_argument(
        "--output", type=Path, default=Path("hw1_fraud_calls/results/tfidf_baseline.csv")
    )
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--n-test", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    splits = stratified_resplit(load_icfd(args.data_dir / "icfd-31k"), seed=args.seed)
    train = stratified_subsample(splits["train"], args.n_train, rng)
    rng = np.random.default_rng(args.seed)  # та же подвыборка test, что в run_experiments
    stratified_subsample(splits["train"], args.n_train, rng)
    stratified_subsample(splits["validation"], 600, rng)
    test = stratified_subsample(splits["test"], args.n_test, rng)
    tokenizer = AutoTokenizer.from_pretrained(args.data_dir / "electra-small")

    def texts(conversations, max_turns, max_tokens):
        """Тот же префикс, что видит трансформер: первые max_turns реплик и max_tokens токенов."""
        result = []
        for conv in conversations:
            ids = tokenizer(
                format_turns(conv.turns, max_turns), truncation=True, max_length=max_tokens
            )["input_ids"]
            result.append(tokenizer.decode(ids, skip_special_tokens=True))
        return result

    rows = []
    for max_turns, max_tokens in [(2, 128), (4, 128), (8, 128), (8, 512), (None, 512)]:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_train = vectorizer.fit_transform(texts(train, max_turns, max_tokens))
        model = LogisticRegression(max_iter=3000, C=5.0).fit(X_train, labels_of(train))
        proba = model.predict_proba(vectorizer.transform(texts(test, max_turns, max_tokens)))
        rows.append(
            {
                "max_turns": max_turns or "all",
                "max_tokens": max_tokens,
                **classification_metrics(labels_of(test), proba),
            }
        )
        print(rows[-1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
