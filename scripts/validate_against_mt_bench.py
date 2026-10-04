"""Validate this project's own agreement/kappa code against real, external human-vs-judge data.

Zero cost, zero API calls: downloads lmsys/mt_bench_human_judgments (Hugging Face,
CC-BY-4.0, no auth needed) and runs it through the same evaluate_auditor_performance()
this project already uses for judge-vs-gold and auditor-vs-gold checks elsewhere.
Nothing about agreement.py or meta_audit.py is changed or special-cased for this
script; it's the production code, pointed at a real dataset instead of the
synthetic one in data/sample_dataset.jsonl.

Two checks, both real:

1. GPT-4-as-judge vs. real human votes, on the same pairwise model comparisons
   (MT-Bench's "gpt4_pair" split vs. its "human" split).
2. Human (paper author) vs. human (hired expert) on the comparisons both rated,
   as a human-vs-human baseline for how much agreement to expect even between
   two people, not just between a person and a model.

Reference point, not a target this script tries to force-match: Zheng et al.,
"Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (arXiv:2306.05685),
Table 5, reports (non-tie votes only) GPT-4-vs-human agreement 85% and
human-vs-human agreement 81%. This script recomputes its own numbers
independently, from the raw released votes, with this project's own kappa
implementation. It is not guaranteed to land on the paper's exact subsetting
decisions; the printed output reports what was actually computed, including
sample sizes, so the comparison is checkable rather than asserted.

Needs: pandas and pyarrow, which are not core dependencies of this package
(the library itself never touches a dataframe). Install with:
    pip install pandas pyarrow

Run from repo root:
    python scripts/validate_against_mt_bench.py
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

from llm_audit.audit.meta_audit import evaluate_auditor_performance

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "mt_bench"
PARQUET_URLS = {
    "human": "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/refs%2Fconvert%2Fparquet/default/human/0000.parquet",
    "gpt4_pair": "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/refs%2Fconvert%2Fparquet/default/gpt4_pair/0000.parquet",
}
TIE_LABELS = {"tie", "tie (inconsistent)"}


def _download(split: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{split}.parquet"
    if not path.exists():
        print(f"downloading {split} split...")
        urllib.request.urlretrieve(PARQUET_URLS[split], path)
    return path


def _key(row) -> str:
    return f"{row.question_id}|{row.model_a}|{row.model_b}|{row.turn}"


def gpt4_vs_human(human: pd.DataFrame, gpt4: pd.DataFrame, exclude_ties: bool) -> dict:
    """Per-vote comparison: every individual human vote against the GPT-4 vote
    for that same (question, model_a, model_b, turn) comparison, where both exist.
    """
    gpt4_by_key = gpt4.assign(key=gpt4.apply(_key, axis=1)).set_index("key").winner

    gpt4_labels, human_labels = {}, {}
    for row in human.itertuples(index=False):
        key = f"{row.question_id}|{row.model_a}|{row.model_b}|{row.turn}"
        if key not in gpt4_by_key.index:
            continue
        gpt4_label = gpt4_by_key.loc[key]
        human_label = row.winner
        if exclude_ties and (human_label in TIE_LABELS or gpt4_label in TIE_LABELS):
            continue
        item_id = f"{key}|{row.judge}"
        gpt4_labels[item_id] = gpt4_label
        human_labels[item_id] = human_label

    return evaluate_auditor_performance(gpt4_labels, human_labels)


def author_vs_expert(human: pd.DataFrame, exclude_ties: bool) -> dict:
    """Per-comparison: on comparisons rated by both a paper author and a hired
    expert, how much do the two human pools agree with each other."""
    pooled = human.assign(key=human.apply(_key, axis=1), pool=human.judge.str.split("_").str[0])
    if exclude_ties:
        pooled = pooled[~pooled.winner.isin(TIE_LABELS)]

    authors = pooled[pooled.pool == "author"].drop_duplicates("key").set_index("key").winner
    experts = pooled[pooled.pool == "expert"].drop_duplicates("key").set_index("key").winner
    shared = authors.index.intersection(experts.index)

    author_labels = {k: authors.loc[k] for k in shared}
    expert_labels = {k: experts.loc[k] for k in shared}
    return evaluate_auditor_performance(expert_labels, author_labels)


def main():
    human = pd.read_parquet(_download("human"), columns=["question_id", "model_a", "model_b", "winner", "judge", "turn"])
    gpt4 = pd.read_parquet(_download("gpt4_pair"), columns=["question_id", "model_a", "model_b", "winner", "judge", "turn"])

    results = {
        "gpt4_vs_human_all_votes": gpt4_vs_human(human, gpt4, exclude_ties=False),
        "gpt4_vs_human_excluding_ties": gpt4_vs_human(human, gpt4, exclude_ties=True),
        "author_vs_expert_all_votes": author_vs_expert(human, exclude_ties=False),
        "author_vs_expert_excluding_ties": author_vs_expert(human, exclude_ties=True),
        "reference_paper": {
            "citation": "Zheng et al. 2023, arXiv:2306.05685, Table 5 (non-tie votes)",
            "gpt4_vs_human_reported": 0.85,
            "human_vs_human_reported": 0.81,
        },
    }

    for name, result in results.items():
        if name == "reference_paper":
            continue
        print(f"\n{name}")
        print(f"  n_items:           {result['n_items']}")
        print(f"  percent_agreement: {result['percent_agreement']}")
        print(f"  cohens_kappa:      {result['cohens_kappa']} ({result['kappa_interpretation']})")

    print(f"\nreference (not force-matched): {results['reference_paper']}")

    out_path = Path(__file__).resolve().parent / "mt_bench_validation_results.json"
    for result in results.values():
        result.pop("disagreements", None)  # per-item detail not needed in the saved summary
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
