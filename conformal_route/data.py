"""Benchmark loading and disjoint tune / calibration / test splits."""

import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

LETTERS = "ABCDE"
REVISIONS = {
    "GBaker/MedQA-USMLE-4-options": "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18",
    "ChilleD/StrategyQA": "705562638fe1d8ca6bb98c66fc8f94d45fda8c83",
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
}


def _item(dataset, source_id, question, options, label):
    return {"id": f"{dataset}-{source_id}", "dataset": dataset, "question": question, "options": options, "label": int(label)}


def drop_near_duplicates(candidates, protected=(), threshold=0.9):
    """Drop candidates whose question and options nearly match a protected item or an earlier candidate."""
    items = [*protected, *candidates]
    x = TfidfVectorizer().fit_transform(["\n".join([i["question"], *i["options"]]) for i in items])
    pairs = NearestNeighbors(metric="cosine", radius=1 - threshold).fit(x).radius_neighbors(x, return_distance=False)
    kept = set(range(len(protected)))
    for i in range(len(protected), len(items)):
        if not any(j in kept for j in pairs[i] if j < i):
            kept.add(i)
    return [items[i] for i in sorted(kept) if i >= len(protected)]


def _assign(items, sizes):
    """Label consecutive items with their split. A size of None takes everything left."""
    out, start = [], 0
    for split, size in sizes:
        chunk = items[start:] if size is None else items[start : start + size]
        if size is not None and len(chunk) < size:
            raise ValueError(f"only {len(chunk)} items left for {split}, need {size}")
        out += [{**i, "split": split} for i in chunk]
        start += len(chunk)
    return out


def load_items(seed=0):
    from datasets import load_dataset

    rng = random.Random(seed)

    def load(name, *config, split):
        return load_dataset(name, *config, split=split, revision=REVISIONS[name])

    def shuffled(items):
        rng.shuffle(items)
        return items

    def medqa(split):
        rows = load("GBaker/MedQA-USMLE-4-options", split=split)
        return [
            _item("medqa", f"{split}-{n}", r["question"], [r["options"][k] for k in "ABCD"], "ABCD".index(r["answer_idx"]))
            for n, r in enumerate(rows)
        ]

    def strategyqa(split):
        rows = load("ChilleD/StrategyQA", split=split)
        return [_item("strategyqa", r["qid"], r["question"], ["Yes", "No"], not r["answer"]) for r in rows]

    out = []

    test = medqa("test")
    # 4,000 random train questions leave ample room for the 2,500 needed after de-duplication.
    train = drop_near_duplicates(shuffled(medqa("train"))[:4000], test)
    out += _assign(train, [("tune", 500), ("calibration", 2000)]) + _assign(test, [("test", None)])

    test = strategyqa("test")
    train = drop_near_duplicates(shuffled(strategyqa("train")), test)
    out += _assign(train, [("tune", 300), ("calibration", None)]) + _assign(test, [("test", None)])

    rows = load("cais/mmlu", "all", split="test")
    mmlu = [_item("mmlu", n, r["question"], r["choices"], r["answer"]) for n, r in enumerate(rows)]
    mmlu = drop_near_duplicates(shuffled(mmlu)[:7000])
    out += _assign(mmlu, [("tune", 500), ("calibration", 2000), ("test", 1500)])
    return out
