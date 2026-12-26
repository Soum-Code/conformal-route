"""GPU stage: score every benchmark item with both models, one model at a time, and save the results."""

import argparse
import gc
import json
import platform
import random
import time
from pathlib import Path

import torch
import transformers
from huggingface_hub import model_info

from .data import load_items
from .scorer import PROMPT_ID, HFScorer

REVISIONS = {  # the published run; any other model uses its latest revision, which is recorded in meta.json
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "unsloth/Qwen2.5-14B-Instruct-bnb-4bit": "63af63299c76dc5f79e0b0801e11304f95760ec2",
}


def run_model(name, dtype, items, batch_size, latency_n):
    torch.cuda.reset_peak_memory_stats()
    scorer = HFScorer(name, revision=REVISIONS.get(name) or model_info(name).sha, dtype=dtype, device="cuda:0")
    order = sorted(range(len(items)), key=lambda i: len(items[i]["question"]) + sum(map(len, items[i]["options"])))
    results, start = [None] * len(items), time.perf_counter()
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        for i, r in zip(idx, scorer.score([items[i] for i in idx])):
            results[i] = r
        if s // batch_size % 50 == 0:
            print(f"{name}: {s + len(idx)}/{len(items)} in {time.perf_counter() - start:.0f}s", flush=True)
    batch_seconds = time.perf_counter() - start

    # One question at a time, as the router would send them. score() ends with a copy to CPU, so the GPU work is finished.
    latency = {}
    for ds in sorted({i["dataset"] for i in items}):
        test = [i for i in items if i["dataset"] == ds and i["split"] == "test"]
        sample = random.Random(0).sample(test, min(latency_n, len(test)))
        for i in sample[:5]:
            scorer.score([i])
        times = []
        for i in sample:
            t = time.perf_counter()
            scorer.score([i])
            times.append(time.perf_counter() - t)
        latency[ds] = {"mean_s": sum(times) / len(times), "p95_s": sorted(times)[int(0.95 * len(times))], "n": len(times)}

    info = {
        "name": name,
        "revision": scorer.revision,
        "precision": scorer.precision,
        "batch_seconds": batch_seconds,
        "peak_vram_gb": torch.cuda.max_memory_reserved() / 1e9,
        "latency": latency,
    }
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    return results, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--larger", default="unsloth/Qwen2.5-14B-Instruct-bnb-4bit")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--latency-n", type=int, default=100)
    ap.add_argument("--limit", type=int, help="items per dataset and split, for a smoke test")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    items = load_items()
    if args.limit:
        groups = {}
        for i in items:
            groups.setdefault((i["dataset"], i["split"]), []).append(i)
        items = [i for g in groups.values() for i in g[: args.limit]]
    print(f"{len(items)} items", flush=True)

    small, small_info = run_model(args.small, "float16", items, args.batch_size, args.latency_n)
    larger, larger_info = run_model(args.larger, "float16", items, args.batch_size, args.latency_n)

    with open(args.out / "scores.jsonl", "w", encoding="utf-8") as f:
        for item, s, l in zip(items, small, larger):
            row = {k: item[k] for k in ("id", "dataset", "split", "label")}
            f.write(json.dumps({**row, "small": s[0], "small_mass": s[1], "larger": l[0], "larger_mass": l[1]}) + "\n")
    meta = {
        "prompt_id": PROMPT_ID,
        "gpu": torch.cuda.get_device_name(0),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "small": small_info,
        "larger": larger_info,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
