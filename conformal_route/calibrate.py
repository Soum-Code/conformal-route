"""Turn labelled scores into a router config, or refuse when the target cannot be met.

    python -m conformal_route.calibrate --scores results/scores.jsonl --meta results/meta.json --dataset medqa --alpha 0.02
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .conformal import ESCALATE_ALL, conformal_quantile, fit_temperature, regret_threshold, softmax


def load_scores(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Split:
    """Arrays for one dataset split."""

    def __init__(self, rows, temperature=1.0):
        if not rows:
            raise ValueError("no rows for this dataset and split")
        self.logits = np.array([r["small"] for r in rows])
        self.label = np.array([r["label"] for r in rows])
        self.larger_right = np.array([np.argmax(r["larger"]) for r in rows]) == self.label
        self.probs = softmax(self.logits, temperature)
        self.confidence = self.probs.max(1)
        self.small_right = self.probs.argmax(1) == self.label
        self.regret = ~self.small_right & self.larger_right
        self.true_score = 1 - self.probs[np.arange(len(rows)), self.label]


def splits(rows, dataset, temperature=None):
    """Return (temperature, tune, calibration, test). The temperature is fitted on tune unless given."""
    part = {s: [r for r in rows if r["dataset"] == dataset and r["split"] == s] for s in ("tune", "calibration", "test")}
    if temperature is None:
        tune = Split(part["tune"])
        temperature = fit_temperature(tune.logits, tune.label)
    return temperature, *(Split(part[s], temperature) if part[s] else None for s in ("tune", "calibration", "test"))


def make_config(rows, meta, dataset, alpha, coverage_alpha=0.1):
    temperature, _, cal, _ = splits(rows, dataset)
    if cal is None:
        raise ValueError(f"no calibration rows for {dataset}")
    threshold = regret_threshold(cal.confidence, cal.regret, alpha)
    if threshold >= cal.confidence.max():
        raise ValueError(f"alpha={alpha} would keep nothing local on {dataset} with {len(cal.label)} calibration items; not writing a config")
    config = {
        "dataset": dataset,
        "alpha": alpha,
        "threshold": threshold,
        "temperature": temperature,
        "coverage_alpha": coverage_alpha,
        "set_quantile": conformal_quantile(cal.true_score, coverage_alpha),
        "n_calibration": len(cal.label),
        "n_options": cal.logits.shape[1],
        "calibration_local_share": float((cal.confidence > threshold).mean()),
        "prompt_id": meta["prompt_id"],
        "small": {**{k: meta["small"][k] for k in ("name", "revision", "precision")}, "device": "cuda"},  # score.py needs a GPU
        "larger": {k: meta["larger"][k] for k in ("name", "revision", "precision")},
    }
    config["calibration_id"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    return config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=Path("results/scores.jsonl"))
    ap.add_argument("--meta", type=Path, default=Path("results/meta.json"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--alpha", type=float, default=0.02, help="target accuracy loss against the larger model, averaged over calibrations")
    ap.add_argument("--out", type=Path, default=Path("router_config.json"))
    args = ap.parse_args()
    if not 0 < args.alpha < 1:
        ap.error("alpha must be between 0 and 1")
    try:
        config = make_config(load_scores(args.scores), json.loads(args.meta.read_text()), args.dataset, args.alpha)
    except ValueError as e:
        raise SystemExit(f"refused: {e}")
    args.out.write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
