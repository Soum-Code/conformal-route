"""Evaluate the router from saved scores. Runs on CPU in seconds.

    python -m conformal_route.benchmark --results results
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import betabinom, binomtest

from .calibrate import load_scores, splits
from .conformal import conformal_quantile, prediction_sets, regret_threshold, selective_threshold, softmax

COVERAGE_ALPHAS = (0.05, 0.10)
REGRET_ALPHAS = (0.01, 0.02, 0.05, 0.10)
RISKS, DELTA = (0.05, 0.10, 0.20), 0.10
RESPLITS = 1000


def ci(k, n):
    r = binomtest(int(k), int(n)).proportion_ci(0.95)
    return [r.low, r.high]


def cost(meta, dataset, share):
    """GPU seconds per question. Every question pays for the small model; escalated ones also pay for the larger."""
    s, l = (meta[m]["latency"][dataset]["mean_s"] for m in ("small", "larger"))
    return s + (1 - share) * l


def policy(test, local, meta, dataset):
    """Metrics for one local / escalate decision vector on the test split."""
    n, share = len(local), float(local.mean())
    right = np.where(local, test.small_right, test.larger_right)
    diff = right.astype(float) - test.larger_right
    c, all_larger = cost(meta, dataset, share), meta["larger"]["latency"][dataset]["mean_s"]
    n_local = int(local.sum())
    return {
        "local_share": share,
        "accuracy": float(right.mean()),
        "accuracy_vs_all_larger": float(diff.mean()),
        "accuracy_vs_all_larger_se": float(diff.std(ddof=1) / np.sqrt(n)),
        "regret": float((local & test.regret).mean()),
        "regret_ci95": ci((local & test.regret).sum(), n),
        "local_and_wrong": float((local & ~test.small_right).mean()),
        "error_among_local": float((~test.small_right[local]).mean()) if n_local else None,
        "random_routing_accuracy": float(share * test.small_right.mean() + (1 - share) * test.larger_right.mean()),
        "gpu_seconds_per_question": c,
        "cost_vs_all_larger": c / all_larger - 1,
    }


def resplit(cal, test, seed=0):
    """Pool calibration and test, split at random many times, and check that the guarantees hold on average."""
    rng = np.random.default_rng(seed)
    cat = lambda name: np.concatenate([getattr(cal, name), getattr(test, name)])
    score, conf, regret = cat("true_score"), cat("confidence"), cat("regret")
    n = len(cal.label)
    cover = {a: [] for a in COVERAGE_ALPHAS}
    reg = {a: [] for a in REGRET_ALPHAS}
    for _ in range(RESPLITS):
        p = rng.permutation(len(score))
        c, t = p[:n], p[n:]
        for a in COVERAGE_ALPHAS:
            cover[a].append((score[t] <= conformal_quantile(score[c], a)).mean())
        for a in REGRET_ALPHAS:
            reg[a].append(((conf[t] > regret_threshold(conf[c], regret[c], a)) & regret[t]).mean())
    out = {"n_resplits": RESPLITS, "coverage": {}, "regret": {}}
    for a, v in cover.items():
        out["coverage"][str(a)] = {
            "target": 1 - a, "mean": float(np.mean(v)), "sd": float(np.std(v)), "share_of_splits_below_target": float(np.mean(np.array(v) < 1 - a)),
        }
    for a, v in reg.items():
        out["regret"][str(a)] = {
            "target": a, "mean": float(np.mean(v)), "sd": float(np.std(v)),
            "share_of_splits_above_target": float(np.mean(np.array(v) > a)), "p95": float(np.quantile(v, 0.95)),
        }
    return out


def evaluate(rows, meta, dataset):
    temperature, tune, cal, test = splits(rows, dataset)
    n_cal, n_test = len(cal.label), len(test.label)
    out = {
        "n": {"tune": len(tune.label), "calibration": n_cal, "test": n_test},
        "temperature": temperature,
        "small_accuracy": float(test.small_right.mean()),
        "larger_accuracy": float(test.larger_right.mean()),
        "break_even_local_share": meta["small"]["latency"][dataset]["mean_s"] / meta["larger"]["latency"][dataset]["mean_s"],
        "coverage": {},
        "singleton_router": {},
        "regret_router": {},
        "naive_threshold": {},
        "selective_router": {},
    }
    raw_confidence = softmax(test.logits).max(1)
    for a in COVERAGE_ALPHAS:
        q = conformal_quantile(cal.true_score, a)
        sets = prediction_sets(test.probs, q)
        covered = int((test.true_score <= q).sum())
        k = int(np.ceil((n_cal + 1) * (1 - a) - 1e-9))
        band = betabinom(n_test, k, n_cal + 1 - k).ppf([0.025, 0.975]) / n_test
        out["coverage"][str(a)] = {
            "target": 1 - a,
            "test_coverage": covered / n_test,
            "expected_95pct_range": band.tolist(),
            "inside_range": bool(band[0] <= covered / n_test <= band[1]),
            "mean_set_size": float(sets.sum(1).mean()),
            "empty_sets": float((sets.sum(1) == 0).mean()),
        }
        singleton = sets.sum(1) == 1
        most_confident = np.zeros(n_test, bool)
        most_confident[np.argsort(-test.confidence, kind="stable")[: singleton.sum()]] = True
        out["singleton_router"][str(a)] = {
            **policy(test, singleton, meta, dataset),
            "threshold_accuracy_at_same_share": policy(test, most_confident, meta, dataset)["accuracy"],
        }
    for a in REGRET_ALPHAS:
        lam = regret_threshold(cal.confidence, cal.regret, a)
        out["regret_router"][str(a)] = {"threshold": lam, **policy(test, test.confidence > lam, meta, dataset)}
        out["naive_threshold"][str(a)] = policy(test, raw_confidence >= 1 - a, meta, dataset)
    grid = np.unique(np.quantile(tune.confidence, np.linspace(0, 0.95, 20)))
    for r in RISKS:
        lam = selective_threshold(cal.confidence, ~cal.small_right, r, DELTA, grid)
        out["selective_router"][str(r)] = {"threshold": lam, "delta": DELTA, **policy(test, test.confidence > lam, meta, dataset)}
    out["resplits"] = resplit(cal, test)
    # Exploratory: uses test data to draw the whole curve. No threshold is selected from it.
    order = np.sort(test.confidence)[::-1]
    out["frontier"] = [
        {k: p[k] for k in ("local_share", "accuracy", "random_routing_accuracy", "gpu_seconds_per_question")}
        for p in (policy(test, test.confidence > lam, meta, dataset) for lam in [1.0, *order[:: max(1, n_test // 50)], -1.0])
    ]
    return out


def shift(rows, source, target):
    """Calibrate on one dataset and test on another. The guarantee is not expected to hold."""
    temperature, _, cal, _ = splits(rows, source)
    _, _, _, test = splits(rows, target, temperature)
    out = {"calibrated_on": source, "tested_on": target, "coverage": {}, "regret": {}}
    for a in COVERAGE_ALPHAS:
        out["coverage"][str(a)] = {"target": 1 - a, "test_coverage": float((test.true_score <= conformal_quantile(cal.true_score, a)).mean())}
    for a in REGRET_ALPHAS:
        local = test.confidence > regret_threshold(cal.confidence, cal.regret, a)
        out["regret"][str(a)] = {
            "target": a,
            "test_regret": float((local & test.regret).mean()),
            "test_regret_ci95": ci((local & test.regret).sum(), len(local)),
            "local_share_on_source_calibration": float((cal.confidence > regret_threshold(cal.confidence, cal.regret, a)).mean()),
            "local_share_on_target": float(local.mean()),
        }
    return out


def markdown(res):
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"
    lines = []
    for ds, r in res["datasets"].items():
        small, larger = (res["meta"][m]["latency"][ds] for m in ("small", "larger"))
        # name, kept local, accuracy, change, regret, error among local, GPU seconds per question
        table = [
            ("All local", 1.0, r["small_accuracy"], r["small_accuracy"] - r["larger_accuracy"], None, 1 - r["small_accuracy"], small["mean_s"]),
            ("All larger", 0.0, r["larger_accuracy"], 0.0, 0.0, None, larger["mean_s"]),
        ]
        for key, label in (
            ("regret_router", "Regret control, alpha={}"), ("singleton_router", "Singleton set, alpha={}"),
            ("selective_router", "Local error <= {}"), ("naive_threshold", "Uncalibrated, p >= 1-{}"),
        ):
            table += [
                (label.format(a), p["local_share"], p["accuracy"], p["accuracy_vs_all_larger"], p["regret"], p["error_among_local"], p["gpu_seconds_per_question"])
                for a, p in r[key].items()
            ]
        lines += [
            f"### {ds}", "",
            f"{r['n']['calibration']} calibration and {r['n']['test']} test questions. Break-even local share: {pct(r['break_even_local_share'])}. "
            f"Latency on the T4, one question at a time: small model {1000 * small['mean_s']:.0f} ms on average ({1000 * small['p95_s']:.0f} ms at p95), "
            f"larger model {1000 * larger['mean_s']:.0f} ms ({1000 * larger['p95_s']:.0f} ms).", "",
            "| Policy | Kept local | Accuracy | Change vs all-larger | Regret | Error among local | GPU time per question | GPU time vs all-larger | On Pareto frontier |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for name, share, acc, change, regret, error, seconds in table:
            beaten = any(a >= acc and s <= seconds and (a > acc or s < seconds) for _, _, a, _, _, _, s in table)
            lines.append(
                f"| {name} | {pct(share)} | {pct(acc)} | {100 * change:+.1f} pts | {pct(regret)} | {pct(error)} | {1000 * seconds:.0f} ms "
                f"| {100 * (seconds / larger['mean_s'] - 1):+.0f}% | {'' if beaten else 'yes'} |"
            )
        lines += ["", "| Coverage target | Test coverage | Expected 95% range | Mean over resplits | Mean set size |", "|---:|---:|---:|---:|---:|"]
        for a, c in r["coverage"].items():
            lo, hi = c["expected_95pct_range"]
            lines.append(f"| {pct(c['target'])} | {pct(c['test_coverage'])} | {pct(lo)} to {pct(hi)} | {100 * r['resplits']['coverage'][a]['mean']:.2f}% | {c['mean_set_size']:.2f} |")
        lines += ["", "| Regret target | Mean over resplits | Resplits above target | 95th percentile |", "|---:|---:|---:|---:|"]
        for v in r["resplits"]["regret"].values():
            lines.append(f"| {pct(v['target'])} | {100 * v['mean']:.2f}% | {pct(v['share_of_splits_above_target'])} | {pct(v['p95'])} |")
        lines += ["", "| Singleton rule | Accuracy | Plain threshold at the same local share |", "|---|---:|---:|"]
        for a, p in r["singleton_router"].items():
            lines.append(f"| alpha={a} | {100 * p['accuracy']:.2f}% | {100 * p['threshold_accuracy_at_same_share']:.2f}% |")
        lines.append("")
    lines += ["### Shift: calibrated on one dataset, tested on another", "", "| Calibrated on | Tested on | Quantity | Target | Measured |", "|---|---|---|---:|---:|"]
    for s in res["shift"]:
        for v in s["coverage"].values():
            lines.append(f"| {s['calibrated_on']} | {s['tested_on']} | coverage | at least {pct(v['target'])} | {pct(v['test_coverage'])} |")
        for v in s["regret"].values():
            lines.append(f"| {s['calibrated_on']} | {s['tested_on']} | regret | at most {pct(v['target'])} | {pct(v['test_regret'])} |")
    return "\n".join(lines) + "\n"


def plot(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(res["datasets"]), figsize=(5 * len(res["datasets"]), 4.2), squeeze=False)
    for ax, (ds, r) in zip(axes[0], res["datasets"].items()):
        f = r["frontier"]
        point = lambda ps: ([1000 * p["gpu_seconds_per_question"] for p in ps], [100 * p["accuracy"] for p in ps])
        ax.plot(point(f)[0], [100 * p["random_routing_accuracy"] for p in f], "--", color="#8a8a8a", label="Random routing")
        ax.plot(*point(f), color="#2a6fbb", label="Confidence threshold (all values)")
        ax.scatter(*point(r["regret_router"].values()), color="#c8501e", zorder=3, label="Regret control")
        for a, p in r["regret_router"].items():
            ax.annotate(f"α={a}", (1000 * p["gpu_seconds_per_question"], 100 * p["accuracy"]), textcoords="offset points", xytext=(4, -12), fontsize=8)
        baseline = [1000 * res["meta"][m]["latency"][ds]["mean_s"] for m in ("small", "larger")]
        ax.scatter(baseline, [100 * r["small_accuracy"], 100 * r["larger_accuracy"]], marker="s", color="#222222", zorder=3, label="All local / all larger")
        ax.set(title=ds, xlabel="GPU time per question (ms)", ylabel="Accuracy (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.5, 0.005, "The blue curve is drawn from test data and no threshold was chosen from it.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    rows = load_scores(args.results / "scores.jsonl")
    meta = json.loads((args.results / "meta.json").read_text())
    names = sorted({r["dataset"] for r in rows})
    res = {"meta": meta, "datasets": {d: evaluate(rows, meta, d) for d in names}, "shift": []}
    if {"medqa", "mmlu"} <= set(names):
        res["shift"] = [shift(rows, "medqa", "mmlu"), shift(rows, "mmlu", "medqa")]
    (args.results / "benchmark.json").write_text(json.dumps(res, indent=2))
    (args.results / "benchmark.md").write_text(markdown(res), encoding="utf-8")
    plot(res, args.results / "pareto.png")
    print(markdown(res))


if __name__ == "__main__":
    main()
