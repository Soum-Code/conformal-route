import json
import runpy
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conformal_route.benchmark import evaluate, markdown, plot, shift
from conformal_route.calibrate import make_config
from conformal_route.data import _assign, drop_near_duplicates
from conformal_route.scorer import PROMPT_ID

META = {
    "prompt_id": PROMPT_ID,
    "small": {"name": "small", "revision": "r1", "precision": "bfloat16", "latency": {d: {"mean_s": 0.1, "p95_s": 0.2} for d in ("medqa", "mmlu")}},
    "larger": {"name": "larger", "revision": "r2", "precision": "4bit", "latency": {d: {"mean_s": 1.0, "p95_s": 1.5} for d in ("medqa", "mmlu")}},
}


def fake_rows(dataset, seed, small_signal=1.5):
    rng, rows = np.random.default_rng(seed), []
    for split, n in (("tune", 300), ("calibration", 800), ("test", 600)):
        for i in range(n):
            label = int(rng.integers(4))
            small, larger = rng.normal(size=4), rng.normal(size=4)
            small[label] += small_signal
            larger[label] += 3
            rows.append({"id": f"{dataset}-{split}-{i}", "dataset": dataset, "split": split, "label": label, "small": list(small), "larger": list(larger)})
    return rows


def test_benchmark_numbers_are_consistent(tmp_path):
    rows = fake_rows("medqa", 0) + fake_rows("mmlu", 1, small_signal=2.5)
    r = evaluate(rows, META, "medqa")
    ends = r["frontier"][0], r["frontier"][-1]
    assert (ends[0]["local_share"], ends[1]["local_share"]) == (0, 1)
    assert ends[0]["accuracy"] == pytest.approx(r["larger_accuracy"])
    assert ends[1]["accuracy"] == pytest.approx(r["small_accuracy"])
    for a, p in r["regret_router"].items():
        assert p["accuracy_vs_all_larger"] >= -p["regret"] - 1e-9
        assert r["resplits"]["regret"][a]["mean"] <= float(a) + 0.002
    for a, p in r["singleton_router"].items():
        assert p["local_and_wrong"] <= 1 - r["coverage"][a]["test_coverage"] + 1e-9
        assert r["resplits"]["coverage"][a]["mean"] == pytest.approx(1 - float(a), abs=0.005)
    assert ends[0]["gpu_seconds_per_question"] == pytest.approx(1.1)  # escalating everything pays for both models
    res = {"meta": META, "datasets": {"medqa": r}, "shift": [shift(rows, "medqa", "mmlu")]}
    json.dumps(res)
    assert "Regret control, alpha=0.02" in markdown(res)
    assert "| All local | 100.0%" in markdown(res) and markdown(res).count("| 100 ms | -90% | yes |") == 1  # cheapest policy
    plot(res, tmp_path / "p.png")


def test_calibrate_writes_config_or_refuses():
    config = make_config(fake_rows("medqa", 0), META, "medqa", 0.05)
    changed_test = [{**r, "small": r["small"][::-1]} if r["split"] == "test" else r for r in fake_rows("medqa", 0)]
    assert make_config(changed_test, META, "medqa", 0.05) == config  # nothing is fitted on test
    assert config["n_options"] == 4 and config["n_calibration"] == 800 and 0 < config["calibration_local_share"] < 1
    with pytest.raises(ValueError, match="nothing local"):
        make_config(fake_rows("medqa", 0), META, "medqa", 0.001)  # needs at least 999 calibration questions
    with pytest.raises(ValueError, match="no calibration rows"):
        make_config([r for r in fake_rows("medqa", 0) if r["split"] != "calibration"], META, "medqa", 0.05)


def test_near_duplicates_are_dropped_and_splits_are_disjoint():
    item = lambda i, q: {"id": i, "question": q, "options": ["Yes", "No"]}
    test = [item("t", "A 45 year old man presents with crushing chest pain and sweating")]
    pool = [item("dup", "A 45 year old man presents with crushing chest pain and sweating."), item("a", "Which enzyme is deficient in gout"),
            item("a2", "Which enzyme is deficient in gout?"), item("b", "What is the treatment for scurvy")]
    kept = drop_near_duplicates(pool, test)
    assert [i["id"] for i in kept] == ["a", "b"]
    assert [i["split"] for i in _assign(kept, [("tune", 1), ("calibration", None)])] == ["tune", "calibration"]
    with pytest.raises(ValueError):
        _assign(kept, [("tune", 3)])


@pytest.mark.parametrize("code, output, fails", [
    (0, "Kernel push error: weekly GPU quota reached", True), (1, "401 Unauthorized", True), (0, "Kernel version 1 successfully pushed.", False),
])
def test_refused_kaggle_job_is_a_failure(monkeypatch, capsys, code, output, fails):
    monkeypatch.setattr("sys.argv", ["gpu_job.py", "--user", "someone"])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, code, stdout=output))
    run = lambda: runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "gpu_job.py"), run_name="__main__")
    if fails:
        with pytest.raises(SystemExit):
            run()
    else:
        run()
    assert output in capsys.readouterr().out
