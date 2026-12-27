import json
import math
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from conformal_route import api
from conformal_route.api import MockLarger, OpenAICompatibleLarger, create_app
from conformal_route.scorer import PROMPT_ID, build_prompt

CONFIG = {
    "dataset": "medqa", "alpha": 0.02, "threshold": 0.8, "temperature": 0.5, "coverage_alpha": 0.1, "set_quantile": 0.7, "n_calibration": 2000,
    "n_options": 4, "prompt_id": PROMPT_ID, "calibration_id": "abc",
    "small": {"name": "small", "revision": "r1", "precision": "bfloat16", "device": "cuda"}, "larger": {"name": "big", "revision": "r2", "precision": "4bit"},
}
BODY = {"question": "Which vitamin prevents scurvy?", "options": {"A": "A", "B": "B12", "C": "C", "D": "D"}}


class FakeScorer:
    name, revision, precision, device = "small", "r1", "bfloat16", "cuda:0"

    def __init__(self, logits):
        self.logits = logits

    def score(self, items):
        if self.logits is None:
            raise ValueError("non-finite logits")
        return [(self.logits, 1.0)]


def larger_replying(reply, status=200):
    big = OpenAICompatibleLarger("http://test/v1", "big")
    handler = lambda request: httpx.Response(status, json={"choices": [{"message": {"content": reply}}]})
    big.client = httpx.Client(base_url="http://test/v1/", transport=httpx.MockTransport(handler))
    return big


def client(tmp_path, logits, larger=None, config=CONFIG):
    return TestClient(create_app(config, FakeScorer(logits), larger or larger_replying("B"), tmp_path / "log.jsonl"))


def log_lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]


def test_confident_question_stays_local_and_is_logged_without_its_text(tmp_path):
    r = client(tmp_path, [0, 0, 1.5, 0]).post("/route", json=BODY).json()
    assert (r["route"], r["answer"], r["answered_by"], r["prediction_set"]) == ("local", "C", "small", ["C"])
    assert r["confidence"] == pytest.approx(math.exp(3) / (math.exp(3) + 3))  # logits / 0.5; without the temperature this would escalate
    assert r["guarantee"]["conditions_met"]
    (line,) = log_lines(tmp_path)
    assert line["request_id"] == r["request_id"] and line["route"] == "local" and line["prediction_set"] == ["C"]
    assert "scurvy" not in json.dumps(line)


def test_small_model_failure_is_a_logged_500(tmp_path):
    assert client(tmp_path, None).post("/route", json=BODY).status_code == 500  # FakeScorer(None) raises
    assert log_lines(tmp_path)[0]["error"] == "ValueError"


@pytest.mark.parametrize("gpu, expected, met", [(True, ("cuda:0", "float16"), True), (False, ("cpu", "bfloat16"), False)])
def test_service_uses_the_calibrated_device_when_it_can(tmp_path, monkeypatch, gpu, expected, met):
    asked = []

    def scorer(name, revision, dtype, device):
        asked.append((device, dtype))
        s = FakeScorer([0, 0, 5, 0])
        s.device, s.precision = device, dtype
        return s

    (tmp_path / "config.json").write_text(json.dumps({**CONFIG, "small": {**CONFIG["small"], "precision": "float16"}}))
    for k, v in {"ROUTER_CONFIG": tmp_path / "config.json", "ROUTER_LOG": tmp_path / "log.jsonl", "LARGER_BASE_URL": "http://test/v1", "LARGER_MODEL": "big"}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.delenv("SMALL_DTYPE", raising=False)
    monkeypatch.setattr("torch.cuda.is_available", lambda: gpu)
    monkeypatch.setattr(api, "HFScorer", scorer)
    r = TestClient(api.app_from_env()).post("/route", json=BODY).json()
    assert asked == [expected] and r["guarantee"]["conditions_met"] == met


def test_uncertain_question_escalates(tmp_path):
    r = client(tmp_path, [0, 0, 1, 0]).post("/route", json=BODY).json()
    assert (r["route"], r["answer"], r["answered_by"]) == ("escalate", "B", "big")


def test_mock_gives_no_answer_and_voids_the_guarantee(tmp_path):
    r = client(tmp_path, [0, 0, 1, 0], MockLarger()).post("/route", json=BODY).json()
    assert r["answer"] is None and r["answered_by"] == "mock"
    assert not r["guarantee"]["conditions_met"] and "mock" in r["guarantee"]["unmet"][0]


@pytest.mark.parametrize("reply", ["B", "**B**", "B. Because", "(B)", "B) x", "B\n", "B\n\nBecause"])
def test_larger_model_reply_formats(reply):
    assert larger_replying(reply).answer("q", BODY["options"]) == "B"


@pytest.mark.parametrize("reply", ["C. difficile", "c. diff", "C-reactive protein", "A, B and C"])
def test_option_text_is_not_read_as_a_letter(reply):
    with pytest.raises(ValueError):
        larger_replying(reply).answer("q", {"A": "Rotavirus", "B": "C. difficile", "C": "E. coli", "D": "Giardia"})


def test_shipped_config_matches_the_prompt():
    assert json.loads((Path(__file__).parents[1] / "router_config.json").read_text())["prompt_id"] == PROMPT_ID
    assert build_prompt("Q?", ["x", "y"]).endswith("Q?\n\nA. x\nB. y\n\nAnswer:")


@pytest.mark.parametrize("change, unmet", [
    ({"device": "cpu"}, "the small model runs on cpu but was calibrated on cuda"),
    ({"precision": "float32"}, "the small model runs in float32 but was calibrated in bfloat16"),
    ({"revision": "r9"}, "the small model differs from the calibrated one"),
])
def test_serving_differently_from_calibration_voids_the_guarantee(tmp_path, change, unmet):
    scorer = FakeScorer([0, 0, 5, 0])
    vars(scorer).update(change)
    r = TestClient(create_app(CONFIG, scorer, larger_replying("B"), tmp_path / "log.jsonl")).post("/route", json=BODY).json()
    assert r["guarantee"]["unmet"] == [unmet]


@pytest.mark.parametrize("larger", [larger_replying("B", 500), larger_replying("I am not sure"), larger_replying("A patient like this"), larger_replying("E")])
def test_larger_model_failure_is_a_logged_502(tmp_path, larger):
    assert client(tmp_path, [0, 0, 1, 0], larger).post("/route", json=BODY).status_code == 502
    assert log_lines(tmp_path)[0]["error"]


@pytest.mark.parametrize("change", [
    {"question": "  "}, {"question": "x" * 8001}, {"options": {"A": "only one"}}, {"options": {"A": "x", "B": "y"}},
    {"options": {"B": "x", "A": "y", "C": "z", "D": "w"}}, {"options": {"A": "", "B": "y", "C": "z", "D": "w"}}, {"extra": 1},
])
def test_bad_requests_are_rejected(tmp_path, change):
    assert client(tmp_path, [0, 0, 5, 0]).post("/route", json={**BODY, **change}).status_code == 422


@pytest.mark.parametrize("body", [json.dumps({**BODY, "question": "bad \ud800"}), json.dumps({**BODY, "extra": float("nan")})])
def test_input_that_cannot_be_echoed_is_still_a_422(tmp_path, body):
    assert client(tmp_path, [0, 0, 5, 0]).post("/route", content=body).status_code == 422


def test_refuses_to_start_when_the_prompt_changed(tmp_path):
    with pytest.raises(ValueError, match="calibrate again"):
        client(tmp_path, [0, 0, 5, 0], config={**CONFIG, "prompt_id": "old"})
