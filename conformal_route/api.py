"""Routing service.

    $env:ROUTER_CONFIG = "router_config.json"
    uvicorn --factory conformal_route.api:app_from_env

LARGER_BASE_URL and LARGER_MODEL point escalations at any OpenAI-compatible server, such as Ollama. Without them the larger
model is a mock that gives no answer.
"""

import hashlib
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from .conformal import prediction_sets, softmax
from .data import LETTERS
from .scorer import PROMPT_ID, HFScorer, build_prompt

Option = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    options: dict[str, Option]

    @model_validator(mode="after")
    def letters_in_order(self):
        if not 2 <= len(self.options) <= len(LETTERS) or list(self.options) != list(LETTERS[: len(self.options)]):
            raise ValueError("options must be keyed A, B, ... in order, with 2 to 5 entries")
        return self


class Guarantee(BaseModel):
    statement: str
    conditions_met: bool
    unmet: list[str]
    unverified: list[str]


class RouteResponse(BaseModel):
    request_id: str
    route: Literal["local", "escalate"]
    answer: str | None
    answered_by: str
    confidence: float
    threshold: float
    prediction_set: list[str]
    probabilities: dict[str, float]
    calibration_id: str
    guarantee: Guarantee
    latency_ms: float


class MockLarger:
    name = "mock"

    def answer(self, question, options):
        return None


class OpenAICompatibleLarger:
    def __init__(self, base_url, model):
        self.name, self.client = model, httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=120)

    def answer(self, question, options):
        r = self.client.post("chat/completions", json={
            "model": self.name, "temperature": 0, "max_tokens": 5,
            "messages": [{"role": "user", "content": build_prompt(question, list(options.values()))}],
        })
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
        found = re.match(r"\W*([A-E])(?=\s*$|\s*\n|[.):*])", text)  # not the article in "A patient ..."
        reply = text.strip().lower()
        # An option's own text, such as "C. difficile" for option B, can look like a letter. Replies are cut at 5 tokens.
        names_option = len(reply) > 1 and any(o.lower().startswith(reply) for o in options.values())
        if not found or found[1] not in options or names_option:
            raise ValueError("the larger model did not reply with an option letter")
        return found[1]


def unmet_conditions(config, scorer, larger):
    """Differences from the calibration run that the service can see. Any of them voids the guarantee."""
    out = []
    if (scorer.name, scorer.revision) != (config["small"]["name"], config["small"]["revision"]):
        out.append("the small model differs from the calibrated one")
    if scorer.precision != config["small"]["precision"]:
        out.append(f"the small model runs in {scorer.precision} but was calibrated in {config['small']['precision']}")
    if scorer.device.split(":")[0] != config["small"]["device"]:
        out.append(f"the small model runs on {scorer.device} but was calibrated on {config['small']['device']}")
    if larger.name != config["larger"]["name"]:
        out.append(f"escalations go to {larger.name}, not {config['larger']['name']}")
    return out


def create_app(config, scorer, larger, log_path):
    if config["prompt_id"] != PROMPT_ID:
        raise ValueError("the prompt changed since calibration; calibrate again")
    unmet = unmet_conditions(config, scorer, larger)
    guarantee = Guarantee(
        statement=(
            f"Averaged over repeated calibrations on {config['n_calibration']} questions like the {config['dataset']} ones, routing loses at "
            f"most {100 * config['alpha']:g}% accuracy against sending everything to {config['larger']['name']}. This one threshold can lose "
            "somewhat more. It says nothing about any single answer or about other kinds of question."
        ),
        conditions_met=not unmet,
        unmet=unmet,
        unverified=[
            "the GPU model, library versions and batch size give the same confidence as in the calibration run",
            f"live questions resemble the {config['dataset']} calibration questions",
            "the larger model's revision and precision match the calibration run (only its name is checked)",
            "the larger model's written reply matches its highest option score, which calibration used",
        ],
    )
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    model_lock, log_lock = threading.Lock(), threading.Lock()
    app = FastAPI(title="Conformal-Route")

    def log(record):
        with log_lock, open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    @app.exception_handler(RequestValidationError)
    async def invalid(request, e):
        # The default handler repeats the input, and crashes when it holds NaN or a broken Unicode character.
        return JSONResponse({"detail": [{k: d[k] for k in ("type", "loc", "msg")} for d in e.errors()]}, 422)

    @app.get("/health")
    async def health():
        return {"status": "ok", "small": scorer.name, "larger": larger.name, "calibration_id": config["calibration_id"], "unmet": unmet}

    @app.post("/route")
    def route(req: RouteRequest) -> RouteResponse:
        if len(req.options) != config["n_options"]:
            raise HTTPException(422, f"this router is calibrated for {config['n_options']} options, got {len(req.options)}")
        start, letters = time.perf_counter(), list(req.options)
        record = {
            "request_id": uuid.uuid4().hex,
            "time": datetime.now(timezone.utc).isoformat(),
            "question_sha256": hashlib.sha256(req.question.encode()).hexdigest(),
            "threshold": config["threshold"],
            "calibration_id": config["calibration_id"],
        }
        try:
            with model_lock:
                logits, _ = scorer.score([{"question": req.question, "options": list(req.options.values())}])[0]
        except Exception as e:
            log({**record, "route": None, "error": type(e).__name__, "latency_ms": 1000 * (time.perf_counter() - start)})
            raise HTTPException(500, "the small model failed to score the question") from e
        probs = softmax(logits, config["temperature"])
        confidence = float(probs.max())
        local = confidence > config["threshold"]
        record |= {
            "route": "local" if local else "escalate",
            "confidence": confidence,
            "prediction_set": [k for k, keep in zip(letters, prediction_sets(probs, config["set_quantile"])) if keep],
        }
        error = None
        try:
            answer = letters[int(probs.argmax())] if local else larger.answer(req.question, req.options)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
            answer, error = None, type(e).__name__
        latency = 1000 * (time.perf_counter() - start)
        log({**record, "answered_by": scorer.name if local else larger.name, "answer": answer, "error": error, "latency_ms": latency})
        if error:
            raise HTTPException(502, "the larger model failed to answer")
        return RouteResponse(
            request_id=record["request_id"],
            route=record["route"],
            answer=answer,
            answered_by=scorer.name if local else larger.name,
            confidence=confidence,
            threshold=config["threshold"],
            prediction_set=record["prediction_set"],
            probabilities=dict(zip(letters, probs.tolist())),
            calibration_id=config["calibration_id"],
            guarantee=guarantee,
            latency_ms=latency,
        )

    return app


def app_from_env():
    import torch

    config = json.loads(Path(os.environ.get("ROUTER_CONFIG", "router_config.json")).read_text())
    url = os.environ.get("LARGER_BASE_URL")
    larger = OpenAICompatibleLarger(url, os.environ["LARGER_MODEL"]) if url else MockLarger()
    device, dtype = ("cuda:0", config["small"]["precision"]) if torch.cuda.is_available() else ("cpu", "bfloat16")
    scorer = HFScorer(config["small"]["name"], config["small"]["revision"], os.environ.get("SMALL_DTYPE", dtype), device)
    return create_app(config, scorer, larger, os.environ.get("ROUTER_LOG", "logs/decisions.jsonl"))
