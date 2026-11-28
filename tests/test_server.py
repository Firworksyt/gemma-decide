"""Unit tests for the FastAPI Jev/Laya-compatible multimodal server."""

from __future__ import annotations

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from gemma_decide.calibration import BucketTemperatureScaler
from gemma_decide.schema import (
    ChoiceQuestion,
    ChoiceResult,
    DecisionRequest,
    DecisionResponse,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
)
from gemma_decide.server import create_app


class _FakeDecideModel:
    sliding_window = 512

    def __init__(self) -> None:
        self.temperature_scaler = BucketTemperatureScaler({"noul:2": 1.0})
        self.last_request: DecisionRequest | None = None

    def decide(
        self,
        request: DecisionRequest,
        processor,
        *,
        apply_temperature: bool = True,
    ) -> DecisionResponse:
        self.last_request = request
        decisions = {}
        for qid, qspec in request.questions.items():
            if isinstance(qspec, NoulQuestion):
                decisions[qid] = NoulResult(noul=0.82)
            elif isinstance(qspec, ChoiceQuestion):
                keys = list(qspec.criteria.keys())
                probs = {k: (0.7 if i == 0 else 0.3 / (len(keys) - 1)) for i, k in enumerate(keys)}
                decisions[qid] = ChoiceResult(choice=keys[0], probabilities=probs, confidence=0.7)
            elif isinstance(qspec, ScoreQuestion):
                n = len(qspec.criteria)
                probs = [1.0 / n] * n
                decisions[qid] = ScoreResult(
                    score=(n - 1) / 2.0,
                    legend=list(qspec.criteria),
                    probabilities=probs,
                    confidence=0.2,
                )
        return DecisionResponse(decisions=decisions, latency_ms=12.5)


def _make_png_data_uri() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(10, 120, 240)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_health_and_decisions_endpoints() -> None:
    fake = _FakeDecideModel()
    app = create_app(fake, processor=None, model_name="test-model", device="cpu", compiled=True)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["compiled"] is True

    payload = {
        "state": {"ticket": "Card declined twice"},
        "questions": {
            "urgent": {"type": "noul", "instructions": "Needs urgent help?"},
            "intent": {"type": "choice", "instructions": "Pick category", "criteria": ["declined", "lost"]},
            "frustration": {"type": "score", "instructions": "Frustration", "criteria": ["Low", "Med", "High"]},
        },
    }
    for path in ("/v1/decisions", "/v1/systemone"):
        resp = client.post(path, json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["decisions"]["urgent"]["type"] == "noul"
        assert body["decisions"]["intent"]["choice"] == "declined"
        assert body["decisions"]["frustration"]["type"] == "score"
        assert body["latency_ms"] == 12.5


def test_multimodal_base64_and_blocks_local_paths() -> None:
    fake = _FakeDecideModel()
    app = create_app(fake, processor=None)
    client = TestClient(app)

    data_uri = _make_png_data_uri()
    resp = client.post(
        "/v1/decisions",
        json={
            "state": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": "What color is this?"},
            ],
            "images": [data_uri],
            "questions": [
                {"id": "q1", "type": "choice", "instructions": "Color?", "options": ["blue", "red"]}
            ],
        },
    )
    assert resp.status_code == 200
    assert fake.last_request is not None
    assert isinstance(fake.last_request.images[0], Image.Image)
    assert isinstance(fake.last_request.state[0]["image"], Image.Image)

    # Local filesystem paths must be rejected by default on HTTP endpoints
    bad = client.post(
        "/v1/decisions",
        json={
            "state": "check",
            "images": ["/etc/passwd"],
            "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
        },
    )
    assert bad.status_code == 400
    assert "disabled on HTTP endpoints" in bad.json()["detail"]
