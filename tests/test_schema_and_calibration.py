"""Unit tests for Jev/Laya schema compatibility and calibration math."""

import numpy as np
import pytest
import torch

from gemma_decide.calibration import (
    BucketTemperatureScaler,
    compute_brier,
    compute_ece,
    compute_nll,
    normalized_confidence,
    proper_scoring_loss,
)
from gemma_decide.schema import (
    ChoiceQuestion,
    DecisionRequest,
    NoulQuestion,
    ScoreQuestion,
)


def test_jev_request_schema():
    req = DecisionRequest.model_validate(
        {
            "state": {"ticket": "I want my money back right now!"},
            "questions": {
                "intent": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": {
                        "billing": "Refunds and invoices",
                        "support": "Technical issues",
                        "other": "Anything else",
                    },
                },
                "is_urgent": {
                    "type": "noul",
                    "instructions": "Is the customer expressing urgent frustration?",
                },
                "severity": {
                    "type": "score",
                    "instructions": "Rate escalation severity.",
                    "criteria": ["Low", "Medium", "High", "Critical"],
                },
            },
        }
    )
    assert isinstance(req.questions["intent"], ChoiceQuestion)
    assert isinstance(req.questions["is_urgent"], NoulQuestion)
    assert isinstance(req.questions["severity"], ScoreQuestion)
    assert req.questions["intent"].temperature_bucket() == "choice:3-5"
    assert req.questions["is_urgent"].temperature_bucket() == "noul:2"
    assert req.questions["severity"].temperature_bucket() == "score:2-5"


def test_laya_shorthand_aliases():
    req = DecisionRequest.model_validate(
        {
            "state": "Refund please",
            "questions": [
                {"id": "dept", "type": "choice", "instructions": "Route", "options": ["a", "b"]},
                {"id": "churn", "type": "noul", "statement": "Churn risk?"},
                {"id": "urg", "type": "score", "instructions": "Urgency", "min": 0, "max": 3},
            ],
        }
    )
    assert set(req.questions.keys()) == {"dept", "churn", "urg"}
    assert req.questions["dept"].criteria == {"a": "a", "b": "b"}
    assert req.questions["churn"].instructions == "Churn risk?"
    assert len(req.questions["urg"].criteria) == 4


def test_proper_scoring_loss_minimized_at_true_distribution():
    target = torch.tensor([0.1, 0.7, 0.2], dtype=torch.float64)
    optimal_logits = target.log()
    shifted_logits = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64).log()

    loss_opt = proper_scoring_loss(optimal_logits, target, is_ordinal=False)
    loss_bad = proper_scoring_loss(shifted_logits, target, is_ordinal=False)
    assert loss_opt.item() < loss_bad.item()

    # Ordinal RPS respects distance: predicting index 2 is closer to index 3 than index 0
    ord_target = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    near_logits = torch.tensor([-5.0, -5.0, 5.0, -5.0], dtype=torch.float64)
    far_logits = torch.tensor([5.0, -5.0, -5.0, -5.0], dtype=torch.float64)
    assert proper_scoring_loss(near_logits, ord_target, is_ordinal=True).item() < proper_scoring_loss(
        far_logits, ord_target, is_ordinal=True
    ).item()


def test_normalized_confidence_bounds():
    uniform = torch.tensor([0.25, 0.25, 0.25, 0.25])
    certain = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert normalized_confidence(uniform).item() == pytest.approx(0.0, abs=1e-5)
    assert normalized_confidence(certain).item() == pytest.approx(1.0, abs=1e-5)


def test_bucket_temperature_scaler_reduces_nll():
    # Overconfident logits (temperature should increase > 1.0)
    logits = [np.array([4.0, -4.0]), np.array([-4.0, 4.0]), np.array([3.0, -3.0]), np.array([-2.0, 2.0])]
    targets = [np.array([0.8, 0.2]), np.array([0.25, 0.75]), np.array([0.7, 0.3]), np.array([0.3, 0.7])]

    def probs(lg_list, t):
        out = []
        for lg in lg_list:
            s = lg / t
            e = np.exp(s - s.max())
            out.append(e / e.sum())
        return out

    nll_before = compute_nll(probs(logits, 1.0), targets)
    scaler = BucketTemperatureScaler()
    scaler.fit({"noul:2": logits}, {"noul:2": targets}, min_samples=2)
    t_fit = scaler.get("noul:2")
    nll_after = compute_nll(probs(logits, t_fit), targets)

    assert t_fit > 1.5
    assert nll_after < nll_before
    assert compute_brier(probs(logits, t_fit), targets) < compute_brier(probs(logits, 1.0), targets)
    assert compute_ece(np.array([0.9, 0.9]), np.array([1.0, 1.0])) == pytest.approx(0.1, abs=1e-6)
