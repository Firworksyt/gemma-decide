"""Gemma Decide: Open-source multimodal System 1 decision model built on Gemma 4 E2B."""

from gemma_decide.calibration import (
    BucketTemperatureScaler,
    compute_brier,
    compute_ece,
    compute_nll,
    normalized_confidence,
    proper_scoring_loss,
)
from gemma_decide.model import DecisionHead, DecisionHeadConfig, GemmaDecideModel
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

__version__ = "0.1.0"

__all__ = [
    "BucketTemperatureScaler",
    "ChoiceQuestion",
    "ChoiceResult",
    "DecisionHead",
    "DecisionHeadConfig",
    "DecisionRequest",
    "DecisionResponse",
    "GemmaDecideModel",
    "NoulQuestion",
    "NoulResult",
    "ScoreQuestion",
    "ScoreResult",
    "compute_brier",
    "compute_ece",
    "compute_nll",
    "normalized_confidence",
    "proper_scoring_loss",
]
