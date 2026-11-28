"""Jev & Laya compatible multimodal System 1 decision schemas."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class NoulQuestion(BaseModel):
    """Binary yes/no proposition returning calibrated P(true) in [0, 1]."""

    type: Literal["noul"] = "noul"
    instructions: str = Field(..., min_length=1, description="Binary proposition or yes/no question.")
    negative_label: str = Field(default="No", description="Label for the false/negative option.")
    positive_label: str = Field(default="Yes", description="Label for the true/positive option.")

    @model_validator(mode="before")
    @classmethod
    def _accept_statement_alias(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if "instructions" not in data and "statement" in data:
                data["instructions"] = data.pop("statement")
            criteria = data.pop("criteria", None)
            if isinstance(criteria, dict):
                neg = criteria.get("false") or criteria.get("no") or criteria.get("0")
                pos = criteria.get("true") or criteria.get("yes") or criteria.get("1")
                if neg and "negative_label" not in data:
                    data["negative_label"] = str(neg)
                if pos and "positive_label" not in data:
                    data["positive_label"] = str(pos)
        return data

    def option_pairs(self) -> list[tuple[str, str]]:
        return [("no", self.negative_label), ("yes", self.positive_label)]

    def temperature_bucket(self) -> str:
        return "noul:2"


class ChoiceQuestion(BaseModel):
    """Unordered categorical selection over 2 to 255+ dynamic options."""

    type: Literal["choice"] = "choice"
    instructions: str = Field(..., min_length=1, description="Decision instructions.")
    criteria: dict[str, str] = Field(
        ...,
        description="Mapping of option key -> description (or list of option keys).",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_criteria(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if "criteria" not in data and "options" in data:
                data["criteria"] = data.pop("options")
            if isinstance(data.get("criteria"), list):
                data["criteria"] = {str(opt): str(opt) for opt in data["criteria"]}
        return data

    @field_validator("criteria")
    @classmethod
    def _check_min_options(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) < 2:
            raise ValueError("ChoiceQuestion requires at least 2 options.")
        return v

    def option_pairs(self) -> list[tuple[str, str]]:
        return list(self.criteria.items())

    def temperature_bucket(self) -> str:
        n = len(self.criteria)
        if n == 2:
            return "choice:2"
        if n <= 5:
            return "choice:3-5"
        if n <= 10:
            return "choice:6-10"
        return "choice:11+"


class ScoreQuestion(BaseModel):
    """Ordered rubric evaluation over 2 to 10+ sequential levels."""

    type: Literal["score"] = "score"
    instructions: str = Field(..., min_length=1, description="Scoring rubric instructions.")
    criteria: list[str] = Field(
        ...,
        min_length=2,
        description="Ordered level descriptions from lowest to highest.",
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_min_max_shorthand(cls, data: Any) -> Any:
        if isinstance(data, dict) and "criteria" not in data and "min" in data and "max" in data:
            data = dict(data)
            lo = int(data.pop("min"))
            hi = int(data.pop("max"))
            if hi <= lo:
                raise ValueError("ScoreQuestion requires max > min.")
            data["criteria"] = [f"Score {i}" for i in range(lo, hi + 1)]
        return data

    def option_pairs(self) -> list[tuple[str, str]]:
        return [(str(i), desc) for i, desc in enumerate(self.criteria)]

    def temperature_bucket(self) -> str:
        n = len(self.criteria)
        if n <= 5:
            return "score:2-5"
        return "score:6+"


QuestionSpec = Annotated[
    NoulQuestion | ChoiceQuestion | ScoreQuestion,
    Field(discriminator="type"),
]


class DecisionRequest(BaseModel):
    """System 1 request evaluating a multimodal state against typed questions."""

    state: Any = Field(
        ...,
        description="Text string, JSON object/array, or list of multimodal content blocks.",
    )
    questions: dict[str, QuestionSpec] = Field(
        ...,
        min_length=1,
        description="Mapping of question_id -> QuestionSpec (also accepts list with 'id').",
    )
    images: list[Any] | None = Field(
        default=None,
        description="Optional list of PIL Images, file paths, or data URIs attached to the state.",
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_list_questions(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("questions"), list):
            data = dict(data)
            qmap: dict[str, Any] = {}
            for idx, item in enumerate(data["questions"]):
                item = dict(item)
                qid = str(item.pop("id", f"q_{idx}"))
                qmap[qid] = item
            data["questions"] = qmap
        return data


class NoulResult(BaseModel):
    type: Literal["noul"] = "noul"
    noul: float = Field(..., ge=0.0, le=1.0)


class ChoiceResult(BaseModel):
    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float = Field(..., ge=0.0, le=1.0)


class ScoreResult(BaseModel):
    type: Literal["score"] = "score"
    score: float
    legend: list[str]
    probabilities: list[float]
    confidence: float = Field(..., ge=0.0, le=1.0)


DecisionResult = Annotated[
    NoulResult | ChoiceResult | ScoreResult,
    Field(discriminator="type"),
]


class DecisionResponse(BaseModel):
    decisions: dict[str, DecisionResult]
    latency_ms: float | None = None
