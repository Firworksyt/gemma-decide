"""Evaluation harness for multimodal & text System 1 decision benchmarks.

Covers 6 objective benchmarks spanning all 3 primitives (`noul`, `choice`, `score`)
plus multimodal vision decisions:
  - typed_decisions (LocalLLaMA/typed-decisions test: multi-question JSON states, choice/noul/score)
  - sst2            (SetFit/sst2 test: binary noul)
  - sst5            (SetFit/sst5 test: 5-level ordinal score)
  - mnli            (nyu-mll/glue mnli validation_matched: 3-way entailment choice)
  - banking77       (PolyAI/banking77 test: 77-way high-cardinality choice)
  - mmstar          (Lin-Chen/MMStar val: multimodal image + text 4-way choice)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr

from gemma_decide.calibration import compute_brier, compute_ece, compute_nll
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


@dataclass
class QuestionTarget:
    """Ground-truth target for a single question inside an EvalSample."""

    qtype: str  # "noul" | "choice" | "score"
    label_idx: int  # canonical index of ground-truth option (0/1 for noul, 0..K-1 for choice/score)
    target_probs: list[float]  # one-hot or gold soft probability distribution


@dataclass
class EvalSample:
    sample_id: str
    benchmark: str
    request: DecisionRequest
    targets: dict[str, QuestionTarget]


@dataclass
class BenchmarkMetrics:
    benchmark: str
    n_samples: int
    n_questions: int
    accuracy: float
    ece: float
    brier: float
    nll: float
    score_spearman: float | None = None
    score_mae: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    by_type_acc: dict[str, float] = field(default_factory=dict)
    selective_acc: dict[str, dict[str, float]] = field(default_factory=dict)


def _one_hot(idx: int, n: int) -> list[float]:
    v = [0.0] * n
    v[idx] = 1.0
    return v


def _parse_mmstar_question(raw_q: str) -> tuple[str, dict[str, str]] | None:
    """Parse MMStar's 'Question\\nOptions: A: ..., B: ..., C: ..., D: ...' format."""
    # Split on Options: or Choices:
    m = re.split(r"\n\s*(?:Options|Choices)\s*:\s*", raw_q, maxsplit=1, flags=re.IGNORECASE)
    if len(m) == 2:
        stem, opts_blob = m[0].strip(), m[1].strip()
    else:
        # Fallback: look for inline "A." / "A:" / "(A)" markers
        idx = re.search(r"(?:\n|^)\s*[\(\[]?A[\)\]\.\:]\s+", raw_q)
        if not idx:
            return None
        stem = raw_q[: idx.start()].strip()
        opts_blob = raw_q[idx.start() :].strip()

    # Match lettered options A..F separated by ", B:" or newline "B:" / "B." / "(B)"
    pattern = re.compile(
        r"(?:^|[\n,]\s*)(?:\(([A-F])\)|([A-F])[\.\:\)])\s*(.*?)(?=(?:[\n,]\s*(?:\([A-F]\)|[A-F][\.\:\)])\s*)|$)",
        re.DOTALL,
    )
    criteria: dict[str, str] = {}
    for match in pattern.finditer(opts_blob):
        letter = (match.group(1) or match.group(2)).strip().upper()
        text = match.group(3).strip().rstrip(",").strip()
        if letter and text:
            criteria[letter] = text

    if len(criteria) < 2:
        return None
    return stem or "Select the correct option based on the image.", criteria


def load_typed_decisions(max_samples: int | None = None) -> list[EvalSample]:
    ds = load_dataset("LocalLLaMA/typed-decisions", "all", split="test")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    samples: list[EvalSample] = []
    for row in ds:
        state_obj = json.loads(row["state"])
        questions_raw = json.loads(row["questions"])
        gold_raw = json.loads(row["gold"])
        req = DecisionRequest.model_validate({"state": state_obj, "questions": questions_raw})

        targets: dict[str, QuestionTarget] = {}
        for qid, qspec in req.questions.items():
            g = gold_raw[qid]
            if isinstance(qspec, NoulQuestion):
                lbl = 1 if str(g["label"]).lower() in ("true", "yes", "1") else 0
                p_true = float(g.get("noul", g.get("probabilities", {}).get("true", float(lbl))))
                targets[qid] = QuestionTarget("noul", lbl, [1.0 - p_true, p_true])
            elif isinstance(qspec, ChoiceQuestion):
                keys = list(qspec.criteria.keys())
                lbl_key = str(g["label"])
                lbl_idx = keys.index(lbl_key)
                prob_map = g.get("probabilities", {})
                if prob_map and all(k in prob_map for k in keys):
                    t_probs = [float(prob_map[k]) for k in keys]
                    s = sum(t_probs)
                    t_probs = [p / s for p in t_probs] if s > 0 else _one_hot(lbl_idx, len(keys))
                else:
                    t_probs = _one_hot(lbl_idx, len(keys))
                targets[qid] = QuestionTarget("choice", lbl_idx, t_probs)
            elif isinstance(qspec, ScoreQuestion):
                n = len(qspec.criteria)
                lbl_idx = int(g["label"])
                prob_map = g.get("probabilities", {})
                if isinstance(prob_map, dict) and all(str(i) in prob_map for i in range(n)):
                    t_probs = [float(prob_map[str(i)]) for i in range(n)]
                    s = sum(t_probs)
                    t_probs = [p / s for p in t_probs] if s > 0 else _one_hot(lbl_idx, n)
                else:
                    t_probs = _one_hot(lbl_idx, n)
                targets[qid] = QuestionTarget("score", lbl_idx, t_probs)

        samples.append(
            EvalSample(
                sample_id=str(row["id"]),
                benchmark="typed_decisions",
                request=req,
                targets=targets,
            )
        )
    return samples


def load_sst2(max_samples: int | None = None) -> list[EvalSample]:
    ds = load_dataset("SetFit/sst2", split="test")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    samples: list[EvalSample] = []
    for i, row in enumerate(ds):
        lbl = int(row["label"])
        req = DecisionRequest(
            state=row["text"],
            questions={
                "positive": NoulQuestion(
                    instructions="This movie review expresses positive sentiment.",
                    negative_label="Negative sentiment",
                    positive_label="Positive sentiment",
                )
            },
        )
        samples.append(
            EvalSample(
                sample_id=f"sst2_{i}",
                benchmark="sst2",
                request=req,
                targets={"positive": QuestionTarget("noul", lbl, _one_hot(lbl, 2))},
            )
        )
    return samples


def load_sst5(max_samples: int | None = None) -> list[EvalSample]:
    ds = load_dataset("SetFit/sst5", split="test")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    rubric = [
        "Very negative sentiment",
        "Negative sentiment",
        "Neutral or mixed sentiment",
        "Positive sentiment",
        "Very positive sentiment",
    ]
    samples: list[EvalSample] = []
    for i, row in enumerate(ds):
        lbl = int(row["label"])
        req = DecisionRequest(
            state=row["text"],
            questions={
                "sentiment": ScoreQuestion(
                    instructions="Rate the overall sentiment of this movie review.",
                    criteria=rubric,
                )
            },
        )
        samples.append(
            EvalSample(
                sample_id=f"sst5_{i}",
                benchmark="sst5",
                request=req,
                targets={"sentiment": QuestionTarget("score", lbl, _one_hot(lbl, 5))},
            )
        )
    return samples


def load_mnli(max_samples: int | None = None) -> list[EvalSample]:
    ds = load_dataset("nyu-mll/glue", "mnli", split="validation_matched")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    criteria = {
        "entailment": "The hypothesis logically follows from and is guaranteed true given the premise.",
        "neutral": "The hypothesis might be true or false; the premise neither confirms nor contradicts it.",
        "contradiction": "The hypothesis directly contradicts or is incompatible with the premise.",
    }
    samples: list[EvalSample] = []
    for i, row in enumerate(ds):
        lbl = int(row["label"])
        req = DecisionRequest(
            state={"premise": row["premise"], "hypothesis": row["hypothesis"]},
            questions={
                "nli": ChoiceQuestion(
                    instructions="What is the logical relationship between the premise and the hypothesis?",
                    criteria=criteria,
                )
            },
        )
        samples.append(
            EvalSample(
                sample_id=f"mnli_{i}",
                benchmark="mnli",
                request=req,
                targets={"nli": QuestionTarget("choice", lbl, _one_hot(lbl, 3))},
            )
        )
    return samples


def load_banking77(max_samples: int | None = None) -> list[EvalSample]:
    ds = load_dataset("PolyAI/banking77", split="test")
    label_names: list[str] = list(ds.features["label"].names)
    criteria = {name: name.replace("_", " ") for name in label_names}
    if max_samples is not None:
        # Stratified-ish stride across classes since banking77 test is ordered by label!
        stride = max(1, len(ds) // max_samples)
        indices = list(range(0, len(ds), stride))[:max_samples]
        ds = ds.select(indices)
    samples: list[EvalSample] = []
    for i, row in enumerate(ds):
        lbl = int(row["label"])
        req = DecisionRequest(
            state=row["text"],
            questions={
                "intent": ChoiceQuestion(
                    instructions="Classify this banking customer query into the exact intent category.",
                    criteria=criteria,
                )
            },
        )
        samples.append(
            EvalSample(
                sample_id=f"banking77_{i}",
                benchmark="banking77",
                request=req,
                targets={"intent": QuestionTarget("choice", lbl, _one_hot(lbl, len(label_names)))},
            )
        )
    return samples


def load_mmstar(max_samples: int | None = None) -> list[EvalSample]:
    ds = load_dataset("Lin-Chen/MMStar", split="val")
    # Stride across categories so small quick runs cover perception, reasoning, science, math
    indices = list(range(len(ds)))
    if max_samples is not None and max_samples < len(ds):
        stride = max(1, len(ds) // max_samples)
        indices = indices[::stride]

    samples: list[EvalSample] = []
    for idx in indices:
        if max_samples is not None and len(samples) >= max_samples:
            break
        row = ds[idx]
        parsed = _parse_mmstar_question(row["question"])
        if parsed is None:
            continue
        stem, criteria = parsed
        ans_letter = str(row["answer"]).strip().upper()
        keys = list(criteria.keys())
        if ans_letter not in keys:
            continue
        lbl_idx = keys.index(ans_letter)
        req = DecisionRequest(
            state=f"Analyze the attached image carefully. Category: {row['category']}.",
            images=[row["image"].convert("RGB")],
            questions={
                "answer": ChoiceQuestion(
                    instructions=stem,
                    criteria=criteria,
                )
            },
        )
        samples.append(
            EvalSample(
                sample_id=f"mmstar_{row['index']}",
                benchmark="mmstar",
                request=req,
                targets={"answer": QuestionTarget("choice", lbl_idx, _one_hot(lbl_idx, len(keys)))},
            )
        )
    return samples


def load_mmlu_pro(max_samples: int | None = None) -> list[EvalSample]:
    """10-way unseen out-of-distribution reasoning benchmark (TIGER-Lab/MMLU-Pro test)."""
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    indices = list(range(len(ds)))
    if max_samples is not None and max_samples < len(ds):
        stride = max(1, len(ds) // max_samples)
        indices = indices[::stride][:max_samples]

    samples: list[EvalSample] = []
    for idx in indices:
        row = ds[idx]
        options = list(row.get("options") or [])
        lbl = int(row["answer_index"])
        if len(options) < 2 or lbl < 0 or lbl >= len(options):
            continue
        criteria = {chr(ord("A") + j): str(opt) for j, opt in enumerate(options)}
        req = DecisionRequest(
            state=f"Domain: {row.get('category', 'general')}. Select the single best answer.",
            questions={
                "answer": ChoiceQuestion(
                    instructions=str(row["question"]),
                    criteria=criteria,
                )
            },
        )
        samples.append(
            EvalSample(
                sample_id=f"mmlu_pro_{row['question_id']}",
                benchmark="mmlu_pro",
                request=req,
                targets={"answer": QuestionTarget("choice", lbl, _one_hot(lbl, len(options)))},
            )
        )
    return samples


BENCHMARK_LOADERS = {
    "typed_decisions": load_typed_decisions,
    "sst2": load_sst2,
    "sst5": load_sst5,
    "mnli": load_mnli,
    "banking77": load_banking77,
    "mmstar": load_mmstar,
    "mmlu_pro": load_mmlu_pro,
}


def extract_predicted_probs(res: Any, qspec: Any) -> list[float]:
    if isinstance(res, NoulResult):
        return [1.0 - res.noul, res.noul]
    if isinstance(res, ChoiceResult):
        keys = list(qspec.criteria.keys())
        return [res.probabilities[k] for k in keys]
    if isinstance(res, ScoreResult):
        return list(res.probabilities)
    raise TypeError(f"Unsupported result type: {type(res)}")


def score_predictions(
    benchmark: str,
    samples: list[EvalSample],
    responses: list[DecisionResponse],
) -> BenchmarkMetrics:
    """Compute Accuracy, ECE, Brier, NLL, Score Spearman/MAE, and Latency."""
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    confidences: list[float] = []
    correctness: list[float] = []
    by_type_corr: dict[str, list[float]] = {}
    score_preds: list[float] = []
    score_golds: list[float] = []
    latencies: list[float] = []

    for sample, resp in zip(samples, responses):
        if resp.latency_ms is not None:
            latencies.append(resp.latency_ms)
        for qid, target in sample.targets.items():
            qspec = sample.request.questions[qid]
            res = resp.decisions[qid]
            probs = np.asarray(extract_predicted_probs(res, qspec), dtype=np.float64)
            t_probs = np.asarray(target.target_probs, dtype=np.float64)

            pred_idx = int(np.argmax(probs))
            is_corr = float(pred_idx == target.label_idx)
            conf = float(probs[pred_idx])

            all_probs.append(probs)
            all_targets.append(t_probs)
            confidences.append(conf)
            correctness.append(is_corr)
            by_type_corr.setdefault(target.qtype, []).append(is_corr)

            if target.qtype == "score" and isinstance(res, ScoreResult):
                gold_exp = float(sum(i * p for i, p in enumerate(target.target_probs)))
                score_preds.append(res.score)
                score_golds.append(gold_exp)

    spearman_val: float | None = None
    mae_val: float | None = None
    if len(score_preds) >= 3:
        rho = spearmanr(score_preds, score_golds).statistic
        spearman_val = float(rho) if not np.isnan(rho) else 0.0
        mae_val = float(np.mean(np.abs(np.asarray(score_preds) - np.asarray(score_golds))))

    p50 = float(np.percentile(latencies, 50)) if latencies else None
    p95 = float(np.percentile(latencies, 95)) if latencies else None

    # Selective accuracy / coverage curve for System-1 -> System-2 confidence gating
    conf_arr = np.asarray(confidences, dtype=np.float64)
    corr_arr = np.asarray(correctness, dtype=np.float64)
    selective: dict[str, dict[str, float]] = {}
    if len(conf_arr) > 0:
        for thresh in (0.50, 0.70, 0.80, 0.90):
            mask = conf_arr >= thresh
            cov = float(np.mean(mask))
            acc_t = float(np.mean(corr_arr[mask])) if np.any(mask) else 0.0
            selective[f"{thresh:.2f}"] = {"coverage": cov, "accuracy": acc_t}

    return BenchmarkMetrics(
        benchmark=benchmark,
        n_samples=len(samples),
        n_questions=len(correctness),
        accuracy=float(np.mean(correctness)) if correctness else 0.0,
        ece=compute_ece(conf_arr, corr_arr),
        brier=compute_brier(all_probs, all_targets),
        nll=compute_nll(all_probs, all_targets),
        score_spearman=spearman_val,
        score_mae=mae_val,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        by_type_acc={k: float(np.mean(v)) for k, v in by_type_corr.items()},
        selective_acc=selective,
    )


def evaluate_model(
    model: Any,
    processor: Any,
    samples: list[EvalSample],
    *,
    apply_temperature: bool = True,
) -> BenchmarkMetrics:
    """Run GemmaDecideModel across a list of EvalSamples and score."""
    responses: list[DecisionResponse] = []
    for sample in samples:
        t0 = time.perf_counter()
        resp = model.decide(
            sample.request,
            processor=processor,
            apply_temperature=apply_temperature,
        )
        if resp.latency_ms is None:
            resp.latency_ms = (time.perf_counter() - t0) * 1000.0
        responses.append(resp)
    bench_name = samples[0].benchmark if samples else "unknown"
    return score_predictions(bench_name, samples, responses)


def evaluate_choice_flip_rate(
    model: Any,
    processor: Any,
    samples: list[EvalSample],
    *,
    max_questions: int = 50,
    seed: int = 42,
) -> tuple[float, int]:
    """Measure option-order flip rate by reversing choice criteria order and comparing argmax."""
    flips = 0
    checked = 0
    for sample in samples:
        choice_qids = [
            qid
            for qid, qspec in sample.request.questions.items()
            if isinstance(qspec, ChoiceQuestion) and len(qspec.criteria) >= 2
        ]
        if not choice_qids:
            continue
        rev_questions: dict[str, Any] = {}
        for qid in choice_qids:
            q = sample.request.questions[qid]
            assert isinstance(q, ChoiceQuestion)
            items = list(q.criteria.items())
            items.reverse()
            rev_questions[qid] = ChoiceQuestion(instructions=q.instructions, criteria=dict(items))

        orig_req = DecisionRequest(
            state=sample.request.state,
            questions={qid: sample.request.questions[qid] for qid in choice_qids},
            images=sample.request.images,
        )
        rev_req = DecisionRequest(
            state=sample.request.state,
            questions=rev_questions,
            images=sample.request.images,
        )
        r_orig = model.decide(orig_req, processor=processor)
        r_rev = model.decide(rev_req, processor=processor)
        for qid in choice_qids:
            c1 = r_orig.decisions[qid]
            c2 = r_rev.decisions[qid]
            if isinstance(c1, ChoiceResult) and isinstance(c2, ChoiceResult):
                checked += 1
                if c1.choice != c2.choice:
                    flips += 1
        if checked >= max_questions:
            break
    return (flips / checked if checked else 0.0), checked
