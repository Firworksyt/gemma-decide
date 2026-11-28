"""Proper scoring rules, calibration metrics, and per-bucket temperature scaling."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar


def normalized_confidence(probs: torch.Tensor) -> torch.Tensor:
    """Compute normalized certainty: 1 - H(p) / log(K) in [0, 1]."""
    k = probs.shape[-1]
    if k <= 1:
        return torch.ones(probs.shape[:-1], dtype=probs.dtype, device=probs.device)
    p = probs.clamp(min=1e-12)
    entropy = -(p * p.log()).sum(dim=-1)
    return (1.0 - entropy / math.log(k)).clamp(0.0, 1.0)


def proper_scoring_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    is_ordinal: bool = False,
    brier_weight: float = 0.5,
    rps_weight: float = 0.5,
) -> torch.Tensor:
    """Strictly proper scoring loss for a single decision question.

    Combines:
      - Cross-entropy (negative log score) against soft or one-hot target_probs
      - Multi-class Brier score: sum_i (p_i - q_i)^2
      - Optional Ranked Probability Score (RPS) for ordered `score` questions:
        mean_k (CDF_p(k) - CDF_q(k))^2, which respects ordinal distance while
        remaining strictly proper.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()

    ce = -(target_probs * log_probs).sum(dim=-1)
    brier = ((probs - target_probs) ** 2).sum(dim=-1)
    loss = ce + brier_weight * brier

    if is_ordinal and logits.shape[-1] > 2 and rps_weight > 0.0:
        cdf_p = torch.cumsum(probs, dim=-1)[..., :-1]
        cdf_q = torch.cumsum(target_probs, dim=-1)[..., :-1]
        rps = ((cdf_p - cdf_q) ** 2).mean(dim=-1)
        loss = loss + rps_weight * rps

    return loss


def compute_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) over equal-width confidence bins."""
    confidences = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correctness, dtype=np.float64)
    if len(confidences) == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(confidences[mask].mean()) - float(correctness[mask].mean()))
    return float(ece)


def compute_brier(probs_list: Iterable[np.ndarray], targets_list: Iterable[np.ndarray]) -> float:
    """Mean multi-class Brier score across variable-cardinality decisions."""
    scores = [
        float(np.sum((np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64)) ** 2))
        for p, q in zip(probs_list, targets_list)
    ]
    return float(np.mean(scores)) if scores else 0.0


def compute_nll(probs_list: Iterable[np.ndarray], targets_list: Iterable[np.ndarray]) -> float:
    """Mean cross-entropy / NLL across variable-cardinality decisions."""
    losses = [
        float(-np.sum(np.asarray(q, dtype=np.float64) * np.log(np.clip(p, 1e-12, 1.0))))
        for p, q in zip(probs_list, targets_list)
    ]
    return float(np.mean(losses)) if losses else 0.0


class BucketTemperatureScaler:
    """Per-bucket post-hoc temperature calibration (Laya-style)."""

    DEFAULT_BUCKETS = (
        "noul:2",
        "choice:2",
        "choice:3-5",
        "choice:6-10",
        "choice:11+",
        "score:2-5",
        "score:6+",
    )

    def __init__(self, temperatures: dict[str, float] | None = None) -> None:
        self.temperatures: dict[str, float] = {b: 1.0 for b in self.DEFAULT_BUCKETS}
        if temperatures:
            self.temperatures.update({k: float(v) for k, v in temperatures.items()})

    def get(self, bucket: str) -> float:
        return self.temperatures.get(bucket, 1.0)

    def scale_logits(self, logits: torch.Tensor, bucket: str) -> torch.Tensor:
        return logits / self.get(bucket)

    def fit(
        self,
        logits_by_bucket: dict[str, list[np.ndarray]],
        targets_by_bucket: dict[str, list[np.ndarray]],
        bounds: tuple[float, float] = (0.1, 10.0),
        min_samples: int = 25,
    ) -> dict[str, float]:
        """Fit temperature per bucket minimizing held-out NLL.

        Buckets with fewer than `min_samples` examples keep their default temperature (1.0)
        to prevent overfitting on sparse cardinality buckets.
        """
        for bucket, logits_list in logits_by_bucket.items():
            targets_list = targets_by_bucket.get(bucket, [])
            if len(logits_list) < min_samples or len(logits_list) != len(targets_list):
                continue

            def nll_for_t(
                t: float,
                lg_list: list[np.ndarray] = logits_list,
                tg_list: list[np.ndarray] = targets_list,
            ) -> float:
                total = 0.0
                for lg, q in zip(lg_list, tg_list):
                    scaled = np.asarray(lg, dtype=np.float64) / t
                    scaled = scaled - scaled.max()
                    exp_s = np.exp(scaled)
                    p = exp_s / exp_s.sum()
                    total += -float(np.sum(np.asarray(q, dtype=np.float64) * np.log(np.clip(p, 1e-12, 1.0))))
                return total / len(lg_list)

            res = minimize_scalar(nll_for_t, bounds=bounds, method="bounded")
            if res.success:
                self.temperatures[bucket] = float(res.x)
        return dict(self.temperatures)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.temperatures, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> BucketTemperatureScaler:
        return cls(json.loads(Path(path).read_text()))
