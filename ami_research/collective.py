"""EXP-05: Inteligencia Colectiva y Fusión Multi-Perspectiva (6 reglas estrictamente no neuronales)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .contracts import (
    EPS,
    SpecialistReport,
    jensen_shannon_divergence,
    multiclass_brier_score,
    normalize_probs,
    shannon_entropy,
)


@dataclass
class CollectiveOutput:
    method: str
    probs: np.ndarray  # (N, 3)
    gate_mask: np.ndarray  # (N,) bool: True = trade allowed, False = abstain
    jsd: np.ndarray  # (N,) epistemic uncertainty
    weights_mean: np.ndarray  # (M,) average specialist weights


def _stack_probs(reports: List[SpecialistReport]) -> np.ndarray:
    """Return shape (M, N, 3)."""
    return np.stack([normalize_probs(r.probs) for r in reports], axis=0)


def equal_weight_pool(reports: List[SpecialistReport]) -> CollectiveOutput:
    stack = _stack_probs(reports)
    m, n, _ = stack.shape
    w = np.full(m, 1.0 / m)
    probs = normalize_probs(np.mean(stack, axis=0))
    jsd = jensen_shannon_divergence(stack, w)
    return CollectiveOutput("equal_weight_pool", probs, np.ones(n, dtype=bool), jsd, w)


def inverse_brier_pool(
    reports: List[SpecialistReport],
    y_true: np.ndarray,
    decay: float = 0.96,
    power: float = 2.0,
) -> CollectiveOutput:
    """Strictly causal online inverse-Brier pool (uses only errors up to t-1)."""
    stack = _stack_probs(reports)
    m, n, _ = stack.shape
    y = np.asarray(y_true, dtype=np.int64)

    ema_brier = np.full(m, 0.6667, dtype=np.float64)
    probs_out = np.zeros((n, 3), dtype=np.float64)
    w_hist = np.zeros((n, m), dtype=np.float64)

    for t in range(n):
        inv = (1.0 / np.maximum(ema_brier, 0.05)) ** power
        w = inv / inv.sum()
        w_hist[t] = w
        probs_out[t] = w @ stack[:, t, :]

        one_hot = np.zeros(3, dtype=np.float64)
        one_hot[y[t]] = 1.0
        brier_t = np.sum((stack[:, t, :] - one_hot[None, :]) ** 2, axis=1)
        ema_brier = decay * ema_brier + (1.0 - decay) * brier_t

    probs_out = normalize_probs(probs_out)
    w_mean = w_hist.mean(axis=0)
    jsd = jensen_shannon_divergence(stack, w_mean)
    return CollectiveOutput("AMI_inverse_brier_pool", probs_out, np.ones(n, dtype=bool), jsd, w_mean)


def entropy_precision_pool(reports: List[SpecialistReport], eps: float = 0.15) -> CollectiveOutput:
    """Weights each specialist per bar by inverse Shannon entropy (precision)."""
    stack = _stack_probs(reports)
    m, n, _ = stack.shape
    ent = np.stack([shannon_entropy(stack[i]) for i in range(m)], axis=0)  # (M, N)
    prec = 1.0 / (ent + eps)
    w_t = prec / np.sum(prec, axis=0, keepdims=True)  # (M, N)
    probs_out = normalize_probs(np.sum(w_t[:, :, None] * stack, axis=0))
    w_mean = w_t.mean(axis=1)
    jsd = jensen_shannon_divergence(stack, w_mean)
    return CollectiveOutput("AMI_entropy_precision_pool", probs_out, np.ones(n, dtype=bool), jsd, w_mean)


def log_opinion_pool(
    reports: List[SpecialistReport], weights: Optional[np.ndarray] = None
) -> CollectiveOutput:
    """Bayesian logarithmic opinion pool (geometric mean in probability space)."""
    stack = _stack_probs(reports)
    m, n, _ = stack.shape
    w = np.full(m, 1.0 / m) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    log_p = np.tensordot(w, np.log(np.clip(stack, EPS, 1.0)), axes=(0, 0))
    log_p -= np.max(log_p, axis=1, keepdims=True)
    probs = normalize_probs(np.exp(log_p))
    jsd = jensen_shannon_divergence(stack, w)
    return CollectiveOutput("AMI_log_opinion_pool", probs, np.ones(n, dtype=bool), jsd, w)


def regime_memory_pool(
    reports: List[SpecialistReport],
    y_true: np.ndarray,
    regimes: np.ndarray,
    decay: float = 0.94,
) -> CollectiveOutput:
    """Causal collective memory per market regime (0, 1, 2)."""
    stack = _stack_probs(reports)
    m, n, _ = stack.shape
    y = np.asarray(y_true, dtype=np.int64)
    reg = np.asarray(regimes, dtype=np.int64)

    reg_brier = {r: np.full(m, 0.6667, dtype=np.float64) for r in [0, 1, 2]}
    probs_out = np.zeros((n, 3), dtype=np.float64)
    w_hist = np.zeros((n, m), dtype=np.float64)

    for t in range(n):
        r_t = int(reg[t]) if int(reg[t]) in reg_brier else 1
        inv = (1.0 / np.maximum(reg_brier[r_t], 0.05)) ** 2.0
        w = inv / inv.sum()
        w_hist[t] = w
        probs_out[t] = w @ stack[:, t, :]

        one_hot = np.zeros(3, dtype=np.float64)
        one_hot[y[t]] = 1.0
        brier_t = np.sum((stack[:, t, :] - one_hot[None, :]) ** 2, axis=1)
        reg_brier[r_t] = decay * reg_brier[r_t] + (1.0 - decay) * brier_t

    probs_out = normalize_probs(probs_out)
    w_mean = w_hist.mean(axis=0)
    jsd = jensen_shannon_divergence(stack, w_mean)
    return CollectiveOutput("AMI_regime_memory_pool", probs_out, np.ones(n, dtype=bool), jsd, w_mean)


def consensus_gated_collective(
    reports: List[SpecialistReport],
    y_true: Optional[np.ndarray] = None,
    jsd_quantile: float = 0.65,
    jsd_threshold: Optional[float] = None,
    weights: Optional[np.ndarray] = None,
) -> CollectiveOutput:
    """
    Uses Jensen-Shannon divergence among reports as epistemic uncertainty.
    When JSD > threshold, shrinks probabilities toward neutral/flat and gates trading.
    """
    stack = _stack_probs(reports)
    m, n, _ = stack.shape
    w = np.full(m, 1.0 / m) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()

    base_probs = normalize_probs(np.tensordot(w, stack, axes=(0, 0)))
    jsd = jensen_shannon_divergence(stack, w)

    if jsd_threshold is None:
        # Causal expanding quantile after warmup
        thresh = np.zeros(n, dtype=np.float64)
        for t in range(n):
            hist = jsd[: max(1, t)]
            thresh[t] = float(np.quantile(hist, jsd_quantile)) if len(hist) >= 15 else 0.05
    else:
        thresh = np.full(n, float(jsd_threshold), dtype=np.float64)

    gate_mask = jsd <= thresh
    # Soft shrinkage when epistemic disagreement is high
    prior = np.array([0.33, 0.34, 0.33], dtype=np.float64)
    shrink = np.where(gate_mask, 0.0, np.clip((jsd - thresh) / (thresh + 1e-4), 0.0, 0.55))
    probs_out = normalize_probs((1.0 - shrink[:, None]) * base_probs + shrink[:, None] * prior[None, :])
    return CollectiveOutput("AMI_consensus_gated_collective", probs_out, gate_mask, jsd, w)


def run_all_collective_methods(
    reports: List[SpecialistReport],
    y_true: np.ndarray,
    regimes: np.ndarray,
) -> Dict[str, CollectiveOutput]:
    """Run all 6 non-neuronal collective fusion methods."""
    outputs = [
        equal_weight_pool(reports),
        inverse_brier_pool(reports, y_true),
        entropy_precision_pool(reports),
        log_opinion_pool(reports),
        regime_memory_pool(reports, y_true, regimes),
        consensus_gated_collective(reports, y_true),
    ]
    return {out.method: out for out in outputs}


def compute_pairwise_report_correlation(reports: List[SpecialistReport]) -> float:
    """Mean off-diagonal |r| of directional scores (P_up - P_down) across specialists."""
    scores = np.column_stack([r.probs[:, 2] - r.probs[:, 0] for r in reports])
    if scores.shape[1] < 2:
        return 0.0
    corr = np.corrcoef(scores, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    m = corr.shape[0]
    mask = ~np.eye(m, dtype=bool)
    return float(np.mean(np.abs(corr[mask])))


def leave_one_out_brier(
    reports: List[SpecialistReport],
    y_true: np.ndarray,
) -> Dict[str, float]:
    """
    Marginal Brier contribution of each specialist to the equal pool:
      delta = Brier(without_i) - Brier(with_all).
    Positive delta means including specialist i IMPROVES (lowers) the collective Brier.
    """
    full_probs = equal_weight_pool(reports).probs
    full_brier = multiclass_brier_score(y_true, full_probs)
    loo: Dict[str, float] = {}
    for idx, rep in enumerate(reports):
        subset = [r for j, r in enumerate(reports) if j != idx]
        sub_probs = equal_weight_pool(subset).probs
        sub_brier = multiclass_brier_score(y_true, sub_probs)
        loo[rep.bot_id] = float(sub_brier - full_brier)
    return loo
