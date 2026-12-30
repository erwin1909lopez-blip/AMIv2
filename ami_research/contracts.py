"""Contratos de datos, reportes probabilísticos y métricas científicas para AMI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

EPS = 1e-6


def normalize_probs(probs: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Clip and row-normalize a (N, 3) probability matrix [P(down), P(flat), P(up)]."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 3:
        raise ValueError(f"Expected 3 classes [down, flat, up], got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=1.0 / 3.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, eps, 1.0)
    row_sums = arr.sum(axis=1, keepdims=True)
    return arr / np.where(row_sums > 0, row_sums, 1.0)


@dataclass
class SpecialistReport:
    """Contrato estándar de salida de cada bot especialista hacia el Knowledge Exchange."""

    bot_id: str
    family: str
    probs: np.ndarray  # shape (N, 3): [P(down), P(flat), P(up)]
    expected_return: np.ndarray  # shape (N,)
    uncertainty: np.ndarray  # shape (N,)
    regime: Optional[np.ndarray] = None  # shape (N,) int regime labels
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.probs = normalize_probs(self.probs)
        self.expected_return = np.nan_to_num(
            np.asarray(self.expected_return, dtype=np.float64), nan=0.0
        )
        self.uncertainty = np.nan_to_num(
            np.asarray(self.uncertainty, dtype=np.float64), nan=0.5
        )


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass Brier score across 3 classes (lower is better; uniform = 0.6667)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = normalize_probs(probs)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def multiclass_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass cross-entropy / log loss (lower is better; uniform = 1.0986)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = normalize_probs(probs)
    chosen = p[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.clip(chosen, EPS, 1.0))))


def directional_ic(signal: np.ndarray, realized_ret: np.ndarray) -> float:
    """Pearson Information Coefficient between predicted signal and realized return."""
    s = np.asarray(signal, dtype=np.float64)
    r = np.asarray(realized_ret, dtype=np.float64)
    mask = np.isfinite(s) & np.isfinite(r)
    if mask.sum() < 3:
        return 0.0
    s_m = s[mask] - np.mean(s[mask])
    r_m = r[mask] - np.mean(r[mask])
    denom = np.sqrt(np.sum(s_m**2) * np.sum(r_m**2))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(s_m * r_m) / denom)


def shannon_entropy(probs: np.ndarray) -> np.ndarray:
    """Row-wise Shannon entropy H(p) in nats."""
    p = normalize_probs(probs)
    return -np.sum(p * np.log(p), axis=1)


def jensen_shannon_divergence(
    probs_stack: np.ndarray, weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute epistemic uncertainty via Jensen-Shannon Divergence across M specialists.

    Args:
        probs_stack: shape (M, N, 3)
        weights: optional shape (M,) summing to 1
    Returns:
        jsd: shape (N,)
    """
    stack = np.asarray(probs_stack, dtype=np.float64)
    m = stack.shape[0]
    if weights is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.clip(w, 0.0, None)
        w = w / (w.sum() if w.sum() > 0 else 1.0)

    # Normalize each specialist's probs
    norm_stack = np.stack([normalize_probs(stack[i]) for i in range(m)], axis=0)
    mixture = np.tensordot(w, norm_stack, axes=(0, 0))  # (N, 3)
    h_mix = shannon_entropy(mixture)
    h_indiv = np.stack([shannon_entropy(norm_stack[i]) for i in range(m)], axis=0)  # (M, N)
    avg_h = np.tensordot(w, h_indiv, axes=(0, 0))
    return np.maximum(0.0, h_mix - avg_h)


def compute_net_return(
    probs: np.ndarray,
    realized_ret: np.ndarray,
    confidence_threshold: float = 0.40,
    cost_bps_per_side: float = 5.0,
    gate_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Simulate directional trading with realistic transaction costs & abstention.
    Class 0 = down (-1), Class 1 = flat (0), Class 2 = up (+1).
    """
    p = normalize_probs(probs)
    r = np.nan_to_num(np.asarray(realized_ret, dtype=np.float64), nan=0.0)
    p_down, _, p_up = p[:, 0], p[:, 1], p[:, 2]

    pos = np.zeros(len(r), dtype=np.float64)
    long_cond = (p_up > p_down) & (p_up >= confidence_threshold)
    short_cond = (p_down > p_up) & (p_down >= confidence_threshold)
    pos[long_cond] = 1.0
    pos[short_cond] = -1.0

    if gate_mask is not None:
        pos = np.where(np.asarray(gate_mask, dtype=bool), pos, 0.0)

    turnover = np.abs(np.diff(pos, prepend=0.0))
    cost = turnover * (cost_bps_per_side * 1e-4)
    net_series = pos * r - cost
    cum_ret = float(np.sum(net_series))
    active_trades = int(np.sum(pos != 0))
    return {
        "net_return_pct": cum_ret * 100.0,
        "turnover": float(np.sum(turnover)),
        "active_bars": active_trades,
    }
