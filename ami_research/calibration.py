"""EXP-05v2: Calibración causal por especialista, Simplex Stacking y Online BMA + Consensus Gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import minimize

from .collective import CollectiveOutput, _stack_probs
from .contracts import (
    EPS,
    SpecialistReport,
    jensen_shannon_divergence,
    multiclass_brier_score,
    normalize_probs,
)


def _apply_temp_and_shrink(
    probs: np.ndarray,
    temperature: float,
    lam_prior: float,
    prior: np.ndarray,
) -> np.ndarray:
    p = normalize_probs(probs)
    log_p = np.log(np.clip(p, EPS, 1.0)) / max(temperature, 0.1)
    log_p -= np.max(log_p, axis=1, keepdims=True)
    p_t = np.exp(log_p)
    p_t /= np.sum(p_t, axis=1, keepdims=True)
    out = (1.0 - lam_prior) * p_t + lam_prior * prior[None, :]
    return normalize_probs(out)


@dataclass
class CalibratorParams:
    temperature: float = 1.0
    lambda_prior: float = 0.0
    prior: Optional[np.ndarray] = None


class CausalTemperatureCalibrator:
    """
    Causal post-hoc calibrator fitted strictly on cal_val:
      - Temperature scaling T >= 0.3
      - Optional regularized prior shrinkage lambda_prior in [0, max_lambda_prior]
      - Setting max_lambda_prior=0.0 gives pure temperature-only calibration (useful on 5m).
    """

    def __init__(
        self,
        max_lambda_prior: float = 0.45,
        l2_lambda_reg: float = 0.002,
    ) -> None:
        self.max_lambda_prior = float(np.clip(max_lambda_prior, 0.0, 0.98))
        self.l2_lambda_reg = float(l2_lambda_reg)
        self.params_ = CalibratorParams(temperature=1.0, lambda_prior=0.0, prior=np.full(3, 1.0 / 3.0))

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "CausalTemperatureCalibrator":
        p = normalize_probs(probs_cal)
        y = np.asarray(y_cal, dtype=np.int64)
        counts = np.bincount(y, minlength=3).astype(np.float64) + 1.0
        prior = counts / counts.sum()

        if self.max_lambda_prior <= 1e-6:
            def obj_t(x: np.ndarray) -> float:
                t_val = float(x[0])
                p_c = _apply_temp_and_shrink(p, t_val, 0.0, prior)
                return multiclass_brier_score(y, p_c) + 0.0005 * ((t_val - 1.0) ** 2)

            res = minimize(obj_t, x0=np.array([1.2]), bounds=[(0.4, 6.0)], method="L-BFGS-B")
            self.params_ = CalibratorParams(temperature=float(res.x[0]), lambda_prior=0.0, prior=prior)
            return self

        def obj(x: np.ndarray) -> float:
            t_val, lam = float(x[0]), float(x[1])
            p_c = _apply_temp_and_shrink(p, t_val, lam, prior)
            return (
                multiclass_brier_score(y, p_c)
                + self.l2_lambda_reg * (lam**2)
                + 0.0005 * ((t_val - 1.0) ** 2)
            )

        res = minimize(
            obj,
            x0=np.array([1.2, min(0.15, self.max_lambda_prior * 0.5)]),
            bounds=[(0.4, 6.0), (0.0, self.max_lambda_prior)],
            method="L-BFGS-B",
        )
        self.params_ = CalibratorParams(
            temperature=float(res.x[0]),
            lambda_prior=float(res.x[1]),
            prior=prior,
        )
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        prior = self.params_.prior if self.params_.prior is not None else np.full(3, 1.0 / 3.0)
        return _apply_temp_and_shrink(
            probs,
            temperature=self.params_.temperature,
            lam_prior=self.params_.lambda_prior,
            prior=prior,
        )

    def transform_report(self, report: SpecialistReport) -> SpecialistReport:
        cal_probs = self.transform(report.probs)
        return SpecialistReport(
            bot_id=report.bot_id,
            family=report.family,
            probs=cal_probs,
            expected_return=report.expected_return,
            uncertainty=report.uncertainty,
            regime=report.regime,
            metadata={
                **report.metadata,
                "calibrated": True,
                "temperature": self.params_.temperature,
                "lambda_prior": self.params_.lambda_prior,
            },
        )


class SimplexStacker:
    """Convex simplex stacking over calibrated specialist reports fitted on meta_val."""

    def __init__(self, l2_uniform_reg: float = 0.01) -> None:
        self.l2_uniform_reg = float(l2_uniform_reg)
        self.weights_: Optional[np.ndarray] = None

    def fit(self, reports_meta: List[SpecialistReport], y_meta: np.ndarray) -> "SimplexStacker":
        stack = _stack_probs(reports_meta)  # (M, N, 3)
        m = stack.shape[0]
        y = np.asarray(y_meta, dtype=np.int64)
        u = np.full(m, 1.0 / m, dtype=np.float64)

        def obj(w: np.ndarray) -> float:
            mix = np.tensordot(w, stack, axes=(0, 0))
            return multiclass_brier_score(y, mix) + self.l2_uniform_reg * float(np.sum((w - u) ** 2))

        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0)] * m
        res = minimize(obj, x0=u.copy(), bounds=bounds, constraints=cons, method="SLSQP")
        w = np.clip(res.x if res.success else u, 0.0, None)
        self.weights_ = w / (w.sum() if w.sum() > 0 else 1.0)
        return self

    def predict(self, reports_test: List[SpecialistReport]) -> CollectiveOutput:
        stack = _stack_probs(reports_test)
        m, n, _ = stack.shape
        w = self.weights_ if self.weights_ is not None else np.full(m, 1.0 / m)
        probs = normalize_probs(np.tensordot(w, stack, axes=(0, 0)))
        jsd = jensen_shannon_divergence(stack, w)
        return CollectiveOutput("AMI_CAL_simplex_stack", probs, np.ones(n, dtype=bool), jsd, w)


class OnlineBMA:
    """
    Causal Online Bayesian Model Averaging + Jensen-Shannon consensus gating.
    Initializes posterior weights on meta_val and updates causally on test_df.
    """

    def __init__(
        self,
        decay: float = 0.96,
        jsd_quantile: float = 0.70,
        prior_strength: float = 0.25,
    ) -> None:
        self.decay = float(decay)
        self.jsd_quantile = float(jsd_quantile)
        self.prior_strength = float(prior_strength)
        self.init_log_weights_: Optional[np.ndarray] = None
        self.jsd_thresh_: float = 0.05

    def fit(self, reports_meta: List[SpecialistReport], y_meta: np.ndarray) -> "OnlineBMA":
        stack = _stack_probs(reports_meta)
        m, n, _ = stack.shape
        y = np.asarray(y_meta, dtype=np.int64)
        log_w = np.zeros(m, dtype=np.float64)
        for t in range(n):
            p_y = np.clip(stack[:, t, y[t]], EPS, 1.0)
            log_w = self.decay * log_w + np.log(p_y) * self.prior_strength
        log_w -= np.max(log_w)
        self.init_log_weights_ = log_w

        w_init = np.exp(log_w)
        w_init /= w_init.sum()
        jsd_meta = jensen_shannon_divergence(stack, w_init)
        self.jsd_thresh_ = float(np.quantile(jsd_meta, self.jsd_quantile))
        return self

    def predict_online(
        self,
        reports_test: List[SpecialistReport],
        y_test: np.ndarray,
    ) -> CollectiveOutput:
        stack = _stack_probs(reports_test)
        m, n, _ = stack.shape
        y = np.asarray(y_test, dtype=np.int64)
        log_w = (
            self.init_log_weights_.copy()
            if self.init_log_weights_ is not None
            else np.zeros(m, dtype=np.float64)
        )

        probs_out = np.zeros((n, 3), dtype=np.float64)
        jsd_out = np.zeros(n, dtype=np.float64)
        w_hist = np.zeros((n, m), dtype=np.float64)

        for t in range(n):
            lw = log_w - np.max(log_w)
            w = np.exp(lw)
            w /= w.sum()
            w_hist[t] = w

            mix = w @ stack[:, t, :]
            probs_out[t] = mix
            jsd_out[t] = float(jensen_shannon_divergence(stack[:, t : t + 1, :], w)[0])

            # Causal Bayesian update after observing y[t]
            p_y = np.clip(stack[:, t, y[t]], EPS, 1.0)
            log_w = self.decay * log_w + np.log(p_y)

        gate_mask = jsd_out <= self.jsd_thresh_
        probs_out = normalize_probs(probs_out)
        return CollectiveOutput("AMI_CAL_consensus_bma", probs_out, gate_mask, jsd_out, w_hist.mean(axis=0))
