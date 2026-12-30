"""AMI v2.1 — Inteligencia Colectiva Dinámica (poda por redundancia, pesos por régimen y gating adaptativo)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .audit_500 import compute_ece, compute_financial_metrics, _safe_corr_matrix
from .contracts import (
    SpecialistReport,
    jensen_shannon_divergence,
    multiclass_brier_score,
    multiclass_log_loss,
    normalize_probs,
)


def _group_by_department(reports: List[SpecialistReport]) -> Dict[str, List[SpecialistReport]]:
    by_dept: Dict[str, List[SpecialistReport]] = {}
    for rep in reports:
        dept = rep.metadata.get("department") or rep.bot_id.split("-")[0]
        by_dept.setdefault(dept, []).append(rep)
    return by_dept


def aggregate_departments(reports: List[SpecialistReport]) -> List[SpecialistReport]:
    by_dept = _group_by_department(reports)
    dept_reports: List[SpecialistReport] = []
    for dept in sorted(by_dept.keys()):
        reps = by_dept[dept]
        probs = normalize_probs(np.mean(np.stack([r.probs for r in reps], axis=0), axis=0))
        mu = np.mean(np.stack([r.expected_return for r in reps], axis=0), axis=0)
        unc = np.mean(np.stack([r.uncertainty for r in reps], axis=0), axis=0)
        dept_reports.append(
            SpecialistReport(
                bot_id=f"DEPT-{dept}",
                family="department_aggregate",
                probs=probs,
                expected_return=mu,
                uncertainty=unc,
                regime=reps[0].regime,
                metadata={"department": dept, "n_bots": len(reps)},
            )
        )
    return dept_reports


def select_diverse_specialists(
    reports_meta: List[SpecialistReport],
    y_meta: np.ndarray,
    k_total: int = 30,
    max_per_dept: int = 5,
    max_abs_corr: float = 0.85,
) -> Tuple[List[int], Dict[str, int]]:
    """
    Greedy information-theoretic pruning fitted STRICTLY on meta_val:
      - Ranks specialists by Brier score on meta_val
      - Rejects redundant clones whose |corr| to an already selected specialist > max_abs_corr
      - Caps max_per_dept so multiple departments cooperate instead of collapsing into one family
    """
    m = len(reports_meta)
    briers = np.array([multiclass_brier_score(y_meta, r.probs) for r in reports_meta], dtype=np.float64)
    sigs = np.stack([r.probs[:, 2] - r.probs[:, 0] for r in reports_meta], axis=0)
    abs_corr = np.abs(_safe_corr_matrix(sigs))

    order = np.argsort(briers)
    selected: List[int] = []
    dept_counts: Dict[str, int] = {}

    for idx in order:
        i = int(idx)
        dept = reports_meta[i].metadata.get("department") or reports_meta[i].bot_id.split("-")[0]
        if dept_counts.get(dept, 0) >= max_per_dept:
            continue
        if selected and float(np.max(abs_corr[i, selected])) > max_abs_corr:
            continue
        selected.append(i)
        dept_counts[dept] = dept_counts.get(dept, 0) + 1
        if len(selected) >= k_total:
            break

    # Fallback if correlation cap was too strict
    if len(selected) < min(10, m):
        for idx in order:
            i = int(idx)
            if i not in selected:
                selected.append(i)
            if len(selected) >= min(10, m):
                break
    return selected, dept_counts


def _fit_simplex_weights(stack: np.ndarray, y: np.ndarray, l2_reg: float = 0.03) -> np.ndarray:
    m = stack.shape[0]
    u = np.full(m, 1.0 / m, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        mix = np.tensordot(w, stack, axes=(0, 0))
        return multiclass_brier_score(y, mix) + l2_reg * float(np.sum((w - u) ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * m
    res = minimize(obj, x0=u.copy(), bounds=bounds, constraints=cons, method="SLSQP")
    w = np.clip(res.x if res.success else u, 0.0, None)
    return w / (w.sum() if w.sum() > 0 else 1.0)


class RegimeAwareDynamicStacker:
    """Learns global + per-regime convex simplex weights strictly on meta_val."""

    def __init__(self, l2_uniform_reg: float = 0.04, min_regime_bars: int = 35) -> None:
        self.l2_uniform_reg = l2_uniform_reg
        self.min_regime_bars = min_regime_bars
        self.global_weights_: Optional[np.ndarray] = None
        self.regime_weights_: Dict[int, np.ndarray] = {}
        self.specialist_ids_: List[str] = []

    def fit(self, reports_meta: List[SpecialistReport], y_meta: np.ndarray, reg_meta: np.ndarray) -> "RegimeAwareDynamicStacker":
        stack = np.stack([normalize_probs(r.probs) for r in reports_meta], axis=0)
        self.specialist_ids_ = [r.bot_id for r in reports_meta]
        self.global_weights_ = _fit_simplex_weights(stack, y_meta, l2_reg=self.l2_uniform_reg)
        self.regime_weights_ = {}
        for rv in [0, 1, 2]:
            mask = reg_meta == rv
            if mask.sum() >= self.min_regime_bars:
                w_r = _fit_simplex_weights(stack[:, mask, :], y_meta[mask], l2_reg=self.l2_uniform_reg * 1.5)
                # Shrink slightly toward global weights for stability
                self.regime_weights_[rv] = 0.65 * w_r + 0.35 * self.global_weights_
            else:
                self.regime_weights_[rv] = self.global_weights_.copy()
        return self

    def predict(
        self,
        reports_test: List[SpecialistReport],
        reg_test: np.ndarray,
        use_regime_weights: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        stack = np.stack([normalize_probs(r.probs) for r in reports_test], axis=0)
        m, n, _ = stack.shape
        g_w = self.global_weights_ if self.global_weights_ is not None else np.full(m, 1.0 / m)
        if not use_regime_weights:
            probs = normalize_probs(np.tensordot(g_w, stack, axes=(0, 0)))
            jsd = jensen_shannon_divergence(stack, g_w)
            return probs, jsd

        probs = np.zeros((n, 3), dtype=np.float64)
        jsd = np.zeros(n, dtype=np.float64)
        for rv in [0, 1, 2]:
            mask = reg_test == rv
            if not mask.any():
                continue
            w = self.regime_weights_.get(rv, g_w)
            sub = stack[:, mask, :]
            probs[mask] = normalize_probs(np.tensordot(w, sub, axes=(0, 0)))
            jsd[mask] = jensen_shannon_divergence(sub, w)
        return probs, jsd


def evaluate_collective_strategies(
    meta_reports_v20: List[SpecialistReport],
    meta_reports_v21: List[SpecialistReport],
    oos_raw_reports_v20: List[SpecialistReport],
    oos_reports_v20: List[SpecialistReport],
    oos_reports_v21: List[SpecialistReport],
    y_meta: np.ndarray,
    y_oos: np.ndarray,
    r_oos: np.ndarray,
    reg_meta: np.ndarray,
    reg_oos: np.ndarray,
    cost_bps_per_side: float = 5.0,
) -> Dict[str, object]:
    """Compare fixed v2.0 voting vs evolved v2.1 pruning, regime-conditioned weights & adaptive JSD gating."""
    dept_meta_v20 = aggregate_departments(meta_reports_v20)
    dept_oos_v20 = aggregate_departments(oos_reports_v20)
    dept_meta_v21 = aggregate_departments(meta_reports_v21)
    dept_oos_v21 = aggregate_departments(oos_reports_v21)

    rows: List[Dict[str, object]] = []

    def _record(name: str, probs: np.ndarray, gate_mask: Optional[np.ndarray] = None, conf_thr: float = 0.39) -> None:
        fin = compute_financial_metrics(
            probs, r_oos, confidence_threshold=conf_thr, cost_bps_per_side=cost_bps_per_side, gate_mask=gate_mask
        )
        rows.append(
            {
                "strategy": name,
                "brier_oos": multiclass_brier_score(y_oos, probs),
                "logloss_oos": multiclass_log_loss(y_oos, probs),
                "ece_oos": compute_ece(y_oos, probs),
                "net_return_pct": fin["net_return_pct"],
                "max_drawdown_pct": fin["max_drawdown_pct"],
                "sharpe_like": fin["sharpe_like"],
                "hit_rate": fin["hit_rate"],
                "turnover": fin["turnover"],
                "active_pct": fin["active_pct"],
            }
        )

    # 1. Baseline v2.0 fixed 500 vote (uncalibrated)
    p_v20_raw = np.mean(np.stack([r.probs for r in oos_raw_reports_v20], axis=0), axis=0)
    _record("v2.0_RAW_500_fixed_vote", p_v20_raw)

    # 2. v2.0 calibrated 10-dept equal
    p_v20_dept_eq = np.mean(np.stack([r.probs for r in dept_oos_v20], axis=0), axis=0)
    _record("v2.0_CAL_10dept_equal", p_v20_dept_eq)

    # 3. v2.0 calibrated 10-dept simplex
    st_v20_dept = RegimeAwareDynamicStacker(l2_uniform_reg=0.03).fit(dept_meta_v20, y_meta, reg_meta)
    p_v20_dept_sx, _ = st_v20_dept.predict(dept_oos_v20, reg_oos, use_regime_weights=False)
    _record("v2.0_CAL_10dept_simplex", p_v20_dept_sx)

    # 4. v2.1 evolved 500 calibrated equal
    p_v21_eq = np.mean(np.stack([r.probs for r in oos_reports_v21], axis=0), axis=0)
    _record("v2.1_EVOLVED_500_equal", p_v21_eq)

    # 5. v2.1 evolved 10-dept simplex & regime-dynamic
    st_v21_dept = RegimeAwareDynamicStacker(l2_uniform_reg=0.03).fit(dept_meta_v21, y_meta, reg_meta)
    p_v21_dept_sx, _ = st_v21_dept.predict(dept_oos_v21, reg_oos, use_regime_weights=False)
    p_v21_dept_reg, jsd_v21_dept = st_v21_dept.predict(dept_oos_v21, reg_oos, use_regime_weights=True)
    _record("v2.1_10dept_simplex", p_v21_dept_sx)
    _record("v2.1_10dept_REGIME_dynamic", p_v21_dept_reg)

    # 6. v2.1 Redundancy-Pruned diverse specialists (across all 10 departments)
    sel_idx, dept_counts = select_diverse_specialists(
        meta_reports_v21, y_meta, k_total=30, max_per_dept=5, max_abs_corr=0.85
    )
    pruned_meta = [meta_reports_v21[i] for i in sel_idx]
    pruned_oos = [oos_reports_v21[i] for i in sel_idx]
    p_pruned_eq = np.mean(np.stack([r.probs for r in pruned_oos], axis=0), axis=0)
    _record(f"v2.1_PRUNED_{len(sel_idx)}_diverse_equal", p_pruned_eq)

    st_pruned = RegimeAwareDynamicStacker(l2_uniform_reg=0.05).fit(pruned_meta, y_meta, reg_meta)
    p_pruned_reg, jsd_pruned = st_pruned.predict(pruned_oos, reg_oos, use_regime_weights=True)
    _record(f"v2.1_PRUNED_{len(sel_idx)}_REGIME_dynamic", p_pruned_reg)

    # 7. Adaptive Consensus Gating (ignore consensus when epistemic JSD is elevated!)
    _, jsd_meta_dept = st_v21_dept.predict(dept_meta_v21, reg_meta, use_regime_weights=True)
    jsd_thr = float(np.quantile(jsd_meta_dept, 0.70))
    gate_mask = jsd_v21_dept <= jsd_thr
    _record("v2.1_10dept_REGIME_jsd_gated", p_v21_dept_reg, gate_mask=gate_mask, conf_thr=0.40)

    _, jsd_meta_pruned = st_pruned.predict(pruned_meta, reg_meta, use_regime_weights=True)
    jsd_p_thr = float(np.quantile(jsd_meta_pruned, 0.70))
    gate_p = jsd_pruned <= jsd_p_thr
    _record(f"v2.1_PRUNED_{len(sel_idx)}_REGIME_jsd_gated", p_pruned_reg, gate_mask=gate_p, conf_thr=0.40)

    comp_df = pd.DataFrame(rows).sort_values("brier_oos").reset_index(drop=True)

    # Learned department weights table (Global + Regime 0/1/2)
    dept_names = [r.bot_id for r in dept_meta_v21]
    weight_rows = []
    for d_i, d_name in enumerate(dept_names):
        weight_rows.append(
            {
                "department": d_name,
                "w_global": float(st_v21_dept.global_weights_[d_i]),
                "w_reg0_lowvol": float(st_v21_dept.regime_weights_[0][d_i]),
                "w_reg1_trend": float(st_v21_dept.regime_weights_[1][d_i]),
                "w_reg2_highvol": float(st_v21_dept.regime_weights_[2][d_i]),
            }
        )
    weights_df = pd.DataFrame(weight_rows)

    return {
        "comparison_df": comp_df,
        "dept_regime_weights_df": weights_df,
        "selected_diverse_bots": [meta_reports_v21[i].bot_id for i in sel_idx],
        "selected_dept_counts": dept_counts,
        "jsd_threshold_dept": jsd_thr,
        "jsd_threshold_pruned": jsd_p_thr,
    }
