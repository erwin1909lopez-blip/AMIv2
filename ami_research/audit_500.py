"""AMI v2.1 — Auditoría integral de los 500 bots existentes (6 categorías, redundancia y complementariedad)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .calibration import CausalTemperatureCalibrator
from .contracts import (
    SpecialistReport,
    compute_net_return,
    directional_ic,
    multiclass_brier_score,
    multiclass_log_loss,
    normalize_probs,
)
from .swarm_500 import FLAGSHIP_BUILDERS, Swarm500Runtime


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Multiclass top-label Expected Calibration Error (ECE)."""
    p = normalize_probs(probs)
    y = np.asarray(y_true, dtype=np.int64)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_financial_metrics(
    probs: np.ndarray,
    realized_ret: np.ndarray,
    confidence_threshold: float = 0.40,
    cost_bps_per_side: float = 5.0,
    gate_mask: Optional[np.ndarray] = None,
    annualization_factor: float = 35040.0,  # 15m bars per year
) -> Dict[str, float]:
    """Compute net return, max drawdown, Sharpe-like ratio, turnover, hit rate and active bars."""
    p = normalize_probs(probs)
    r = np.nan_to_num(np.asarray(realized_ret, dtype=np.float64), nan=0.0)
    p_down, _, p_up = p[:, 0], p[:, 1], p[:, 2]

    pos = np.zeros(len(r), dtype=np.float64)
    pos[(p_up > p_down) & (p_up >= confidence_threshold)] = 1.0
    pos[(p_down > p_up) & (p_down >= confidence_threshold)] = -1.0
    if gate_mask is not None:
        pos = np.where(np.asarray(gate_mask, dtype=bool), pos, 0.0)

    turnover = np.abs(np.diff(pos, prepend=0.0))
    net_series = pos * r - turnover * (cost_bps_per_side * 1e-4)
    equity = np.cumsum(net_series)
    running_max = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    max_dd = float(np.max(running_max - equity)) if len(equity) else 0.0

    active_mask = pos != 0.0
    hit_rate = float(np.mean((pos[active_mask] * r[active_mask]) > 0.0)) if active_mask.any() else 0.0
    std = float(np.std(net_series))
    sharpe = float((np.mean(net_series) / std) * np.sqrt(annualization_factor)) if std > 1e-12 else 0.0

    return {
        "net_return_pct": float(np.sum(net_series) * 100.0),
        "max_drawdown_pct": max_dd * 100.0,
        "sharpe_like": sharpe,
        "turnover": float(np.sum(turnover)),
        "active_bars": int(active_mask.sum()),
        "active_pct": float(active_mask.mean() * 100.0) if len(r) else 0.0,
        "hit_rate": hit_rate,
    }


def _directional_signal(report: SpecialistReport) -> np.ndarray:
    """Scalar directional conviction P(up) - P(down) for correlation/redundancy analysis."""
    return report.probs[:, 2] - report.probs[:, 0]


def _safe_corr_matrix(signals: np.ndarray) -> np.ndarray:
    """Fast vectorized Pearson correlation matrix for shape (M, N)."""
    s = signals - np.mean(signals, axis=1, keepdims=True)
    norms = np.sqrt(np.sum(s**2, axis=1, keepdims=True))
    s_norm = np.where(norms > 1e-12, s / np.where(norms > 1e-12, norms, 1.0), 0.0)
    corr = s_norm @ s_norm.T
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def audit_swarm_500(
    datasets: Dict[str, pd.DataFrame],
    primary_key: str,
    purge_gap: int = 5,
    redundancy_threshold: float = 0.90,
    max_pairs: int = 100,
) -> Dict[str, object]:
    """
    Audit all 500 bots across one or more causal OHLCV datasets.

    Splits each dataset strictly chronologically:
      inner_train (55%) | purge | cal_val (20%) | purge | eval_val (25%)
    Returns comprehensive 6-category scorecard, redundancy pairs, complementary pairs,
    department leaderboards, and correlation matrix across departments.
    """
    primary_df = datasets[primary_key]
    n = len(primary_df)
    i_train_end = int(n * 0.55)
    i_cal_start = i_train_end + purge_gap
    i_cal_end = int(n * 0.75)
    i_eval_start = i_cal_end + purge_gap

    p_train = primary_df.iloc[:i_train_end].reset_index(drop=True)
    p_cal = primary_df.iloc[i_cal_start:i_cal_end].reset_index(drop=True)
    p_eval = primary_df.iloc[i_eval_start:].reset_index(drop=True)
    y_cal = p_cal["target_cls"].to_numpy(dtype=np.int64)
    y_eval = p_eval["target_cls"].to_numpy(dtype=np.int64)
    r_eval = p_eval["target_ret"].to_numpy(dtype=np.float64)
    reg_eval = p_eval["regime"].to_numpy(dtype=np.int64)

    runtime = Swarm500Runtime(n_bots=500)
    bots = runtime.bots
    m = len(bots)

    fit_ms_list = np.zeros(m, dtype=np.float64)
    pred_ms_list = np.zeros(m, dtype=np.float64)
    reports_cal: List[SpecialistReport] = []
    reports_eval: List[SpecialistReport] = []
    cal_eval_reports: List[SpecialistReport] = []
    cal_temps = np.ones(m, dtype=np.float64)
    cal_lams = np.zeros(m, dtype=np.float64)

    for idx, bot in enumerate(bots):
        t0 = time.perf_counter()
        bot.fit(p_train)
        fit_ms_list[idx] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        rep_c = bot.predict(p_cal)
        rep_e = bot.predict(p_eval)
        pred_ms_list[idx] = (time.perf_counter() - t1) * 1000.0

        reports_cal.append(rep_c)
        reports_eval.append(rep_e)

        cal = CausalTemperatureCalibrator(max_lambda_prior=0.40).fit(rep_c.probs, y_cal)
        cal_temps[idx] = cal.params_.temperature
        cal_lams[idx] = cal.params_.lambda_prior
        cal_eval_reports.append(cal.transform_report(rep_e))

    # Cross-market robustness across all provided series
    cross_briers: Dict[str, np.ndarray] = {}
    for key, sdf in datasets.items():
        if key == primary_key:
            cross_briers[key] = np.array(
                [multiclass_brier_score(y_eval, r.probs) for r in cal_eval_reports],
                dtype=np.float64,
            )
            continue
        sn = len(sdf)
        s_tr_end = int(sn * 0.55)
        s_c_st = s_tr_end + purge_gap
        s_c_end = int(sn * 0.75)
        s_e_st = s_c_end + purge_gap
        s_tr = sdf.iloc[:s_tr_end].reset_index(drop=True)
        s_c = sdf.iloc[s_c_st:s_c_end].reset_index(drop=True)
        s_e = sdf.iloc[s_e_st:].reset_index(drop=True)
        sy_c = s_c["target_cls"].to_numpy(dtype=np.int64)
        sy_e = s_e["target_cls"].to_numpy(dtype=np.int64)
        sr_rt = Swarm500Runtime(n_bots=500)
        b_arr = np.zeros(m, dtype=np.float64)
        for idx, b in enumerate(sr_rt.bots):
            b.fit(s_tr)
            rc = b.predict(s_c)
            re = b.predict(s_e)
            cal = CausalTemperatureCalibrator(max_lambda_prior=0.40).fit(rc.probs, sy_c)
            b_arr[idx] = multiclass_brier_score(sy_e, cal.transform(re.probs))
        cross_briers[key] = b_arr

    series_brier_mat = np.column_stack([cross_briers[k] for k in sorted(cross_briers.keys())])  # (500, S)
    mean_cross_brier = np.mean(series_brier_mat, axis=1)
    std_cross_brier = np.std(series_brier_mat, axis=1)
    worst_cross_brier = np.max(series_brier_mat, axis=1)

    # Vectorized signal correlation matrix (500 x 500) on primary eval set
    sig_mat = np.stack([_directional_signal(r) for r in cal_eval_reports], axis=0)
    corr_mat = _safe_corr_matrix(sig_mat)
    abs_corr_mat = np.abs(corr_mat)

    depts = [b.metadata["department"] if hasattr(b, "metadata") and "department" in b.metadata else getattr(b, "department", b.bot_id.split("-")[0]) for b in bots]
    short_ids = [getattr(b, "short_id", b.bot_id.split("_")[0]) for b in bots]
    bot_ids = [b.bot_id for b in bots]

    # Department indices & LOO marginal contribution inside department
    dept_to_idx: Dict[str, List[int]] = {}
    for i, d in enumerate(depts):
        dept_to_idx.setdefault(d, []).append(i)

    prob_stack = np.stack([r.probs for r in cal_eval_reports], axis=0)  # (500, N, 3)
    dept_brier_full: Dict[str, float] = {}
    dept_mean_probs: Dict[str, np.ndarray] = {}
    loo_gain = np.zeros(m, dtype=np.float64)
    for d, idxs in dept_to_idx.items():
        d_stack = prob_stack[idxs]  # (K, N, 3)
        d_sum = np.sum(d_stack, axis=0)
        k = len(idxs)
        full_p = d_sum / k
        dept_mean_probs[d] = full_p
        full_b = multiclass_brier_score(y_eval, full_p)
        dept_brier_full[d] = full_b
        for i in idxs:
            without_p = (d_sum - prob_stack[i]) / max(k - 1, 1)
            without_b = multiclass_brier_score(y_eval, without_p)
            # Positive = keeping this bot IMPROVES (lowers) department Brier
            loo_gain[i] = without_b - full_b

    # Per-department correlation heatmap (10 x 10)
    dept_names = sorted(dept_to_idx.keys())
    dept_sigs = np.stack([dept_mean_probs[d][:, 2] - dept_mean_probs[d][:, 0] for d in dept_names], axis=0)
    dept_corr_df = pd.DataFrame(_safe_corr_matrix(dept_sigs), index=dept_names, columns=dept_names)

    # Assemble per-bot audit table
    rows: List[Dict[str, object]] = []
    for i in range(m):
        rep_raw = reports_eval[i]
        rep_cal = cal_eval_reports[i]
        b_raw = multiclass_brier_score(y_eval, rep_raw.probs)
        b_cal = multiclass_brier_score(y_eval, rep_cal.probs)
        ll_raw = multiclass_log_loss(y_eval, rep_raw.probs)
        ll_cal = multiclass_log_loss(y_eval, rep_cal.probs)
        ece_raw = compute_ece(y_eval, rep_raw.probs)
        ece_cal = compute_ece(y_eval, rep_cal.probs)
        ic = directional_ic(_directional_signal(rep_cal), r_eval)
        fin = compute_financial_metrics(rep_cal.probs, r_eval, confidence_threshold=0.38, cost_bps_per_side=5.0)

        # Regime-specific Briers
        reg_b = {}
        for rv in [0, 1, 2]:
            rmask = reg_eval == rv
            reg_b[rv] = multiclass_brier_score(y_eval[rmask], rep_cal.probs[rmask]) if rmask.sum() >= 10 else b_cal
        reg_spread = float(max(reg_b.values()) - min(reg_b.values()))

        # Redundancy within department & globally
        d_idxs = [j for j in dept_to_idx[depts[i]] if j != i]
        avg_dept_corr = float(np.mean(abs_corr_mat[i, d_idxs])) if d_idxs else 0.0
        other_mask = np.ones(m, dtype=bool)
        other_mask[i] = False
        max_other_idx = int(np.argmax(np.where(other_mask, abs_corr_mat[i], -1.0)))
        max_abs_corr = float(abs_corr_mat[i, max_other_idx])

        # Compute efficiency: quality margin above uniform baseline (0.6667) vs log latency
        lat_total = float(fit_ms_list[i] + pred_ms_list[i])
        eff_score = float(((0.675 - b_cal) * 1000.0) / max(np.log1p(lat_total), 0.5))

        rows.append(
            {
                "bot_id": bot_ids[i],
                "short_id": short_ids[i],
                "department": depts[i],
                "family": bots[i].family,
                "is_flagship": short_ids[i] in FLAGSHIP_BUILDERS,
                # Precisión
                "brier_raw": b_raw,
                "brier_cal": b_cal,
                "logloss_raw": ll_raw,
                "logloss_cal": ll_cal,
                "directional_ic": ic,
                "hit_rate": fin["hit_rate"],
                # Calibración
                "ece_raw": ece_raw,
                "ece_cal": ece_cal,
                "cal_temp": float(cal_temps[i]),
                "cal_lambda": float(cal_lams[i]),
                "cal_gain": b_raw - b_cal,
                # Robustez
                "brier_cross_mean": float(mean_cross_brier[i]),
                "brier_cross_std": float(std_cross_brier[i]),
                "brier_cross_worst": float(worst_cross_brier[i]),
                "net_return_pct": fin["net_return_pct"],
                "max_drawdown_pct": fin["max_drawdown_pct"],
                "sharpe_like": fin["sharpe_like"],
                "active_bars": fin["active_bars"],
                # Adaptabilidad
                "brier_reg0_lowvol": reg_b[0],
                "brier_reg1_trend": reg_b[1],
                "brier_reg2_highvol": reg_b[2],
                "regime_spread": reg_spread,
                # Eficiencia
                "fit_ms": float(fit_ms_list[i]),
                "pred_ms": float(pred_ms_list[i]),
                "total_ms": lat_total,
                "efficiency_score": eff_score,
                # Originalidad
                "avg_dept_abs_corr": avg_dept_corr,
                "max_abs_corr": max_abs_corr,
                "most_similar_bot": bot_ids[max_other_idx],
                "marginal_loo_x1000": float(loo_gain[i] * 1000.0),
                "is_redundant": bool(max_abs_corr >= redundancy_threshold),
            }
        )

    audit_df = pd.DataFrame(rows)

    # Normalized 6-category scores within department (higher = better, 0..100)
    def _pct_rank(s: pd.Series, ascending: bool = True) -> pd.Series:
        return s.rank(pct=True, ascending=ascending) * 100.0

    audit_df["score_precision"] = 0.7 * _pct_rank(audit_df["brier_cal"], ascending=False) + 0.3 * _pct_rank(audit_df["directional_ic"], ascending=True)
    audit_df["score_calibration"] = 0.6 * _pct_rank(audit_df["ece_cal"], ascending=False) + 0.4 * _pct_rank(audit_df["brier_cal"], ascending=False)
    audit_df["score_robustness"] = 0.5 * _pct_rank(audit_df["brier_cross_worst"], ascending=False) + 0.3 * _pct_rank(audit_df["brier_cross_std"], ascending=False) + 0.2 * _pct_rank(audit_df["max_drawdown_pct"], ascending=False)
    audit_df["score_adaptability"] = 0.6 * _pct_rank(audit_df["regime_spread"], ascending=False) + 0.4 * _pct_rank(audit_df["brier_reg2_highvol"], ascending=False)
    audit_df["score_efficiency"] = _pct_rank(audit_df["efficiency_score"], ascending=True)
    audit_df["score_originality"] = 0.6 * _pct_rank(audit_df["avg_dept_abs_corr"], ascending=False) + 0.4 * _pct_rank(audit_df["marginal_loo_x1000"], ascending=True)
    audit_df["score_overall"] = audit_df[
        [
            "score_precision",
            "score_calibration",
            "score_robustness",
            "score_adaptability",
            "score_efficiency",
            "score_originality",
        ]
    ].mean(axis=1)
    audit_df["dept_rank"] = audit_df.groupby("department")["score_overall"].rank(ascending=False, method="min").astype(int)

    # Diagnostic tag (guides hypothesis-driven evolution!)
    brier_q70 = float(audit_df["brier_cal"].quantile(0.70))
    ece_q75 = float(audit_df["ece_raw"].quantile(0.75))
    reg_q75 = float(audit_df["regime_spread"].quantile(0.75))

    def _diagnose(row: pd.Series) -> str:
        flags = []
        if row["brier_cal"] >= brier_q70:
            flags.append("weak")
        if row["ece_raw"] >= ece_q75 or row["cal_gain"] > 0.015:
            flags.append("miscalibrated")
        if row["is_redundant"]:
            flags.append("redundant")
        if row["regime_spread"] >= reg_q75:
            flags.append("regime_fragile")
        if not flags:
            return "strong_diverse"
        return "+".join(flags)

    audit_df["diagnosis"] = audit_df.apply(_diagnose, axis=1)

    # Extract top redundant pairs
    red_pairs: List[Dict[str, object]] = []
    for i in range(m):
        for j in range(i + 1, m):
            c = float(abs_corr_mat[i, j])
            if c >= redundancy_threshold:
                red_pairs.append(
                    {
                        "bot_a": bot_ids[i],
                        "dept_a": depts[i],
                        "bot_b": bot_ids[j],
                        "dept_b": depts[j],
                        "corr": float(corr_mat[i, j]),
                        "abs_corr": c,
                        "same_dept": depts[i] == depts[j],
                    }
                )
    red_df = pd.DataFrame(red_pairs).sort_values("abs_corr", ascending=False).head(max_pairs) if red_pairs else pd.DataFrame(
        columns=["bot_a", "dept_a", "bot_b", "dept_b", "corr", "abs_corr", "same_dept"]
    )

    # Extract top complementary cross-department pairs (top 35 bots screened -> fast)
    top_idxs = audit_df.nsmallest(35, "brier_cal").index.to_numpy()
    comp_pairs: List[Dict[str, object]] = []
    for a_pos in range(len(top_idxs)):
        i = int(top_idxs[a_pos])
        for b_pos in range(a_pos + 1, len(top_idxs)):
            j = int(top_idxs[b_pos])
            if depts[i] == depts[j]:
                continue
            ac = float(abs_corr_mat[i, j])
            if ac > 0.65:
                continue
            blend_b = multiclass_brier_score(y_eval, 0.5 * (prob_stack[i] + prob_stack[j]))
            best_single = min(float(audit_df.loc[i, "brier_cal"]), float(audit_df.loc[j, "brier_cal"]))
            comp_pairs.append(
                {
                    "bot_a": bot_ids[i],
                    "dept_a": depts[i],
                    "bot_b": bot_ids[j],
                    "dept_b": depts[j],
                    "abs_corr": ac,
                    "blend_brier": blend_b,
                    "best_single_brier": best_single,
                    "synergy_gain_x1000": (best_single - blend_b) * 1000.0,
                }
            )
    comp_df = (
        pd.DataFrame(comp_pairs).sort_values("synergy_gain_x1000", ascending=False).head(max_pairs)
        if comp_pairs
        else pd.DataFrame(
            columns=["bot_a", "dept_a", "bot_b", "dept_b", "abs_corr", "blend_brier", "best_single_brier", "synergy_gain_x1000"]
        )
    )

    # Department summary leaderboard
    dept_lb = (
        audit_df.groupby("department")
        .agg(
            n_bots=("bot_id", "count"),
            brier_raw_mean=("brier_raw", "mean"),
            brier_cal_mean=("brier_cal", "mean"),
            brier_cal_best=("brier_cal", "min"),
            ece_raw_mean=("ece_raw", "mean"),
            ece_cal_mean=("ece_cal", "mean"),
            avg_dept_abs_corr=("avg_dept_abs_corr", "mean"),
            n_redundant=("is_redundant", "sum"),
            total_ms_mean=("total_ms", "mean"),
            score_overall_mean=("score_overall", "mean"),
        )
        .reset_index()
    )
    dept_lb["dept_ensemble_brier"] = dept_lb["department"].map(dept_brier_full)
    dept_lb = dept_lb.sort_values("dept_ensemble_brier")

    return {
        "audit_df": audit_df,
        "dept_leaderboard": dept_lb,
        "redundancy_pairs_df": red_df,
        "complementary_pairs_df": comp_df,
        "dept_corr_df": dept_corr_df,
        "total_redundant_pairs": len(red_pairs),
        "primary_key": primary_key,
        "series_keys": sorted(datasets.keys()),
    }
