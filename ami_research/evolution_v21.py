"""AMI v2.1 — Motor Evolutivo para los 500 bots (Champion vs Challenger, 5 mecanismos, DSL extendido)."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .audit_500 import compute_ece, compute_financial_metrics
from .calibration import CausalTemperatureCalibrator
from .contracts import (
    SpecialistReport,
    directional_ic,
    multiclass_brier_score,
    multiclass_log_loss,
    normalize_probs,
)
from .data_intelligence import FEATURE_COLS
from .mutation_engine import ASTNode, MutationEngine, _collect_nodes
from .specialists import BaseSpecialist, _gaussian_to_3class
from .swarm_500 import DEPT_FEATURE_POOLS, DepartmentSpecialist, Swarm500Runtime

# Extended strictly causal feature pool (includes microstructure, liquidity & vol domain features)
ALL_CAUSAL_FEATURES: List[str] = list(
    dict.fromkeys(
        FEATURE_COLS
        + ["clv", "body_ratio", "amihud_illiq", "obv_slope", "parkinson_vol", "vol_of_vol", "downside_vol"]
    )
)

EXT_UNARY_OPS = (
    "neg",
    "abs",
    "tanh",
    "sqrt_abs",
    "sign",
    "log1p_abs",
    "softsign",
    "clip1",
    "sq",
    "ema5",
    "ema20",
    "zscore20_op",
    "diff1_op",
)
EXT_BINARY_OPS = ("add", "sub", "mul", "safe_div", "max2", "min2", "geom_mean")

ALT_ENGINES = ["QNT", "STA", "MIC", "LIQ", "VOL", "MOM", "RSK", "EVO", "MAT", "PRD"]


def eval_ext_ast(node: ASTNode, df: pd.DataFrame) -> np.ndarray:
    """Safely evaluate extended ASTNode with strictly causal rolling/nonlinear operators."""
    n = len(df)
    if node.kind == "feature":
        col = str(node.value)
        if col not in df.columns:
            raise ValueError(f"Unknown feature: {col}")
        return np.nan_to_num(df[col].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if node.kind == "const":
        return np.full(n, float(node.value), dtype=np.float64)
    if node.kind == "unary" and node.left is not None:
        x = eval_ext_ast(node.left, df)
        op = str(node.value)
        if op == "neg":
            return -x
        if op == "abs":
            return np.abs(x)
        if op == "tanh":
            return np.tanh(np.clip(x, -20.0, 20.0))
        if op == "sqrt_abs":
            return np.sqrt(np.abs(x))
        if op == "sign":
            return np.sign(x)
        if op == "log1p_abs":
            return np.log1p(np.abs(x))
        if op == "softsign":
            return x / (1.0 + np.abs(x))
        if op == "clip1":
            return np.clip(x, -1.0, 1.0)
        if op == "sq":
            return np.clip(x, -10.0, 10.0) ** 2
        if op == "ema5":
            return pd.Series(x).ewm(span=5, adjust=False).mean().to_numpy(dtype=np.float64)
        if op == "ema20":
            return pd.Series(x).ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64)
        if op == "zscore20_op":
            s = pd.Series(x)
            mu = s.rolling(20, min_periods=5).mean()
            sd = s.rolling(20, min_periods=5).std().replace(0.0, np.nan)
            return np.nan_to_num(((s - mu) / sd).to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if op == "diff1_op":
            return pd.Series(x).diff(1).fillna(0.0).to_numpy(dtype=np.float64)
        raise ValueError(f"Unsupported unary op: {op}")
    if node.kind == "binary" and node.left is not None and node.right is not None:
        a = eval_ext_ast(node.left, df)
        b = eval_ext_ast(node.right, df)
        op = str(node.value)
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return np.clip(a, -20.0, 20.0) * np.clip(b, -20.0, 20.0)
        if op == "safe_div":
            denom = np.where(np.abs(b) < 1e-5, np.where(b >= 0, 1.0, -1.0), b)
            return np.clip(a / denom, -20.0, 20.0)
        if op == "max2":
            return np.maximum(a, b)
        if op == "min2":
            return np.minimum(a, b)
        if op == "geom_mean":
            return np.sign(a * b) * np.sqrt(np.clip(np.abs(a * b), 0.0, 400.0))
        raise ValueError(f"Unsupported binary op: {op}")
    raise ValueError(f"Invalid AST node: {node.kind}")


def random_ext_ast(
    rng: np.random.Generator,
    feature_pool: Optional[List[str]] = None,
    max_depth: int = 3,
) -> ASTNode:
    pool = feature_pool or ALL_CAUSAL_FEATURES
    if max_depth <= 1 or rng.random() < 0.35:
        if rng.random() < 0.80:
            return ASTNode("feature", str(rng.choice(pool)))
        return ASTNode("const", float(np.round(rng.uniform(-2.0, 2.0), 3)))
    if rng.random() < 0.45:
        return ASTNode("unary", str(rng.choice(EXT_UNARY_OPS)), left=random_ext_ast(rng, pool, max_depth - 1))
    return ASTNode(
        "binary",
        str(rng.choice(EXT_BINARY_OPS)),
        left=random_ext_ast(rng, pool, max_depth - 1),
        right=random_ext_ast(rng, pool, max_depth - 1),
    )


def mutate_ext_ast(
    rng: np.random.Generator,
    parent: ASTNode,
    partner: Optional[ASTNode] = None,
    feature_pool: Optional[List[str]] = None,
) -> ASTNode:
    """Mutate extended AST using parameter/operator/subtree/crossover operators."""
    pool = feature_pool or ALL_CAUSAL_FEATURES
    child = copy.deepcopy(parent)
    mode = str(rng.choice(["op", "subtree", "feature", "crossover", "const"]))
    nodes = _collect_nodes(child)
    if mode == "op":
        u = [n for n in nodes if n.kind == "unary"]
        b = [n for n in nodes if n.kind == "binary"]
        if u and (not b or rng.random() < 0.5):
            u[int(rng.integers(0, len(u)))].value = str(rng.choice(EXT_UNARY_OPS))
        elif b:
            b[int(rng.integers(0, len(b)))].value = str(rng.choice(EXT_BINARY_OPS))
        else:
            child = ASTNode("unary", str(rng.choice(EXT_UNARY_OPS)), left=child)
    elif mode == "feature":
        f_nodes = [n for n in nodes if n.kind == "feature"]
        if f_nodes:
            f_nodes[int(rng.integers(0, len(f_nodes)))].value = str(rng.choice(pool))
    elif mode == "const":
        c_nodes = [n for n in nodes if n.kind == "const"]
        if c_nodes:
            t = c_nodes[int(rng.integers(0, len(c_nodes)))]
            t.value = float(np.clip(float(t.value) * rng.normal(1.0, 0.3) + rng.normal(0.0, 0.15), -5.0, 5.0))
        else:
            child = ASTNode("binary", "mul", child, ASTNode("const", float(np.round(rng.uniform(0.4, 1.6), 3))))
    elif mode == "crossover" and partner is not None:
        op = str(rng.choice(["add", "sub", "safe_div", "max2", "min2", "geom_mean"]))
        child = ASTNode("binary", op, left=child, right=copy.deepcopy(partner))
    else:
        if len(nodes) > 1 and rng.random() < 0.6:
            target = nodes[int(rng.integers(1, len(nodes)))]
            rep = random_ext_ast(rng, pool, max_depth=2)
            target.kind, target.value, target.left, target.right = rep.kind, rep.value, rep.left, rep.right
        else:
            child = ASTNode("unary", str(rng.choice(EXT_UNARY_OPS)), left=child)
    return child


def _validate_ast_complexity(node: ASTNode, max_depth: int = 5, max_nodes: int = 25) -> bool:
    return node.depth() <= max_depth and node.size() <= max_nodes


class EvolvedASTSpecialist(BaseSpecialist):
    """Standalone non-neuronal specialist discovered via the extended causal AST DSL."""

    def __init__(
        self,
        bot_id: str,
        department: str,
        short_id: str,
        node: ASTNode,
        df_t: Optional[float] = 5.0,
        sigma_mult: float = 1.0,
    ) -> None:
        self.bot_id = bot_id
        self.short_id = short_id
        self.department = department
        self.family = f"evo_ast_{department.lower()}"
        self.node = node
        self.df_t = df_t
        self.sigma_mult = sigma_mult
        self.expr_ = node.to_expr()
        self.gain_: float = 0.0
        self.intercept_: float = 0.0
        self.resid_std_: float = 0.002
        self.deadband_: float = 0.0005

    def fit(self, train_df: pd.DataFrame) -> "EvolvedASTSpecialist":
        raw_sig = eval_ext_ast(self.node, train_df)
        raw_sig = np.nan_to_num(raw_sig, nan=0.0, posinf=0.0, neginf=0.0)
        self.sig_mu_ = float(np.mean(raw_sig))
        self.sig_sd_ = float(max(np.std(raw_sig), 1e-6))
        z = np.clip((raw_sig - self.sig_mu_) / self.sig_sd_, -5.0, 5.0)
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        self.deadband_ = float(np.quantile(np.abs(y), 0.33))
        # Ridge-regularized 1D regression for stability
        denom = float(np.sum(z**2)) + 25.0
        self.intercept_ = float(np.mean(y))
        self.gain_ = float(np.clip(np.sum(z * (y - self.intercept_)) / denom, -0.003, 0.003))
        resid = y - (self.intercept_ + self.gain_ * z)
        self.resid_std_ = float(max(np.std(resid), 0.0008))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        raw_sig = eval_ext_ast(self.node, df)
        raw_sig = np.nan_to_num(raw_sig, nan=0.0, posinf=0.0, neginf=0.0)
        z = np.clip((raw_sig - self.sig_mu_) / self.sig_sd_, -5.0, 5.0)
        mu = self.intercept_ + self.gain_ * z
        vol12 = df["vol_12"].to_numpy(dtype=np.float64)
        sigma = np.maximum((0.5 * self.resid_std_ + 0.5 * vol12) * self.sigma_mult, 0.0008)
        probs = _gaussian_to_3class(mu, sigma, self.deadband_, df_t=self.df_t)
        reg = df["regime"].to_numpy(dtype=np.int64)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=reg,
            metadata={"short_id": self.short_id, "department": self.department, "expr": self.expr_},
        )


class AdaptiveRegimeWrapper(BaseSpecialist):
    """
    Adaptive wrapper (Mechanism 5 + hybrid blending):
      - Optionally blends base specialist probabilities with a discovered AST specialist
      - Applies causal per-regime temperature & prior shrinkage fitted strictly on cal_val
    """

    def __init__(
        self,
        base_bot: BaseSpecialist,
        ast_partner: Optional[EvolvedASTSpecialist] = None,
        blend_alpha: float = 0.0,
        per_regime_cal: bool = False,
        mechanism_tag: str = "baseline",
        hypothesis: str = "unchanged",
    ) -> None:
        self.base_bot = base_bot
        self.ast_partner = ast_partner
        self.blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        self.per_regime_cal = per_regime_cal
        self.mechanism_tag = mechanism_tag
        self.hypothesis = hypothesis
        self.bot_id = base_bot.bot_id
        self.short_id = getattr(base_bot, "short_id", base_bot.bot_id.split("_")[0])
        self.department = getattr(base_bot, "department", self.short_id.split("-")[0])
        self.family = base_bot.family if ast_partner is None else f"{base_bot.family}+ast"
        self.global_cal_: Optional[CausalTemperatureCalibrator] = None
        self.regime_cals_: Dict[int, CausalTemperatureCalibrator] = {}

    def fit(self, train_df: pd.DataFrame) -> "AdaptiveRegimeWrapper":
        if self.blend_alpha < 1.0:
            self.base_bot.fit(train_df)
        if self.ast_partner is not None and self.blend_alpha > 0.0:
            self.ast_partner.fit(train_df)
        return self

    def _raw_predict(self, df: pd.DataFrame) -> SpecialistReport:
        if self.ast_partner is None or self.blend_alpha <= 0.0:
            return self.base_bot.predict(df)
        if self.blend_alpha >= 1.0:
            return self.ast_partner.predict(df)
        r_base = self.base_bot.predict(df)
        r_ast = self.ast_partner.predict(df)
        probs = normalize_probs((1.0 - self.blend_alpha) * r_base.probs + self.blend_alpha * r_ast.probs)
        mu = (1.0 - self.blend_alpha) * r_base.expected_return + self.blend_alpha * r_ast.expected_return
        unc = (1.0 - self.blend_alpha) * r_base.uncertainty + self.blend_alpha * r_ast.uncertainty
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=unc,
            regime=r_base.regime,
            metadata={
                "short_id": self.short_id,
                "department": self.department,
                "expr": self.ast_partner.expr_,
                "blend_alpha": self.blend_alpha,
            },
        )

    def fit_calibrator(self, cal_df: pd.DataFrame, y_cal: np.ndarray) -> "AdaptiveRegimeWrapper":
        raw_c = self._raw_predict(cal_df)
        self.global_cal_ = CausalTemperatureCalibrator(max_lambda_prior=0.45).fit(raw_c.probs, y_cal)
        self.regime_cals_ = {}
        if self.per_regime_cal:
            reg = cal_df["regime"].to_numpy(dtype=np.int64)
            for rv in [0, 1, 2]:
                mask = reg == rv
                if mask.sum() >= 35:
                    self.regime_cals_[rv] = CausalTemperatureCalibrator(max_lambda_prior=0.50).fit(
                        raw_c.probs[mask], y_cal[mask]
                    )
        return self

    def predict(self, df: pd.DataFrame, calibrated: bool = True) -> SpecialistReport:
        rep = self._raw_predict(df)
        if not calibrated or self.global_cal_ is None:
            return rep
        if not self.per_regime_cal or not self.regime_cals_:
            return self.global_cal_.transform_report(rep)
        reg = df["regime"].to_numpy(dtype=np.int64)
        out_probs = self.global_cal_.transform(rep.probs)
        for rv, rcal in self.regime_cals_.items():
            mask = reg == rv
            if mask.any():
                out_probs[mask] = rcal.transform(rep.probs[mask])
        return SpecialistReport(
            bot_id=rep.bot_id,
            family=rep.family,
            probs=normalize_probs(out_probs),
            expected_return=rep.expected_return,
            uncertainty=rep.uncertainty,
            regime=rep.regime,
            metadata={**rep.metadata, "calibrated": True, "per_regime_cal": True},
        )


def _clone_parametric_dept(base: DepartmentSpecialist, rng: np.random.Generator) -> DepartmentSpecialist:
    """Mechanism 1: Parametric mutation (feature subset, regularization, Student-t df, sigma/gain)."""
    c = DepartmentSpecialist(base.short_id, base.department, base.name, base.responsibility)
    pool = DEPT_FEATURE_POOLS.get(base.department, FEATURE_COLS)
    ext_pool = list(dict.fromkeys(pool + ALL_CAUSAL_FEATURES[:6]))
    cols = list(base.cols)
    if rng.random() < 0.7 and len(cols) >= 2:
        # Swap 1-2 features with domain/extended pool
        avail = [col for col in ext_pool if col not in cols]
        if avail:
            cols[int(rng.integers(0, len(cols)))] = str(rng.choice(avail))
    if rng.random() < 0.4 and len(cols) < 7:
        avail = [col for col in ALL_CAUSAL_FEATURES if col not in cols]
        if avail:
            cols.append(str(rng.choice(avail)))
    elif rng.random() < 0.3 and len(cols) > 3:
        cols.pop(int(rng.integers(0, len(cols))))
    c.cols = cols
    c.ridge_alpha = float(np.clip(base.ridge_alpha * (10.0 ** rng.uniform(-0.8, 0.9)), 2.0, 2000.0))
    c.logreg_c = float(np.clip(base.logreg_c * (10.0 ** rng.uniform(-0.7, 0.7)), 0.002, 2.0))
    c.sigma_mult = float(np.clip(base.sigma_mult * rng.uniform(0.85, 1.35), 0.70, 2.20))
    c.gain_param = float(np.clip(base.gain_param * rng.uniform(0.6, 1.5), 0.15, 2.0))
    if base.df_t is not None:
        c.df_t = float(np.clip(base.df_t + rng.uniform(-1.5, 3.0), 2.5, 20.0))
    c.bot_id = base.bot_id
    return c


def _clone_structural_dept(base: DepartmentSpecialist, rng: np.random.Generator, target_dept: Optional[str] = None) -> DepartmentSpecialist:
    """Mechanism 2: Structural mutation (switch underlying mathematical engine & feature pool)."""
    new_dept = target_dept or str(rng.choice([d for d in ALT_ENGINES if d != base.department]))
    c = DepartmentSpecialist(base.short_id, new_dept, base.name, base.responsibility)
    # Preserve official bot identity & department ownership for tracking
    c.bot_id = base.bot_id
    c.department = base.department
    c.family = f"struct_{new_dept.lower()}"
    c.short_id = base.short_id
    pool = DEPT_FEATURE_POOLS.get(new_dept, ALL_CAUSAL_FEATURES)
    k = min(len(pool), int(rng.integers(3, min(6, len(pool)) + 1)))
    c.cols = list(rng.choice(pool, size=k, replace=False))
    c.ridge_alpha = float(10.0 ** rng.uniform(1.0, 2.8))
    c.sigma_mult = float(rng.uniform(0.90, 1.45))
    return c


def _safe_eval_challenger(
    challenger: AdaptiveRegimeWrapper,
    inner_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    evo_df: pd.DataFrame,
    y_cal: np.ndarray,
    y_evo: np.ndarray,
) -> Optional[Tuple[float, float, SpecialistReport]]:
    try:
        challenger.fit(inner_df)
        challenger.fit_calibrator(cal_df, y_cal)
        rep = challenger.predict(evo_df, calibrated=True)
        if not np.all(np.isfinite(rep.probs)):
            return None
        b = multiclass_brier_score(y_evo, rep.probs)
        ece = compute_ece(y_evo, rep.probs)
        if not np.isfinite(b) or b > 0.90:
            return None
        return b, ece, rep
    except Exception:
        return None


def evolve_swarm_500(
    df: pd.DataFrame,
    audit_df: pd.DataFrame,
    cross_df: Optional[pd.DataFrame] = None,
    purge_gap: int = 5,
    n_candidates_per_bot: int = 4,
    seed: int = 42,
    min_improvement: float = 1e-4,
) -> Dict[str, object]:
    """
    Run AMI v2.1 Champion vs Challenger evolution across ALL 500 bots.

    Strict chronological 5-stage split with purge gaps:
      inner_train (42%) | purge | cal_val (14%) | purge | evo_val (16%) | purge | meta_val (12%) | purge | oos_test (16%)
    oos_test is NEVER seen during audit, calibration, evolution, or collective stacking!
    """
    n = len(df)
    i_tr = int(n * 0.42)
    i_cal_s, i_cal_e = i_tr + purge_gap, int(n * 0.56)
    i_evo_s, i_evo_e = i_cal_e + purge_gap, int(n * 0.72)
    i_meta_s, i_meta_e = i_evo_e + purge_gap, int(n * 0.84)
    i_oos_s = i_meta_e + purge_gap

    inner_df = df.iloc[:i_tr].reset_index(drop=True)
    cal_df = df.iloc[i_cal_s:i_cal_e].reset_index(drop=True)
    evo_df = df.iloc[i_evo_s:i_evo_e].reset_index(drop=True)
    meta_df = df.iloc[i_meta_s:i_meta_e].reset_index(drop=True)
    oos_df = df.iloc[i_oos_s:].reset_index(drop=True)

    y_cal = cal_df["target_cls"].to_numpy(dtype=np.int64)
    y_evo = evo_df["target_cls"].to_numpy(dtype=np.int64)
    y_meta = meta_df["target_cls"].to_numpy(dtype=np.int64)
    y_oos = oos_df["target_cls"].to_numpy(dtype=np.int64)
    r_oos = oos_df["target_ret"].to_numpy(dtype=np.float64)

    # Optional cross-market OOS validation set for robustness survival check
    if cross_df is not None and len(cross_df) >= 400:
        cn = len(cross_df)
        c_tr = int(cn * 0.55)
        c_cal_s, c_cal_e = c_tr + purge_gap, int(cn * 0.75)
        c_oos_s = c_cal_e + purge_gap
        cm_train = cross_df.iloc[:c_tr].reset_index(drop=True)
        cm_cal = cross_df.iloc[c_cal_s:c_cal_e].reset_index(drop=True)
        cm_oos = cross_df.iloc[c_oos_s:].reset_index(drop=True)
        cm_y_cal = cm_cal["target_cls"].to_numpy(dtype=np.int64)
        cm_y_oos = cm_oos["target_cls"].to_numpy(dtype=np.int64)
    else:
        cm_train = cm_cal = cm_oos = None
        cm_y_cal = cm_y_oos = None

    diag_map = dict(zip(audit_df["bot_id"], audit_df["diagnosis"]))
    rng = np.random.default_rng(seed)

    base_runtime = Swarm500Runtime(n_bots=500)
    base_bots = base_runtime.bots

    # Cross-department discovery hall of fame (shared AST formulas)
    hall_of_fame: List[Dict[str, object]] = []
    hof_nodes: List[ASTNode] = []

    champions_v20: List[AdaptiveRegimeWrapper] = []
    champions_v21: List[AdaptiveRegimeWrapper] = []
    evo_rows: List[Dict[str, object]] = []

    meta_reports_v20: List[SpecialistReport] = []
    meta_reports_v21: List[SpecialistReport] = []
    oos_reports_v20: List[SpecialistReport] = []
    oos_reports_v21: List[SpecialistReport] = []
    oos_raw_reports_v20: List[SpecialistReport] = []

    # Process weakest bots slightly later so strong bots populate DiscoveryHallOfFame first!
    order = np.argsort(audit_df["brier_cal"].to_numpy(dtype=np.float64))
    by_idx_champion_v20: Dict[int, AdaptiveRegimeWrapper] = {}
    by_idx_champion_v21: Dict[int, AdaptiveRegimeWrapper] = {}
    by_idx_row: Dict[int, Dict[str, object]] = {}

    t_start = time.perf_counter()
    for step, raw_idx in enumerate(order):
        idx = int(raw_idx)
        base = base_bots[idx]
        short_id = getattr(base, "short_id", base.bot_id.split("_")[0])
        dept = getattr(base, "department", short_id.split("-")[0])
        diagnosis = str(diag_map.get(base.bot_id, "strong_diverse"))

        # Baseline Champion v2.0 (calibrated causally on cal_df)
        champ_v20 = AdaptiveRegimeWrapper(
            copy.deepcopy(base),
            per_regime_cal=False,
            mechanism_tag="baseline_v20",
            hypothesis="original_v20",
        )
        res_v20 = _safe_eval_challenger(champ_v20, inner_df, cal_df, evo_df, y_cal, y_evo)
        if res_v20 is None:
            continue
        b_v20_evo, ece_v20_evo, _ = res_v20

        best_champ = champ_v20
        best_b_evo = b_v20_evo
        best_ece_evo = ece_v20_evo
        best_mech = "baseline_v20"
        best_hyp = "kept_original"
        best_expr = ""
        n_tested = 0

        # Targeted hypothesis pool guided by audit diagnosis
        candidates: List[Tuple[AdaptiveRegimeWrapper, str, str]] = []

        # Mechanism 5: Adaptive per-regime calibration/gating
        candidates.append((
            AdaptiveRegimeWrapper(
                copy.deepcopy(base),
                per_regime_cal=True,
                mechanism_tag="adaptive_regime",
                hypothesis="per_regime_temp_shrinkage" if "regime_fragile" in diagnosis else "regime_conditioning",
            ),
            "adaptive_regime",
            "per_regime_temp_shrinkage",
        ))

        if isinstance(base, DepartmentSpecialist):
            # Mechanism 1: Parametric mutation
            p_mut = _clone_parametric_dept(base, rng)
            candidates.append((
                AdaptiveRegimeWrapper(
                    p_mut,
                    per_regime_cal=("regime_fragile" in diagnosis),
                    mechanism_tag="parametric",
                    hypothesis="mutate_features_and_regularization",
                ),
                "parametric",
                "mutate_features_and_regularization",
            ))

            # Mechanism 2: Structural mutation (change engine family)
            s_mut = _clone_structural_dept(base, rng)
            candidates.append((
                AdaptiveRegimeWrapper(
                    s_mut,
                    per_regime_cal=False,
                    mechanism_tag="structural",
                    hypothesis=f"switch_engine_to_{s_mut.family}",
                ),
                "structural",
                f"switch_engine_to_{s_mut.family}",
            ))

        # Mechanism 3: Algorithmic Discovery (extended AST DSL)
        pool = list(dict.fromkeys(DEPT_FEATURE_POOLS.get(dept, ALL_CAUSAL_FEATURES) + ALL_CAUSAL_FEATURES))
        ast_node = random_ext_ast(rng, feature_pool=pool, max_depth=3)
        if hof_nodes and rng.random() < 0.45:
            partner = hof_nodes[int(rng.integers(0, len(hof_nodes)))]
            ast_node = mutate_ext_ast(rng, ast_node, partner=partner, feature_pool=pool)
        if _validate_ast_complexity(ast_node, max_depth=5, max_nodes=25):
            ast_spec = EvolvedASTSpecialist(
                bot_id=base.bot_id,
                department=dept,
                short_id=short_id,
                node=ast_node,
                df_t=5.0 if dept in ("STA", "RSK") else None,
            )
            alpha = 0.40 if "weak" not in diagnosis else 0.70
            candidates.append((
                AdaptiveRegimeWrapper(
                    copy.deepcopy(base),
                    ast_partner=ast_spec,
                    blend_alpha=alpha,
                    per_regime_cal=False,
                    mechanism_tag="algorithmic_discovery",
                    hypothesis=f"hybrid_ast_alpha_{alpha:.2f}",
                ),
                "algorithmic_discovery",
                f"hybrid_ast_alpha_{alpha:.2f}",
            ))

        # Mechanism 4: Collective Transfer (inherit top discovery from another department!)
        if hof_nodes and ("weak" in diagnosis or "redundant" in diagnosis or step % 4 == 0):
            donor_idx = int(rng.integers(0, min(len(hof_nodes), 15)))
            donor_node = mutate_ext_ast(rng, hof_nodes[donor_idx], feature_pool=ALL_CAUSAL_FEATURES)
            if _validate_ast_complexity(donor_node, max_depth=5, max_nodes=25):
                donor_meta = hall_of_fame[donor_idx]
                donor_spec = EvolvedASTSpecialist(
                    bot_id=base.bot_id,
                    department=dept,
                    short_id=short_id,
                    node=donor_node,
                    df_t=5.0,
                )
                candidates.append((
                    AdaptiveRegimeWrapper(
                        copy.deepcopy(base),
                        ast_partner=donor_spec,
                        blend_alpha=0.55,
                        per_regime_cal=False,
                        mechanism_tag="collective_transfer",
                        hypothesis=f"transfer_from_{donor_meta['department']}",
                    ),
                    "collective_transfer",
                    f"transfer_from_{donor_meta['department']}",
                ))

        # Evaluate bounded number of challengers strictly on evo_val
        for cand, m_tag, hyp in candidates[: max(n_candidates_per_bot, 1) + 1]:
            n_tested += 1
            res = _safe_eval_challenger(cand, inner_df, cal_df, evo_df, y_cal, y_evo)
            if res is None:
                continue
            b_c, ece_c, _ = res
            # Complexity penalty prevents overfitting bloat
            complexity_pen = 0.0
            if cand.ast_partner is not None:
                complexity_pen = 0.00001 * cand.ast_partner.node.size()
            if (b_c + complexity_pen) < (best_b_evo - min_improvement):
                best_champ = cand
                best_b_evo = b_c
                best_ece_evo = ece_c
                best_mech = m_tag
                best_hyp = hyp
                best_expr = cand.ast_partner.expr_ if cand.ast_partner is not None else ""

        # Record novel algorithmic discoveries into Hall of Fame for cross-department sharing
        if best_champ.ast_partner is not None and best_b_evo < b_v20_evo - min_improvement:
            if len(hof_nodes) < 40:
                hof_nodes.append(copy.deepcopy(best_champ.ast_partner.node))
                hall_of_fame.append(
                    {
                        "bot_id": base.bot_id,
                        "department": dept,
                        "mechanism": best_mech,
                        "expr": best_expr,
                        "evo_brier": float(best_b_evo),
                        "evo_gain_x1000": float((b_v20_evo - best_b_evo) * 1000.0),
                        "depth": int(best_champ.ast_partner.node.depth()),
                        "nodes": int(best_champ.ast_partner.node.size()),
                    }
                )

        # Evaluate BOTH v2.0 Champion and v2.1 Champion on strictly untouched oos_test
        rep_v20_oos_raw = champ_v20.predict(oos_df, calibrated=False)
        rep_v20_oos = champ_v20.predict(oos_df, calibrated=True)
        rep_v21_oos = best_champ.predict(oos_df, calibrated=True)

        b_v20_oos = multiclass_brier_score(y_oos, rep_v20_oos.probs)
        b_v21_oos = multiclass_brier_score(y_oos, rep_v21_oos.probs)
        ece_v20_oos = compute_ece(y_oos, rep_v20_oos.probs)
        ece_v21_oos = compute_ece(y_oos, rep_v21_oos.probs)

        promoted = best_mech != "baseline_v20"
        survived_oos = promoted and (b_v21_oos < b_v20_oos)

        # Optional cross-market robustness test for promoted bots (sampled to stay fast)
        cm_delta = np.nan
        if cm_train is not None and promoted and (idx % 5 == 0 or survived_oos):
            c_v20 = copy.deepcopy(champ_v20)
            c_v21 = copy.deepcopy(best_champ)
            try:
                c_v20.fit(cm_train).fit_calibrator(cm_cal, cm_y_cal)
                c_v21.fit(cm_train).fit_calibrator(cm_cal, cm_y_cal)
                cb20 = multiclass_brier_score(cm_y_oos, c_v20.predict(cm_oos, calibrated=True).probs)
                cb21 = multiclass_brier_score(cm_y_oos, c_v21.predict(cm_oos, calibrated=True).probs)
                cm_delta = float((cb20 - cb21) * 1000.0)  # positive = v2.1 better
            except Exception:
                cm_delta = np.nan

        by_idx_champion_v20[idx] = champ_v20
        by_idx_champion_v21[idx] = best_champ
        by_idx_row[idx] = {
            "bot_id": base.bot_id,
            "short_id": short_id,
            "department": dept,
            "diagnosis": diagnosis,
            "n_challengers_tested": n_tested,
            "promoted": bool(promoted),
            "survived_oos": bool(survived_oos),
            "winning_mechanism": best_mech,
            "hypothesis": best_hyp,
            "discovered_expr": best_expr,
            "brier_v20_evo": float(b_v20_evo),
            "brier_v21_evo": float(best_b_evo),
            "evo_gain_x1000": float((b_v20_evo - best_b_evo) * 1000.0),
            "brier_v20_oos": float(b_v20_oos),
            "brier_v21_oos": float(b_v21_oos),
            "oos_gain_x1000": float((b_v20_oos - b_v21_oos) * 1000.0),
            "ece_v20_oos": float(ece_v20_oos),
            "ece_v21_oos": float(ece_v21_oos),
            "cross_market_gain_x1000": cm_delta,
        }

    # Reassemble in canonical 0..499 order
    for idx in sorted(by_idx_champion_v20.keys()):
        c20 = by_idx_champion_v20[idx]
        c21 = by_idx_champion_v21[idx]
        champions_v20.append(c20)
        champions_v21.append(c21)
        meta_reports_v20.append(c20.predict(meta_df, calibrated=True))
        meta_reports_v21.append(c21.predict(meta_df, calibrated=True))
        oos_raw_reports_v20.append(c20.predict(oos_df, calibrated=False))
        oos_reports_v20.append(c20.predict(oos_df, calibrated=True))
        oos_reports_v21.append(c21.predict(oos_df, calibrated=True))
        evo_rows.append(by_idx_row[idx])

    elapsed_s = time.perf_counter() - t_start
    evo_results_df = pd.DataFrame(evo_rows)
    hall_of_fame = sorted(hall_of_fame, key=lambda x: x["evo_gain_x1000"], reverse=True)

    return {
        "evo_results_df": evo_results_df,
        "hall_of_fame": hall_of_fame,
        "elapsed_s": elapsed_s,
        "splits": {
            "inner_train": len(inner_df),
            "cal_val": len(cal_df),
            "evo_val": len(evo_df),
            "meta_val": len(meta_df),
            "oos_test": len(oos_df),
        },
        "meta_reports_v20": meta_reports_v20,
        "meta_reports_v21": meta_reports_v21,
        "oos_raw_reports_v20": oos_raw_reports_v20,
        "oos_reports_v20": oos_reports_v20,
        "oos_reports_v21": oos_reports_v21,
        "y_meta": y_meta,
        "y_oos": y_oos,
        "r_oos": r_oos,
        "reg_meta": meta_df["regime"].to_numpy(dtype=np.int64),
        "reg_oos": oos_df["regime"].to_numpy(dtype=np.int64),
    }
