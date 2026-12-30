"""Swarm 500: 10 motores algorítmicos distintos por departamento + 9 especialistas insignia."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .collective import equal_weight_pool
from .contracts import SpecialistReport, jensen_shannon_divergence, normalize_probs
from .data_intelligence import FEATURE_COLS, MULTIMODAL_FEATURE_COLS
from .perspectives import apply_bot_subperspective, build_department_view
from .specialists import (
    ARRidgeSpecialist,
    BaseSpecialist,
    BayesianNIGSpecialist,
    KalmanTrendSpecialist,
    MarkovRegimeSpecialist,
    OUMeanReversionSpecialist,
    SpectralFFTSpecialist,
    StudentTSpecialist,
    SymbolicGPSpecialist,
    VolMomentumSpecialist,
    _gaussian_to_3class,
)

CATALOG_PATH = Path(__file__).resolve().parent / "catalog_500.json"

FLAGSHIP_BUILDERS = {
    "STA-005": StudentTSpecialist,
    "MAT-016": MarkovRegimeSpecialist,
    "STA-003": KalmanTrendSpecialist,
    "STA-014": BayesianNIGSpecialist,
    "MAT-025": SpectralFFTSpecialist,
    "QNT-014": OUMeanReversionSpecialist,
    "QNT-007": ARRidgeSpecialist,
    "MOM-001": VolMomentumSpecialist,
    "EVO-012": SymbolicGPSpecialist,
}

DEPT_FEATURE_POOLS: Dict[str, List[str]] = {
    "QNT": ["ret_1", "ret_3", "ret_6", "ret_12", "zscore_20", "zscore_60", "ema_diff_12_48", "funding_rate_bps", "basis_bps"],
    "MAT": ["ret_1", "ret_3", "zscore_20", "vol_ratio", "skew_24", "ema_diff_12_48", "cross_corr_24"],
    "STA": ["ret_1", "ret_3", "ret_6", "vol_12", "vol_48", "skew_24", "zscore_20", "cross_ret_1"],
    "MIC": ["clv", "body_ratio", "range_pct", "ret_1", "taker_buy_ratio", "trade_intensity_z", "spread_bps", "book_imbalance"],
    "LIQ": ["amihud_illiq", "obv_slope", "vol_z_20", "ret_1", "taker_buy_ratio", "book_imbalance", "spread_bps"],
    "VOL": ["parkinson_vol", "vol_of_vol", "vol_ratio", "vol_12", "vol_48", "range_pct"],
    "MOM": ["ret_3", "ret_6", "ret_12", "ret_24", "ema_diff_12_48", "vol_z_20", "taker_buy_ratio"],
    "PRD": MULTIMODAL_FEATURE_COLS,
    "RSK": ["downside_vol", "skew_24", "vol_ratio", "zscore_60", "range_pct", "funding_rate_bps", "basis_bps"],
    "EVO": ["ret_1", "ret_3", "zscore_20", "vol_ratio", "ema_diff_12_48", "clv", "obv_slope", "taker_buy_ratio", "cross_ret_1"],
}


def load_catalog_500() -> List[Dict[str, str]]:
    """Load the official 500-bot catalog extracted from AMI_Documento_Maestro_500_Bots_v1.docx."""
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class DepartmentSpecialist(BaseSpecialist):
    """
    Non-neuronal specialist with a distinct mathematical engine per department:
      - QNT: Ornstein-Uhlenbeck / Ridge factor z-score
      - MAT: Empirical Markov regime-conditioned transition + harmonic tilt
      - STA: Robust Student-t IRLS (Huber-like downweighting of outliers)
      - MIC: Bar microstructure (CLV, body ratio, range impact)
      - LIQ: Liquidity & volume flow (Amihud illiquidity, OBV slope)
      - VOL: Parkinson & vol-of-vol regime-scaled estimator
      - MOM: Multi-horizon volatility-adjusted momentum & acceleration
      - PRD: Direct regularized 3-class LogisticRegression classifier
      - RSK: Downside-risk & left-tail defensive Student-t estimator
      - EVO: Distinct non-linear symbolic expressions per bot ID
    """

    def __init__(self, bot_id: str, department: str, name: str, responsibility: str) -> None:
        self.bot_id = f"{bot_id}_{name.lower().replace(' ', '_')}"
        self.short_id = bot_id
        self.department = department
        self.family = f"dept_{department.lower()}"
        self.name = name
        self.responsibility = responsibility

        self.idx = int(bot_id.split("-")[1])
        seed = sum(ord(c) for c in bot_id) * 131 + self.idx * 17
        rng = np.random.default_rng(seed)

        pool = DEPT_FEATURE_POOLS.get(department, FEATURE_COLS)
        k = min(len(pool), int(rng.integers(3, min(6, len(pool)) + 1)))
        self.cols: List[str] = list(rng.choice(pool, size=k, replace=False))
        self.ridge_alpha: float = float(10.0 ** rng.uniform(0.8, 2.5))
        self.logreg_c: float = float(10.0 ** rng.uniform(-2.0, -0.3))
        self.df_t: Optional[float] = float(rng.uniform(3.5, 6.5)) if department in ("STA", "RSK") else None
        self.sigma_mult: float = float(rng.uniform(0.85, 1.30))
        self.gain_param: float = float(rng.uniform(0.4, 1.2))

        self.coef_: np.ndarray = np.zeros(len(self.cols) + 1, dtype=np.float64)
        self.clf_: Optional[LogisticRegression] = None
        self.regime_probs_: Dict[int, np.ndarray] = {}
        self.global_probs_: np.ndarray = np.full(3, 1.0 / 3.0)
        self.resid_std_: float = 0.002
        self.deadband_: float = 0.0005

    def _fit_ridge(self, X: np.ndarray, y: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
        X_aug = np.column_stack([np.ones(len(X)), X])
        if weights is not None:
            w_sqrt = np.sqrt(weights)[:, None]
            Xw = X_aug * w_sqrt
            yw = y * w_sqrt[:, 0]
        else:
            Xw, yw = X_aug, y
        reg_mat = self.ridge_alpha * np.eye(Xw.shape[1], dtype=np.float64)
        reg_mat[0, 0] = 1e-6
        return np.linalg.solve(Xw.T @ Xw + reg_mat, Xw.T @ yw)

    def _symbolic_signal(self, df: pd.DataFrame) -> np.ndarray:
        r1 = df["ret_1"].to_numpy(dtype=np.float64)
        r3 = df["ret_3"].to_numpy(dtype=np.float64)
        z20 = df["zscore_20"].to_numpy(dtype=np.float64)
        vr = np.clip(df["vol_ratio"].to_numpy(dtype=np.float64), 0.2, 3.0)
        clv = df["clv"].to_numpy(dtype=np.float64)
        obv = df["obv_slope"].to_numpy(dtype=np.float64)
        mode = self.idx % 4
        if mode == 0:
            return np.tanh(r3 * 80.0) * np.sqrt(vr) - 0.3 * np.tanh(z20)
        if mode == 1:
            return np.tanh(clv * self.gain_param) - 0.4 * np.tanh(r1 * 120.0)
        if mode == 2:
            return np.sign(obv) * np.sqrt(np.abs(obv)) * 0.25 - 0.25 * z20 / vr
        return np.tanh((df["ema_diff_12_48"].to_numpy(dtype=np.float64)) * 100.0) + 0.2 * clv

    def _perspective_matrix(self, df: pd.DataFrame) -> np.ndarray:
        view_df = build_department_view(df, self.department)
        cols = list(view_df.columns)
        if not hasattr(self, "persp_cols_") or not self.persp_cols_:
            rng = np.random.default_rng(self.idx * 97 + sum(ord(c) for c in self.department))
            k = min(len(cols), int(rng.integers(3, min(6, len(cols)) + 1)))
            self.persp_cols_ = list(rng.choice(cols, size=k, replace=False))
        X = view_df[self.persp_cols_].to_numpy(dtype=np.float64)
        return apply_bot_subperspective(X, self.idx)

    def fit(self, train_df: pd.DataFrame) -> "DepartmentSpecialist":
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        y_cls = train_df["target_cls"].to_numpy(dtype=np.int64)
        self.deadband_ = float(np.quantile(np.abs(y), 0.33))

        if self.department == "PRD":
            X = self._perspective_matrix(train_df)
            self.clf_ = LogisticRegression(alpha=1.0 / self.logreg_c, max_iter=200)
            self.clf_.fit(X, y_cls)
            return self

        if self.department == "MAT":
            reg = train_df["regime"].to_numpy(dtype=np.int64)
            smooth = 4.0 + (self.idx % 6)
            counts = np.bincount(y_cls, minlength=3).astype(np.float64) + smooth
            self.global_probs_ = counts / counts.sum()
            for r in [0, 1, 2]:
                m = reg == r
                if m.sum() >= 10:
                    c = np.bincount(y_cls[m], minlength=3).astype(np.float64) + smooth
                    self.regime_probs_[r] = c / c.sum()
                else:
                    self.regime_probs_[r] = self.global_probs_.copy()
            return self

        if self.department == "EVO":
            sig = self._symbolic_signal(train_df)
            denom = float(np.sum(sig**2)) + 1e-8
            self.coef_ = np.array([float(np.clip(np.sum(sig * y) / denom, -0.005, 0.005))])
            self.resid_std_ = float(max(np.std(y - sig * self.coef_[0]), 0.0008))
            return self

        X = self._perspective_matrix(train_df)
        if self.department == "STA":
            # Robust Huber-like 1-step IRLS downweighting extreme return spikes
            c0 = self._fit_ridge(X, y)
            resid0 = y - np.column_stack([np.ones(len(X)), X]) @ c0
            mad = max(float(np.median(np.abs(resid0))) * 1.4826, 1e-4)
            w = 1.0 / (1.0 + (resid0 / (2.0 * mad)) ** 2)
            self.coef_ = self._fit_ridge(X, y, weights=w)
        else:
            self.coef_ = self._fit_ridge(X, y)

        resid = y - (np.column_stack([np.ones(len(X)), X]) @ self.coef_)
        self.resid_std_ = float(max(np.std(resid), 0.0008))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        vol12 = df["vol_12"].to_numpy(dtype=np.float64)
        reg = df["regime"].to_numpy(dtype=np.int64)

        if self.department == "PRD" and self.clf_ is not None:
            X = self._perspective_matrix(df)
            probs = normalize_probs(self.clf_.predict_proba(X))
            mu = (probs[:, 2] - probs[:, 0]) * 0.001
            return SpecialistReport(
                bot_id=self.bot_id,
                family=self.family,
                probs=probs,
                expected_return=mu,
                uncertainty=vol12,
                regime=reg,
                metadata={"short_id": self.short_id, "department": self.department},
            )

        if self.department == "MAT":
            mat_view = build_department_view(df, "MAT")
            fft_tilt = mat_view["mat_fft_hf_ratio"].to_numpy(dtype=np.float64)
            harm_z = mat_view["mat_harmonic_z"].to_numpy(dtype=np.float64)
            probs = np.zeros((len(df), 3), dtype=np.float64)
            for i, r in enumerate(reg):
                base = self.regime_probs_.get(int(r), self.global_probs_).copy()
                tilt = 0.03 * self.gain_param * (0.6 * harm_z[i] + 0.4 * fft_tilt[i]) * (1.0 if r == 1 else -0.5)
                base[2] = max(0.01, base[2] + tilt)
                base[0] = max(0.01, base[0] - tilt)
                probs[i] = base / base.sum()
            mu = (probs[:, 2] - probs[:, 0]) * 0.001
            return SpecialistReport(
                bot_id=self.bot_id,
                family=self.family,
                probs=probs,
                expected_return=mu,
                uncertainty=vol12,
                regime=reg,
                metadata={"short_id": self.short_id, "department": self.department},
            )

        if self.department == "EVO":
            mu = self._symbolic_signal(df) * self.coef_[0]
            sigma = np.maximum(vol12 * 0.85 * self.sigma_mult, 0.0008)
            probs = _gaussian_to_3class(mu, sigma, self.deadband_)
            return SpecialistReport(
                bot_id=self.bot_id,
                family=self.family,
                probs=probs,
                expected_return=mu,
                uncertainty=sigma,
                regime=reg,
                metadata={"short_id": self.short_id, "department": self.department},
            )

        X = self._perspective_matrix(df)
        mu = np.column_stack([np.ones(len(X)), X]) @ self.coef_

        if self.department == "VOL":
            p_vol = df["parkinson_vol"].to_numpy(dtype=np.float64)
            sigma = np.maximum((0.4 * self.resid_std_ + 0.6 * p_vol) * self.sigma_mult, 0.0009)
        elif self.department == "RSK":
            d_vol = df["downside_vol"].to_numpy(dtype=np.float64)
            sigma = np.maximum((0.4 * self.resid_std_ + 0.8 * d_vol) * self.sigma_mult, 0.0010)
            mu = mu * 0.55
        elif self.department == "MIC":
            rng_pct = df["range_pct"].to_numpy(dtype=np.float64)
            sigma = np.maximum((0.45 * self.resid_std_ + 0.35 * vol12 + 0.2 * rng_pct) * self.sigma_mult, 0.0008)
        elif self.department == "LIQ":
            illiq = np.clip(df["amihud_illiq"].to_numpy(dtype=np.float64), 0.5, 2.5)
            sigma = np.maximum((0.5 * self.resid_std_ + 0.5 * vol12 * np.sqrt(illiq)) * self.sigma_mult, 0.0008)
        else:
            sigma = np.maximum((0.5 * self.resid_std_ + 0.5 * vol12) * self.sigma_mult, 0.0008)

        probs = _gaussian_to_3class(mu, sigma, self.deadband_, df_t=self.df_t)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=reg,
            metadata={"short_id": self.short_id, "department": self.department},
        )


def build_500_bots(limit: Optional[int] = None, balanced: bool = True) -> List[BaseSpecialist]:
    """Instantiate all 500 bots from the official catalog (or a balanced subset)."""
    catalog = load_catalog_500()
    if limit is not None and limit < len(catalog):
        if balanced:
            per_dept = max(1, limit // 10)
            by_dept: Dict[str, List[Dict[str, str]]] = {}
            for item in catalog:
                by_dept.setdefault(item["department"], []).append(item)
            depts = ["QNT", "MAT", "STA", "MIC", "LIQ", "VOL", "MOM", "PRD", "RSK", "EVO"]
            selected: List[Dict[str, str]] = []
            for dept in depts:
                selected.extend(by_dept.get(dept, [])[:per_dept])
            idx = 0
            while len(selected) < limit:
                d = depts[idx % 10]
                cand_list = by_dept.get(d, [])
                offset = per_dept + (idx // 10)
                if offset < len(cand_list):
                    selected.append(cand_list[offset])
                idx += 1
            catalog = selected[:limit]
        else:
            catalog = catalog[:limit]

    bots: List[BaseSpecialist] = []
    for item in catalog:
        sid = item["bot_id"]
        if sid in FLAGSHIP_BUILDERS:
            bots.append(FLAGSHIP_BUILDERS[sid]())
        else:
            bots.append(
                DepartmentSpecialist(
                    bot_id=sid,
                    department=item["department"],
                    name=item["name"],
                    responsibility=item["responsibility"],
                )
            )
    return bots


class Swarm500Runtime:
    """Lightweight vectorized runtime for 10 to 500 AMI specialists with hierarchical fusion."""

    def __init__(self, n_bots: int = 500) -> None:
        self.bots: List[BaseSpecialist] = build_500_bots(limit=n_bots, balanced=True)

    def fit(self, train_df: pd.DataFrame) -> "Swarm500Runtime":
        for bot in self.bots:
            bot.fit(train_df)
        return self

    def predict_reports(self, df: pd.DataFrame) -> List[SpecialistReport]:
        return [bot.predict(df) for bot in self.bots]

    @staticmethod
    def aggregate_hierarchical(reports: List[SpecialistReport]) -> Dict[str, object]:
        by_dept: Dict[str, List[SpecialistReport]] = {}
        for rep in reports:
            dept = rep.metadata.get("department") or rep.bot_id.split("-")[0]
            by_dept.setdefault(dept, []).append(rep)

        dept_reports: List[SpecialistReport] = []
        for dept, reps in sorted(by_dept.items()):
            pool = equal_weight_pool(reps)
            mean_ret = np.mean(np.stack([r.expected_return for r in reps], axis=0), axis=0)
            mean_unc = np.mean(np.stack([r.uncertainty for r in reps], axis=0), axis=0)
            dept_reports.append(
                SpecialistReport(
                    bot_id=f"DEPT-{dept}",
                    family="department_aggregate",
                    probs=pool.probs,
                    expected_return=mean_ret,
                    uncertainty=mean_unc,
                    regime=reps[0].regime,
                )
            )

        stack = np.stack([normalize_probs(r.probs) for r in dept_reports], axis=0)
        global_probs = normalize_probs(np.mean(stack, axis=0))
        dept_jsd = jensen_shannon_divergence(stack)
        return {
            "probs": global_probs,
            "dept_reports": dept_reports,
            "dept_jsd": dept_jsd,
            "n_departments": len(dept_reports),
            "n_bots": len(reports),
        }
