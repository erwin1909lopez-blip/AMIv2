"""Swarm 500: los 500 bots especialistas del Documento Maestro (10 departamentos x 50 bots)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .collective import equal_weight_pool
from .contracts import SpecialistReport, jensen_shannon_divergence, normalize_probs
from .data_intelligence import FEATURE_COLS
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

# Department-specific feature pools (strictly causal)
DEPT_FEATURE_POOLS: Dict[str, List[str]] = {
    "QNT": ["ret_1", "ret_3", "ret_6", "ret_12", "zscore_20", "zscore_60", "ema_diff_12_48"],
    "MAT": ["ret_1", "ret_3", "zscore_20", "vol_ratio", "skew_24", "ema_diff_12_48"],
    "STA": ["ret_1", "ret_3", "ret_6", "vol_12", "vol_48", "skew_24", "zscore_20"],
    "MIC": ["ret_1", "range_pct", "vol_z_20", "vol_12", "zscore_20"],
    "LIQ": ["vol_z_20", "range_pct", "ret_1", "ret_3", "vol_12", "vol_48"],
    "VOL": ["vol_12", "vol_48", "vol_ratio", "range_pct", "skew_24", "ret_1"],
    "MOM": ["ret_3", "ret_6", "ret_12", "ret_24", "ema_diff_12_48", "vol_z_20"],
    "PRD": FEATURE_COLS,
    "RSK": ["vol_12", "vol_48", "vol_ratio", "skew_24", "range_pct", "zscore_60"],
    "EVO": ["ret_1", "ret_3", "zscore_20", "vol_ratio", "ema_diff_12_48", "skew_24", "vol_z_20"],
}


def load_catalog_500() -> List[Dict[str, str]]:
    """Load the official 500-bot catalog extracted from AMI_Documento_Maestro_500_Bots_v1.docx."""
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class DepartmentSpecialist(BaseSpecialist):
    """
    Lightweight, strictly non-neuronal specialist parameterized by department + bot_index (1..50).
    Uses closed-form Ridge / Student-t / defensive-risk / symbolic transforms without heavy processes.
    """

    def __init__(self, bot_id: str, department: str, name: str, responsibility: str) -> None:
        self.bot_id = f"{bot_id}_{name.lower().replace(' ', '_')}"
        self.short_id = bot_id
        self.department = department
        self.family = f"dept_{department.lower()}"
        self.name = name
        self.responsibility = responsibility

        idx = int(bot_id.split("-")[1])
        seed = sum(ord(c) for c in bot_id) * 131 + idx * 17
        rng = np.random.default_rng(seed)

        pool = DEPT_FEATURE_POOLS.get(department, FEATURE_COLS)
        k = min(len(pool), int(rng.integers(3, min(6, len(pool)) + 1)))
        chosen = rng.choice(pool, size=k, replace=False)
        self.cols: List[str] = list(chosen)
        self.ridge_alpha: float = float(10.0 ** rng.uniform(0.5, 2.5))
        self.df_t: Optional[float] = float(rng.uniform(3.5, 7.0)) if department in ("STA", "RSK") else None
        self.sigma_mult: float = float(rng.uniform(0.75, 1.35))
        self.nonlinear_mode: str = str(rng.choice(["linear", "tanh", "signed_sqrt"]))
        self.coef_: np.ndarray = np.zeros(len(self.cols) + 1, dtype=np.float64)
        self.resid_std_: float = 0.002
        self.deadband_: float = 0.0005

    def _transform_X(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols].to_numpy(dtype=np.float64)
        if self.nonlinear_mode == "tanh":
            X = np.tanh(X)
        elif self.nonlinear_mode == "signed_sqrt":
            X = np.sign(X) * np.sqrt(np.abs(X))
        return X

    def fit(self, train_df: pd.DataFrame) -> "DepartmentSpecialist":
        X = self._transform_X(train_df)
        y = train_df["target_ret"].to_numpy(dtype=np.float64)
        X_aug = np.column_stack([np.ones(len(X)), X])
        # Closed-form Ridge: (X^T X + alpha I)^-1 X^T y
        n_feat = X_aug.shape[1]
        reg_mat = self.ridge_alpha * np.eye(n_feat, dtype=np.float64)
        reg_mat[0, 0] = 1e-6
        self.coef_ = np.linalg.solve(X_aug.T @ X_aug + reg_mat, X_aug.T @ y)
        resid = y - (X_aug @ self.coef_)
        self.resid_std_ = float(max(np.std(resid), 0.0008))
        self.deadband_ = float(np.quantile(np.abs(y), 0.33))
        return self

    def predict(self, df: pd.DataFrame) -> SpecialistReport:
        X = self._transform_X(df)
        X_aug = np.column_stack([np.ones(len(X)), X])
        mu = X_aug @ self.coef_

        vol12 = df["vol_12"].to_numpy(dtype=np.float64)
        if self.department == "RSK":
            # Risk specialists widen uncertainty & tilt defensive in high-vol regimes
            sigma = np.maximum((0.5 * self.resid_std_ + 0.8 * vol12) * self.sigma_mult, 0.0010)
            mu = mu * 0.55
        elif self.department == "MIC":
            rng_pct = df["range_pct"].to_numpy(dtype=np.float64)
            sigma = np.maximum((0.4 * self.resid_std_ + 0.4 * vol12 + 0.2 * rng_pct) * self.sigma_mult, 0.0008)
        else:
            sigma = np.maximum((0.5 * self.resid_std_ + 0.5 * vol12) * self.sigma_mult, 0.0008)

        probs = _gaussian_to_3class(mu, sigma, self.deadband_, df_t=self.df_t)
        return SpecialistReport(
            bot_id=self.bot_id,
            family=self.family,
            probs=probs,
            expected_return=mu,
            uncertainty=sigma,
            regime=df["regime"].to_numpy(dtype=np.int64),
            metadata={"short_id": self.short_id, "department": self.department},
        )


def build_500_bots(limit: Optional[int] = None, balanced: bool = True) -> List[BaseSpecialist]:
    """
    Instantiate all 500 bots from the official catalog (or a balanced subset across the 10 departments).
    The 9 flagship specialists use their dedicated classes; all others use DepartmentSpecialist.
    """
    catalog = load_catalog_500()
    if limit is not None and limit < len(catalog):
        if balanced:
            per_dept = max(1, limit // 10)
            by_dept: Dict[str, List[Dict[str, str]]] = {}
            for item in catalog:
                by_dept.setdefault(item["department"], []).append(item)
            selected: List[Dict[str, str]] = []
            for dept in ["QNT", "MAT", "STA", "MIC", "LIQ", "VOL", "MOM", "PRD", "RSK", "EVO"]:
                selected.extend(by_dept.get(dept, [])[:per_dept])
            # Fill remainder if limit not divisible by 10
            idx = 0
            depts = ["QNT", "MAT", "STA", "MIC", "LIQ", "VOL", "MOM", "PRD", "RSK", "EVO"]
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
        """
        Two-stage hierarchical collective:
          1) Aggregate bots inside each of the 10 departments.
          2) Fuse the 10 department reports into AMI_500_hierarchical + compute JSD.
        """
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
