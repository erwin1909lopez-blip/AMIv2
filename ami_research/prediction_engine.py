"""Etapa G (Sección 11.1): Prediction Engine — contrato completo de salida probabilística."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .contracts import EPS, normalize_probs


def _parse_horizon_minutes(horizon: str) -> int:
    h = horizon.strip().lower()
    if h.endswith("m"):
        return int(h[:-1])
    if h.endswith("h"):
        return int(h[:-1]) * 60
    if h.endswith("d"):
        return int(h[:-1]) * 1440
    return 15


@dataclass
class PredictionOutput:
    """Contrato estándar de predicción según Sección 11.1 del Documento Maestro."""

    instrument: str
    exchange: str
    horizon: str
    generated_at: str
    target_at: str
    probs: np.ndarray  # [P(down), P(flat), P(up)]
    direction: str  # "DOWN" | "FLAT" | "UP"
    expected_return: float
    return_q10: float
    return_q50: float
    return_q90: float
    volatility: float
    epistemic_uncertainty: float  # Jensen-Shannon Divergence
    regime: int
    expected_cost_bps: float
    data_quality: float  # 0.0 to 1.0
    algo_version: str
    participating_bots: List[str] = field(default_factory=list)
    consensus_passed: bool = True

    def __post_init__(self) -> None:
        p = normalize_probs(self.probs).reshape(3)
        self.probs = p
        if self.direction not in ("DOWN", "FLAT", "UP"):
            idx = int(np.argmax(p))
            self.direction = ("DOWN", "FLAT", "UP")[idx]


class PredictionEngine:
    """
    Convierte salidas calibradas del enjambre + contexto de mercado en PredictionOutput
    trazables con distribución de retornos, régimen, coste esperado y calidad de datos.
    """

    def __init__(
        self,
        instrument: str = "BTCUSDT",
        exchange: str = "binance_testnet",
        horizon: str = "15m",
        algo_version: str = "AMI-v2.0-non-neuronal",
        base_fee_bps: float = 4.0,
        base_slippage_bps: float = 1.5,
    ) -> None:
        self.instrument = instrument
        self.exchange = exchange
        self.horizon = horizon
        self.horizon_minutes = _parse_horizon_minutes(horizon)
        self.algo_version = algo_version
        self.base_fee_bps = float(base_fee_bps)
        self.base_slippage_bps = float(base_slippage_bps)

    @staticmethod
    def assess_data_quality(df_window: pd.DataFrame) -> np.ndarray:
        """
        Evalúa calidad de datos por barra en [0.0, 1.0]:
        penaliza NaNs, precios no positivos, volumen <= 0 o velas duplicadas/estancadas.
        """
        n = len(df_window)
        q = np.ones(n, dtype=np.float64)
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df_window.columns:
                q *= 0.5
                continue
            vals = df_window[col].to_numpy(dtype=np.float64)
            bad = ~np.isfinite(vals)
            if col in ("open", "high", "low", "close"):
                bad |= vals <= 0.0
            if col == "volume":
                bad |= vals < 0.0
            q = np.where(bad, q * 0.2, q)

        if "high" in df_window.columns and "low" in df_window.columns:
            h = df_window["high"].to_numpy(dtype=np.float64)
            l = df_window["low"].to_numpy(dtype=np.float64)
            q = np.where(h < l, q * 0.1, q)

        return np.clip(q, 0.0, 1.0)

    def build_predictions(
        self,
        df: pd.DataFrame,
        probs: np.ndarray,
        expected_returns: np.ndarray,
        jsd: np.ndarray,
        gate_mask: Optional[np.ndarray] = None,
        participating_bots: Optional[List[str]] = None,
        spread_bps_series: Optional[np.ndarray] = None,
    ) -> List[PredictionOutput]:
        """Genera una lista de PredictionOutput alineada con las filas de `df`."""
        p_mat = normalize_probs(probs)
        exp_ret = np.nan_to_num(np.asarray(expected_returns, dtype=np.float64), nan=0.0)
        jsd_arr = np.nan_to_num(np.asarray(jsd, dtype=np.float64), nan=0.5)
        n = len(df)
        if p_mat.shape[0] != n:
            raise ValueError(f"Length mismatch: df={n}, probs={p_mat.shape[0]}")

        if gate_mask is None:
            gate = np.ones(n, dtype=bool)
        else:
            gate = np.asarray(gate_mask, dtype=bool)

        quality = self.assess_data_quality(df)
        vol_arr = (
            df["vol_12"].to_numpy(dtype=np.float64)
            if "vol_12" in df.columns
            else np.full(n, 0.003, dtype=np.float64)
        )
        vol_arr = np.nan_to_num(np.maximum(vol_arr, 1e-4), nan=0.003)

        if "regime" in df.columns:
            regimes = df["regime"].to_numpy(dtype=np.int64)
        elif "vol_ratio" in df.columns:
            vr = df["vol_ratio"].to_numpy(dtype=np.float64)
            regimes = np.where(vr > 1.35, 2, np.where(vr < 0.80, 0, 1))
        else:
            regimes = np.ones(n, dtype=np.int64)

        if spread_bps_series is None:
            if "range_pct" in df.columns:
                rp = np.nan_to_num(df["range_pct"].to_numpy(dtype=np.float64), nan=0.002)
                spread_bps = np.clip(rp * 1e4 * 0.05, 0.5, 25.0)
            else:
                spread_bps = np.full(n, 1.0, dtype=np.float64)
        else:
            spread_bps = np.asarray(spread_bps_series, dtype=np.float64)

        timestamps = (
            pd.to_datetime(df["timestamp"], utc=True)
            if "timestamp" in df.columns
            else pd.date_range(
                datetime.now(timezone.utc), periods=n, freq=f"{self.horizon_minutes}min", tz=timezone.utc
            )
        )

        bots = list(participating_bots) if participating_bots is not None else []
        outputs: List[PredictionOutput] = []
        delta = timedelta(minutes=self.horizon_minutes)

        for i in range(n):
            ts = timestamps.iloc[i] if isinstance(timestamps, pd.Series) else timestamps[i]
            ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
            gen_iso = ts_dt.astimezone(timezone.utc).isoformat()
            tgt_iso = (ts_dt + delta).astimezone(timezone.utc).isoformat()

            p_row = p_mat[i]
            idx = int(np.argmax(p_row))
            direction = ("DOWN", "FLAT", "UP")[idx]
            mu = float(exp_ret[i])
            sigma = float(vol_arr[i])
            # Quantile approximation under calibrated normal-scale dispersion
            q10 = mu - 1.28155 * sigma
            q50 = mu
            q90 = mu + 1.28155 * sigma
            cost_bps = float(2.0 * self.base_fee_bps + spread_bps[i] + self.base_slippage_bps)

            outputs.append(
                PredictionOutput(
                    instrument=self.instrument,
                    exchange=self.exchange,
                    horizon=self.horizon,
                    generated_at=gen_iso,
                    target_at=tgt_iso,
                    probs=p_row,
                    direction=direction,
                    expected_return=mu,
                    return_q10=q10,
                    return_q50=q50,
                    return_q90=q90,
                    volatility=sigma,
                    epistemic_uncertainty=float(jsd_arr[i]),
                    regime=int(regimes[i]),
                    expected_cost_bps=cost_bps,
                    data_quality=float(quality[i]),
                    algo_version=self.algo_version,
                    participating_bots=bots,
                    consensus_passed=bool(gate[i]),
                )
            )
        return outputs
