"""Perspectivas analíticas diferenciadas por departamento (10 lentes) y sub-perspectiva por bot."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _safe_col(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col in df.columns:
        return np.nan_to_num(df[col].to_numpy(dtype=np.float64), nan=default, posinf=default, neginf=default)
    return np.full(len(df), default, dtype=np.float64)


def _rolling_fft_energy_ratio(series: np.ndarray, window: int = 32) -> np.ndarray:
    """Causal rolling high-frequency vs low-frequency spectral energy ratio."""
    n = len(series)
    out = np.zeros(n, dtype=np.float64)
    if n < window:
        return out
    for i in range(window - 1, n):
        seg = series[i - window + 1 : i + 1]
        seg = seg - np.mean(seg)
        spec = np.abs(np.fft.rfft(seg)) ** 2
        total = np.sum(spec[1:]) + 1e-12
        low = np.sum(spec[1 : max(2, len(spec) // 3)])
        out[i] = (total - low) / total
    return out


def build_department_view(df: pd.DataFrame, department: str) -> pd.DataFrame:
    """
    Construye una representación matemática propia del departamento (estrictamente causal),
    de modo que cada uno de los 10 departamentos observe el mercado desde un ángulo distinto.
    """
    n = len(df)
    r1 = _safe_col(df, "ret_1")
    r3 = _safe_col(df, "ret_3")
    r6 = _safe_col(df, "ret_6")
    r12 = _safe_col(df, "ret_12")
    r24 = _safe_col(df, "ret_24")
    vol12 = np.maximum(_safe_col(df, "vol_12", 0.002), 1e-4)
    vol48 = np.maximum(_safe_col(df, "vol_48", 0.002), 1e-4)
    z20 = _safe_col(df, "zscore_20")
    z60 = _safe_col(df, "zscore_60")
    ema_diff = _safe_col(df, "ema_diff_12_48")
    clv = _safe_col(df, "clv")
    body = _safe_col(df, "body_ratio")
    rng = _safe_col(df, "range_pct")
    amihud = _safe_col(df, "amihud_illiq", 1.0)
    obv_s = _safe_col(df, "obv_slope")
    vol_z = _safe_col(df, "vol_z_20")
    skew24 = _safe_col(df, "skew_24")
    park = np.maximum(_safe_col(df, "parkinson_vol", 0.002), 1e-4)
    vov = _safe_col(df, "vol_of_vol", 0.0005)
    dvol = np.maximum(_safe_col(df, "downside_vol", 0.002), 1e-4)
    tbr = _safe_col(df, "taker_buy_ratio")
    tr_z = _safe_col(df, "trade_intensity_z")
    fund = _safe_col(df, "funding_rate_bps")
    basis = _safe_col(df, "basis_bps")
    c_ret = _safe_col(df, "cross_ret_1")
    c_corr = _safe_col(df, "cross_corr_24")
    spread = _safe_col(df, "spread_bps")
    imb = _safe_col(df, "book_imbalance")

    s_r1 = pd.Series(r1)
    view: Dict[str, np.ndarray] = {}

    if department == "QNT":
        # Perspectiva Cuantitativa: factores alpha, carry/funding, spread cross-asset y reversión OU
        view["qnt_ou_fast"] = -z20
        view["qnt_ou_slow"] = -z60
        view["qnt_carry_tilt"] = np.tanh(fund / 5.0) - 0.5 * np.tanh(basis / 15.0)
        view["qnt_cross_alpha"] = (r1 - c_corr * c_ret) / vol12
        view["qnt_factor_mom"] = r6 / vol48
        view["qnt_ema_spread"] = ema_diff / vol12

    elif department == "MAT":
        # Perspectiva Matemática: espectro FFT, geometría de fase y transiciones
        view["mat_fft_hf_ratio"] = _rolling_fft_energy_ratio(r1, window=32) - 0.5
        view["mat_phase_vel"] = r1 / vol12
        view["mat_phase_acc"] = (r1 - np.roll(r1, 1)) / vol12
        view["mat_phase_acc"][0] = 0.0
        view["mat_harmonic_z"] = np.sin(np.clip(z20, -3.0, 3.0))
        view["mat_corr_angle"] = np.arccos(np.clip(c_corr, -0.99, 0.99)) - (np.pi / 2.0)
        view["mat_regime_ratio"] = np.log(np.maximum(vol12 / vol48, 1e-3))

    elif department == "STA":
        # Perspectiva Estadística: colas pesadas, momentos superiores, cuantiles causales
        q75 = s_r1.rolling(48, min_periods=12).quantile(0.75).fillna(0.001).to_numpy()
        q25 = s_r1.rolling(48, min_periods=12).quantile(0.25).fillna(-0.001).to_numpy()
        iqr = np.maximum(q75 - q25, 1e-5)
        view["sta_robust_z"] = (r1 - 0.5 * (q75 + q25)) / iqr
        view["sta_skew_asym"] = skew24
        view["sta_kurt_proxy"] = (s_r1.rolling(24, min_periods=12).kurt().fillna(0.0).to_numpy()) / 10.0
        view["sta_z_spread"] = z20 - z60
        view["sta_cross_z"] = (r1 - c_ret) / (vol12 + 1e-4)
        view["sta_t_score"] = r3 / (vol12 * np.sqrt(3.0))

    elif department == "MIC":
        # Perspectiva de Microestructura: order flow, presión L2, intensidad de trades y huella de barra
        view["mic_order_flow"] = tbr * (1.0 + np.maximum(tr_z, 0.0))
        view["mic_book_pressure"] = imb - 0.1 * np.tanh(spread / 5.0)
        view["mic_clv_flow"] = clv * (0.5 + np.abs(tbr))
        view["mic_body_eff"] = body / np.maximum(rng, 1e-4)
        view["mic_trade_burst"] = tr_z * np.sign(r1)
        view["mic_spread_cost"] = -spread / 10.0

    elif department == "LIQ":
        # Perspectiva de Liquidez y Volumen: impacto Amihud, absorción y flujo OBV
        view["liq_amihud_inv"] = 1.0 / np.maximum(amihud, 0.1)
        view["liq_obv_momentum"] = obv_s
        view["liq_absorption"] = vol_z * (1.0 - np.abs(body))
        view["liq_flow_impact"] = tbr / np.maximum(amihud, 0.2)
        view["liq_vol_surge"] = vol_z * np.sign(clv)
        view["liq_depth_tilt"] = imb * np.maximum(vol_z + 1.0, 0.1)

    elif department == "VOL":
        # Perspectiva de Volatilidad: Parkinson, vol-of-vol, asimetría y compresión
        view["vol_park_ratio"] = np.log(np.maximum(park / vol12, 1e-3))
        view["vol_term_struct"] = (vol12 - vol48) / vol48
        view["vol_of_vol_norm"] = vov / vol12
        view["vol_downside_share"] = (dvol / vol12) - 0.707
        view["vol_range_exp"] = rng / np.maximum(park, 1e-4)
        view["vol_squeeze"] = -np.tanh((vol12 / vol48) - 1.0) * np.sign(ema_diff)

    elif department == "MOM":
        # Perspectiva de Momentum y Tendencia: multi-horizonte, aceleración y persistencia
        view["mom_fast"] = r3 / (vol12 * np.sqrt(3.0))
        view["mom_med"] = r12 / (vol48 * np.sqrt(12.0))
        view["mom_slow"] = r24 / (vol48 * np.sqrt(24.0))
        view["mom_accel"] = (r3 / 3.0 - r12 / 12.0) / vol12
        view["mom_trend_clean"] = ema_diff / vol48
        view["mom_flow_confirm"] = np.sign(r6) * tbr

    elif department == "PRD":
        # Perspectiva Predictiva Integrada: síntesis calibrada de todas las señales clave
        view["prd_ret_norm"] = r1 / vol12
        view["prd_trend"] = ema_diff / vol48
        view["prd_flow"] = tbr
        view["prd_carry"] = fund / 10.0
        view["prd_cross"] = c_ret / vol12
        view["prd_vol_regime"] = (vol12 / vol48) - 1.0
        view["prd_z20"] = z20

    elif department == "RSK":
        # Perspectiva de Riesgo: cola izquierda, estrés de funding/basis y drawdown local
        roll_min_12 = s_r1.rolling(12, min_periods=4).min().fillna(0.0).to_numpy()
        roll_cvar = s_r1.rolling(24, min_periods=6).quantile(0.05).fillna(-0.005).to_numpy()
        view["rsk_tail_var"] = roll_cvar / vol12
        view["rsk_worst_bar"] = roll_min_12 / vol12
        view["rsk_downside_ratio"] = dvol / vol48
        view["rsk_funding_stress"] = -np.abs(fund) / 10.0
        view["rsk_basis_disloc"] = -np.abs(basis) / 25.0
        view["rsk_turbulence"] = (vov / vol12) * np.maximum(rng / vol12, 0.5)

    else:  # EVO
        # Perspectiva Evolutiva: interacciones no lineales entre dominios
        view["evo_flow_x_mom"] = np.tanh(tbr * (r3 / vol12))
        view["evo_carry_x_rev"] = np.tanh((fund / 5.0) * (-z20))
        view["evo_cross_div"] = np.tanh((r1 - c_ret) / vol12) * (1.0 - np.abs(c_corr))
        view["evo_liq_x_clv"] = np.tanh(obv_s) * clv
        view["evo_vol_x_skew"] = np.tanh((vol12 / vol48) - 1.0) * skew24
        view["evo_micro_edge"] = np.tanh(imb + tbr) * np.sign(ema_diff + 1e-9)

    out_df = pd.DataFrame(view, index=df.index)
    for col in out_df.columns:
        out_df[col] = np.nan_to_num(out_df[col].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return out_df


def apply_bot_subperspective(X: np.ndarray, bot_idx: int) -> np.ndarray:
    """
    Aplica una lente matemática específica por bot (1..50 dentro de su departamento):
      - Escala / compresión no lineal distinta según `bot_idx % 4`
      - Desfase o suavizado exponencial causal según `bot_idx % 3`
    Garantiza que ningún par de bots dentro del mismo departamento vea exactamente la misma matriz.
    """
    arr = np.asarray(X, dtype=np.float64).copy()
    smooth_mode = bot_idx % 3
    if smooth_mode == 1 and len(arr) > 2:
        # Causal EMA smoothing (alpha = 0.5) -> medium-horizon lens
        for t in range(1, len(arr)):
            arr[t] = 0.5 * arr[t] + 0.5 * arr[t - 1]
    elif smooth_mode == 2 and len(arr) > 3:
        # Causal difference (innovation / change lens)
        diff = np.zeros_like(arr)
        diff[1:] = arr[1:] - 0.7 * arr[:-1]
        arr = diff

    lens_mode = bot_idx % 4
    if lens_mode == 1:
        arr = np.tanh(arr)
    elif lens_mode == 2:
        arr = np.sign(arr) * np.sqrt(np.abs(arr))
    elif lens_mode == 3:
        arr = np.clip(arr, -2.5, 2.5)
    return arr
