"""Data Intelligence: carga de datos OHLCV (Testnet/Mainnet/sintético), features causales y splits walk-forward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

FEATURE_COLS = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "vol_12",
    "vol_48",
    "vol_ratio",
    "zscore_20",
    "zscore_60",
    "ema_diff_12_48",
    "range_pct",
    "vol_z_20",
    "skew_24",
]


def fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "15m",
    limit: int = 1500,
    testnet: bool = True,
    timeout: int = 10,
) -> Optional[pd.DataFrame]:
    """Fetch OHLCV klines from Binance Futures Testnet (or Mainnet). Returns None if unreachable."""
    base_url = (
        "https://testnet.binancefuture.com/fapi/v1/klines"
        if testnet
        else "https://fapi.binance.com/fapi/v1/klines"
    )
    all_rows: List[list] = []
    remaining = int(limit)
    end_time: Optional[int] = None

    try:
        while remaining > 0:
            batch = min(remaining, 1500)
            params: Dict[str, object] = {
                "symbol": symbol,
                "interval": interval,
                "limit": batch,
            }
            if end_time is not None:
                params["endTime"] = end_time
            resp = requests.get(base_url, params=params, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            all_rows = data + all_rows
            remaining -= len(data)
            end_time = int(data[0][0]) - 1
            if len(data) < batch:
                break
    except Exception:
        return None

    if not all_rows:
        return None

    df = pd.DataFrame(
        all_rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(np.float64)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def generate_synthetic_ohlcv(
    n_bars: int = 2500,
    seed: int = 42,
    base_price: float = 50000.0,
    interval_minutes: int = 15,
) -> pd.DataFrame:
    """
    Deterministic regime-switching OHLCV generator (heavy tails, volatility clustering,
    momentum + mean-reversion regimes) for reproducible offline research & tests.
    """
    rng = np.random.default_rng(seed)
    regimes = np.zeros(n_bars, dtype=np.int64)
    # 0 = low-vol mean-reversion, 1 = trending, 2 = high-vol turbulent
    trans = np.array(
        [
            [0.95, 0.03, 0.02],
            [0.04, 0.93, 0.03],
            [0.05, 0.05, 0.90],
        ]
    )
    r_state = 0
    for t in range(n_bars):
        regimes[t] = r_state
        r_state = int(rng.choice(3, p=trans[r_state]))

    log_rets = np.zeros(n_bars, dtype=np.float64)
    vol = 0.0015
    for t in range(1, n_bars):
        reg = regimes[t]
        if reg == 0:
            vol = 0.85 * vol + 0.15 * 0.0012
            drift = -0.18 * log_rets[t - 1]
            eps = rng.standard_t(df=6) * vol * 0.75
        elif reg == 1:
            vol = 0.85 * vol + 0.15 * 0.0020
            drift = 0.22 * log_rets[t - 1] + 0.00015 * np.sign(log_rets[max(0, t - 3) : t].sum() + 1e-9)
            eps = rng.standard_t(df=5) * vol * 0.80
        else:
            vol = 0.80 * vol + 0.20 * 0.0042
            drift = -0.05 * log_rets[t - 1]
            eps = rng.standard_t(df=3.5) * vol * 0.85
        log_rets[t] = np.clip(drift + eps, -0.08, 0.08)

    close = base_price * np.exp(np.cumsum(log_rets))
    open_p = np.roll(close, 1)
    open_p[0] = base_price
    spread = np.abs(rng.normal(0.0, 0.0012, size=n_bars)) * close
    high = np.maximum(open_p, close) + spread
    low = np.minimum(open_p, close) - spread
    volume = (1000.0 + 4000.0 * (np.abs(log_rets) / 0.003)) * rng.lognormal(0.0, 0.35, size=n_bars)

    ts = pd.date_range("2026-01-01", periods=n_bars, freq=f"{interval_minutes}min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def build_causal_dataset(
    df: pd.DataFrame,
    deadband_quantile: float = 0.33,
    min_deadband: float = 0.0004,
) -> pd.DataFrame:
    """
    Build strictly causal features and 3-class target:
      target_cls: 0 = down, 1 = flat, 2 = up.
    Deadband is computed using causal rolling median of |ret_1| to avoid future leakage.
    """
    out = df.copy().reset_index(drop=True)
    close = out["close"]
    log_c = np.log(close)

    out["ret_1"] = log_c.diff(1)
    out["ret_3"] = log_c.diff(3)
    out["ret_6"] = log_c.diff(6)
    out["ret_12"] = log_c.diff(12)
    out["ret_24"] = log_c.diff(24)

    out["vol_12"] = out["ret_1"].rolling(12, min_periods=6).std().fillna(0.001)
    out["vol_48"] = out["ret_1"].rolling(48, min_periods=12).std().fillna(0.001)
    out["vol_ratio"] = out["vol_12"] / (out["vol_48"] + 1e-8)

    ma20 = close.rolling(20, min_periods=5).mean()
    sd20 = close.rolling(20, min_periods=5).std().fillna(1.0)
    out["zscore_20"] = (close - ma20) / (sd20 + 1e-8)

    ma60 = close.rolling(60, min_periods=10).mean()
    sd60 = close.rolling(60, min_periods=10).std().fillna(1.0)
    out["zscore_60"] = (close - ma60) / (sd60 + 1e-8)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema48 = close.ewm(span=48, adjust=False).mean()
    out["ema_diff_12_48"] = (ema12 - ema48) / (close + 1e-8)

    out["range_pct"] = (out["high"] - out["low"]) / (close + 1e-8)
    hl_span = (out["high"] - out["low"]).clip(lower=1e-8)
    out["clv"] = ((2.0 * close - out["high"] - out["low"]) / hl_span).clip(-1.0, 1.0)
    out["body_ratio"] = ((close - out["open"]) / hl_span).clip(-1.0, 1.0)

    dollar_vol = (out["volume"] * close).clip(lower=1e-6)
    raw_amihud = out["ret_1"].abs() / dollar_vol
    amihud_ma = raw_amihud.rolling(24, min_periods=6).mean().clip(lower=1e-12)
    out["amihud_illiq"] = (raw_amihud / amihud_ma).clip(0.0, 10.0).fillna(1.0)

    signed_vol = np.sign(out["ret_1"].fillna(0.0)) * out["volume"]
    obv = signed_vol.cumsum()
    obv_sd = obv.rolling(24, min_periods=6).std().clip(lower=1e-6)
    out["obv_slope"] = ((obv - obv.rolling(12, min_periods=4).mean()) / obv_sd).clip(-5.0, 5.0).fillna(0.0)

    log_hl = np.log((out["high"] / out["low"].clip(lower=1e-8)).clip(lower=1.0))
    out["parkinson_vol"] = np.sqrt((log_hl**2).rolling(12, min_periods=4).mean() / (4.0 * np.log(2.0))).fillna(0.001)
    out["vol_of_vol"] = out["vol_12"].rolling(24, min_periods=6).std().fillna(0.0005)
    neg_ret = out["ret_1"].where(out["ret_1"] < 0.0, 0.0)
    out["downside_vol"] = np.sqrt((neg_ret**2).rolling(24, min_periods=6).mean()).fillna(0.001)

    vol_ma20 = out["volume"].rolling(20, min_periods=5).mean()
    vol_sd20 = out["volume"].rolling(20, min_periods=5).std().fillna(1.0)
    out["vol_z_20"] = (out["volume"] - vol_ma20) / (vol_sd20 + 1e-8)
    out["skew_24"] = out["ret_1"].rolling(24, min_periods=12).skew().fillna(0.0)

    # Causal regime: 0 = low vol, 1 = normal/trend, 2 = high vol
    vr = out["vol_ratio"]
    out["regime"] = np.where(vr < 0.85, 0, np.where(vr > 1.25, 2, 1)).astype(np.int64)

    # Forward 1-bar return
    out["target_ret"] = out["ret_1"].shift(-1)
    causal_scale = (
        out["ret_1"]
        .abs()
        .rolling(120, min_periods=30)
        .quantile(deadband_quantile)
        .bfill()
        .clip(lower=min_deadband)
    )
    out["target_cls"] = np.where(
        out["target_ret"] > causal_scale,
        2,
        np.where(out["target_ret"] < -causal_scale, 0, 1),
    ).astype(np.int64)

    out = out.iloc[65:-1].reset_index(drop=True)
    for col in FEATURE_COLS:
        out[col] = np.nan_to_num(out[col].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return out


@dataclass
class WalkForwardFold:
    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray


@dataclass
class ThreeStageFold:
    fold_id: int
    inner_train_idx: np.ndarray
    cal_val_idx: np.ndarray
    meta_val_idx: np.ndarray
    test_idx: np.ndarray


def walk_forward_splits(
    n_samples: int,
    n_folds: int = 7,
    min_train_frac: float = 0.40,
    purge_gap: int = 5,
) -> List[WalkForwardFold]:
    """Chronological expanding-window walk-forward splits with purge gap."""
    min_train = int(n_samples * min_train_frac)
    avail = n_samples - min_train - purge_gap
    test_size = max(30, avail // n_folds)
    folds: List[WalkForwardFold] = []
    for f in range(n_folds):
        test_start = min_train + f * test_size + purge_gap
        test_end = min(n_samples, test_start + test_size)
        if test_end - test_start < 20:
            break
        train_end = test_start - purge_gap
        folds.append(
            WalkForwardFold(
                fold_id=f,
                train_idx=np.arange(0, train_end),
                test_idx=np.arange(test_start, test_end),
            )
        )
    return folds


def walk_forward_splits_3stage(
    n_samples: int,
    n_folds: int = 7,
    min_train_frac: float = 0.45,
    purge_gap: int = 5,
    cal_frac: float = 0.18,
    meta_frac: float = 0.18,
) -> List[ThreeStageFold]:
    """
    Strict 3-stage walk-forward splits with purge gap between every adjacent block:
      inner_train -> [purge] -> cal_val -> [purge] -> meta_val -> [purge] -> test_df
    """
    min_total_train = int(n_samples * min_train_frac)
    avail = n_samples - min_total_train - purge_gap
    test_size = max(30, avail // n_folds)
    folds: List[ThreeStageFold] = []

    for f in range(n_folds):
        test_start = min_total_train + f * test_size + purge_gap
        test_end = min(n_samples, test_start + test_size)
        if test_end - test_start < 20:
            break

        train_total_end = test_start - purge_gap
        cal_len = max(30, int(train_total_end * cal_frac))
        meta_len = max(30, int(train_total_end * meta_frac))

        meta_end = train_total_end
        meta_start = meta_end - meta_len
        cal_end = meta_start - purge_gap
        cal_start = cal_end - cal_len
        inner_end = cal_start - purge_gap

        if inner_end < 60:
            continue

        folds.append(
            ThreeStageFold(
                fold_id=f,
                inner_train_idx=np.arange(0, inner_end),
                cal_val_idx=np.arange(cal_start, cal_end),
                meta_val_idx=np.arange(meta_start, meta_end),
                test_idx=np.arange(test_start, test_end),
            )
        )
    return folds
