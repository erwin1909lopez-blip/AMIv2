"""Data Intelligence: carga multi-fuente (klines, trades, order book, funding, basis, cross-asset), features causales y splits walk-forward."""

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

MULTIMODAL_FEATURE_COLS = FEATURE_COLS + [
    "taker_buy_ratio",
    "trade_intensity_z",
    "funding_rate_bps",
    "basis_bps",
    "cross_ret_1",
    "cross_corr_24",
    "spread_bps",
    "book_imbalance",
]


def _fapi_base(testnet: bool) -> str:
    return "https://testnet.binancefuture.com" if testnet else "https://fapi.binance.com"


def fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "15m",
    limit: int = 1500,
    testnet: bool = True,
    timeout: int = 10,
) -> Optional[pd.DataFrame]:
    """
    Fetch OHLCV + order-flow klines from Binance Futures Testnet (or Mainnet).
    Preserves quote_volume, trades, taker_buy_base, taker_buy_quote for microstructure features.
    Returns None if unreachable.
    """
    base_url = f"{_fapi_base(testnet)}/fapi/v1/klines"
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
    for col in ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]:
        df[col] = df[col].astype(np.float64)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    return df[["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]]


def fetch_binance_funding_history(
    symbol: str = "BTCUSDT",
    limit: int = 500,
    testnet: bool = True,
    timeout: int = 10,
) -> Optional[pd.DataFrame]:
    """Fetch historical funding rates and mark prices from Binance Futures."""
    url = f"{_fapi_base(testnet)}/fapi/v1/fundingRate"
    try:
        resp = requests.get(url, params={"symbol": symbol, "limit": min(int(limit), 1000)}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return None
        df = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["fundingTime"].astype(np.int64), unit="ms", utc=True)
        df["funding_rate_bps"] = df["fundingRate"].astype(np.float64) * 1e4
        df["mark_price"] = pd.to_numeric(df.get("markPrice", np.nan), errors="coerce")
        return df[["timestamp", "funding_rate_bps", "mark_price"]].sort_values("timestamp").reset_index(drop=True)
    except Exception:
        return None


def fetch_binance_orderbook_snapshot(
    symbol: str = "BTCUSDT",
    limit: int = 50,
    testnet: bool = True,
    timeout: int = 10,
) -> Optional[Dict[str, float]]:
    """Fetch live L2 order book depth snapshot and compute spread_bps & top-of-book imbalance."""
    url = f"{_fapi_base(testnet)}/fapi/v1/depth"
    try:
        resp = requests.get(url, params={"symbol": symbol, "limit": int(limit)}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        bids = data.get("bids", [])
        asks = data.get("asks", [])
        if not bids or not asks:
            return None
        best_bid = float(bids[0][0])
        best_ask = float(asks[0][0])
        mid = 0.5 * (best_bid + best_ask)
        spread_bps = ((best_ask - best_bid) / max(mid, 1e-8)) * 1e4
        bid_usd = sum(float(p) * float(q) for p, q in bids[:20])
        ask_usd = sum(float(p) * float(q) for p, q in asks[:20])
        imbalance = (bid_usd - ask_usd) / max(bid_usd + ask_usd, 1e-8)
        return {
            "spread_bps": float(spread_bps),
            "book_imbalance": float(imbalance),
            "bid_depth_usd": float(bid_usd),
            "ask_depth_usd": float(ask_usd),
        }
    except Exception:
        return None


def fetch_binance_premium_index(
    symbol: str = "BTCUSDT",
    testnet: bool = True,
    timeout: int = 10,
) -> Optional[Dict[str, float]]:
    """Fetch live mark price, index price, basis_bps, and last funding rate."""
    url = f"{_fapi_base(testnet)}/fapi/v1/premiumIndex"
    try:
        resp = requests.get(url, params={"symbol": symbol}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        mark_p = float(data["markPrice"])
        index_p = float(data["indexPrice"])
        basis_bps = ((mark_p - index_p) / max(index_p, 1e-8)) * 1e4
        return {
            "mark_price": mark_p,
            "index_price": index_p,
            "basis_bps": float(basis_bps),
            "last_funding_bps": float(data.get("lastFundingRate", 0.0)) * 1e4,
        }
    except Exception:
        return None


def fetch_binance_agg_trades(
    symbol: str = "BTCUSDT",
    limit: int = 500,
    testnet: bool = True,
    timeout: int = 10,
) -> Optional[Dict[str, float]]:
    """Fetch recent aggregated trades and compute taker buy ratio & trade size dispersion."""
    url = f"{_fapi_base(testnet)}/fapi/v1/aggTrades"
    try:
        resp = requests.get(url, params={"symbol": symbol, "limit": min(int(limit), 1000)}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return None
        qty = np.array([float(t["q"]) for t in data], dtype=np.float64)
        is_buyer_maker = np.array([bool(t["m"]) for t in data], dtype=bool)
        # m=True means buyer is maker => taker is seller; m=False => taker is buyer
        taker_buy_vol = float(np.sum(qty[~is_buyer_maker]))
        total_vol = float(np.sum(qty))
        return {
            "agg_taker_buy_ratio": (taker_buy_vol / max(total_vol, 1e-8)) - 0.5,
            "agg_trade_count": float(len(data)),
            "agg_avg_size": float(np.mean(qty)),
        }
    except Exception:
        return None


def fetch_multimodal_market_data(
    symbol: str = "BTCUSDT",
    cross_symbol: str = "ETHUSDT",
    interval: str = "15m",
    limit: int = 1500,
    testnet: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Carga un panel multi-fuente causal (klines + order flow + funding histórico +
    cross-asset + snapshot L2/premium/aggTrades) y registra explícitamente la procedencia
    de cada fuente sin fabricar observaciones faltantes.
    """
    provenance: Dict[str, str] = {}
    primary = fetch_binance_klines(symbol=symbol, interval=interval, limit=limit, testnet=testnet)
    if primary is None or len(primary) < 200:
        mins = {"5m": 5, "15m": 15, "1h": 60}.get(interval, 15)
        synth = generate_synthetic_ohlcv(n_bars=limit, seed=42, interval_minutes=mins)
        provenance = {
            "klines_orderflow": "SYNTHETIC_OFFLINE",
            "funding_history": "SYNTHETIC_OFFLINE",
            "cross_asset": "SYNTHETIC_OFFLINE",
            "order_book_l2": "SYNTHETIC_OFFLINE",
            "premium_basis": "SYNTHETIC_OFFLINE",
            "agg_trades": "SYNTHETIC_OFFLINE",
            "open_interest_hist": "UNAVAILABLE",
            "macro_news_onchain": "UNAVAILABLE",
        }
        return synth, provenance

    df = primary.copy()
    provenance["klines_orderflow"] = "LIVE_TESTNET" if testnet else "LIVE_MAINNET"

    # 1. Causal historical funding rate + mark price merge_asof (backward only)
    funding_df = fetch_binance_funding_history(symbol=symbol, limit=1000, testnet=testnet)
    if funding_df is not None and not funding_df.empty:
        df = pd.merge_asof(
            df.sort_values("timestamp"),
            funding_df.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        df["funding_rate_bps"] = df["funding_rate_bps"].ffill().fillna(0.0)
        df["basis_bps"] = np.where(
            np.isfinite(df["mark_price"]),
            ((df["mark_price"] - df["close"]) / df["close"].clip(lower=1e-8)) * 1e4,
            0.0,
        )
        provenance["funding_history"] = "LIVE_TESTNET" if testnet else "LIVE_MAINNET"
    else:
        df["funding_rate_bps"] = np.nan
        df["basis_bps"] = np.nan
        provenance["funding_history"] = "UNAVAILABLE"

    # 2. Cross-asset (e.g. ETHUSDT) causal merge
    cross_df = fetch_binance_klines(symbol=cross_symbol, interval=interval, limit=limit, testnet=testnet)
    if cross_df is not None and not cross_df.empty:
        cross_sub = cross_df[["timestamp", "close"]].rename(columns={"close": "cross_close"})
        df = pd.merge_asof(
            df.sort_values("timestamp"),
            cross_sub.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        provenance["cross_asset"] = f"LIVE_{cross_symbol}"
    else:
        df["cross_close"] = np.nan
        provenance["cross_asset"] = "UNAVAILABLE"

    # 3. Live L2 depth & premium index (attached to latest bar only; historical L2 not fabricated)
    ob = fetch_binance_orderbook_snapshot(symbol=symbol, limit=50, testnet=testnet)
    df["spread_bps"] = np.nan
    df["book_imbalance"] = np.nan
    if ob is not None:
        df.loc[df.index[-1], "spread_bps"] = ob["spread_bps"]
        df.loc[df.index[-1], "book_imbalance"] = ob["book_imbalance"]
        provenance["order_book_l2"] = "LIVE_LATEST_SNAPSHOT"
    else:
        provenance["order_book_l2"] = "UNAVAILABLE"

    prem = fetch_binance_premium_index(symbol=symbol, testnet=testnet)
    if prem is not None:
        df.loc[df.index[-1], "basis_bps"] = prem["basis_bps"]
        provenance["premium_basis"] = "LIVE_LATEST_SNAPSHOT"
    else:
        provenance["premium_basis"] = "UNAVAILABLE"

    agg = fetch_binance_agg_trades(symbol=symbol, limit=500, testnet=testnet)
    provenance["agg_trades"] = "LIVE_LATEST_SNAPSHOT" if agg is not None else "UNAVAILABLE"
    provenance["open_interest_hist"] = "UNAVAILABLE"
    provenance["macro_news_onchain"] = "UNAVAILABLE"

    return df.reset_index(drop=True), provenance


def generate_synthetic_ohlcv(
    n_bars: int = 2500,
    seed: int = 42,
    base_price: float = 50000.0,
    interval_minutes: int = 15,
) -> pd.DataFrame:
    """
    Deterministic regime-switching multi-modal market generator (OHLCV + order flow,
    funding, basis, L2 spread/imbalance and cross-asset series) for offline research & tests.
    """
    rng = np.random.default_rng(seed)
    regimes = np.zeros(n_bars, dtype=np.int64)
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
    quote_volume = volume * close
    trades = np.maximum(50.0, volume * rng.uniform(1.5, 4.0, size=n_bars))

    # Order flow & derivatives consistent with return & regime
    buy_frac = np.clip(0.5 + 12.0 * log_rets + rng.normal(0.0, 0.05, size=n_bars), 0.1, 0.9)
    taker_buy_base = volume * buy_frac
    funding_rate_bps = np.clip(1.0 + 80.0 * pd.Series(log_rets).rolling(16, min_periods=1).mean().to_numpy() + rng.normal(0.0, 0.3, size=n_bars), -10.0, 15.0)
    basis_bps = np.clip(funding_rate_bps * 1.5 + rng.normal(0.0, 1.0, size=n_bars), -20.0, 30.0)
    spread_bps = np.clip(1.0 + np.where(regimes == 2, 2.5, 0.5) + np.abs(rng.normal(0.0, 0.5, size=n_bars)), 0.4, 20.0)
    book_imbalance = np.clip(buy_frac - 0.5 + rng.normal(0.0, 0.08, size=n_bars), -0.9, 0.9)
    cross_rets = 0.85 * log_rets + rng.normal(0.0, 0.0012, size=n_bars)
    cross_close = (base_price * 0.06) * np.exp(np.cumsum(cross_rets))

    ts = pd.date_range("2026-01-01", periods=n_bars, freq=f"{interval_minutes}min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": quote_volume,
            "trades": trades,
            "taker_buy_base": taker_buy_base,
            "funding_rate_bps": funding_rate_bps,
            "basis_bps": basis_bps,
            "spread_bps": spread_bps,
            "book_imbalance": book_imbalance,
            "cross_close": cross_close,
        }
    )


def build_causal_dataset(
    df: pd.DataFrame,
    deadband_quantile: float = 0.33,
    min_deadband: float = 0.0004,
) -> pd.DataFrame:
    """
    Build strictly causal features (price, volatility, microstructure, order-flow,
    derivatives & cross-asset) and 3-class target:
      target_cls: 0 = down, 1 = flat, 2 = up.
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

    # Multi-modal causal features (order flow, derivatives, cross-asset, L2)
    if "taker_buy_base" in out.columns:
        ratio = out["taker_buy_base"] / out["volume"].clip(lower=1e-8)
        out["taker_buy_ratio"] = (ratio - 0.5).clip(-0.5, 0.5).fillna(0.0)
    else:
        out["taker_buy_ratio"] = 0.0

    if "trades" in out.columns:
        tr_ma = out["trades"].rolling(20, min_periods=5).mean()
        tr_sd = out["trades"].rolling(20, min_periods=5).std().fillna(1.0)
        out["trade_intensity_z"] = ((out["trades"] - tr_ma) / (tr_sd + 1e-8)).clip(-5.0, 5.0).fillna(0.0)
    else:
        out["trade_intensity_z"] = 0.0

    out["funding_rate_bps"] = pd.to_numeric(out.get("funding_rate_bps", 0.0), errors="coerce").fillna(0.0)
    out["basis_bps"] = pd.to_numeric(out.get("basis_bps", 0.0), errors="coerce").fillna(0.0)

    if "cross_close" in out.columns and out["cross_close"].notna().sum() > 10:
        cross_log = np.log(out["cross_close"].clip(lower=1e-8))
        out["cross_ret_1"] = cross_log.diff(1).fillna(0.0)
        out["cross_corr_24"] = out["ret_1"].rolling(24, min_periods=8).corr(out["cross_ret_1"]).fillna(0.0)
    else:
        out["cross_ret_1"] = 0.0
        out["cross_corr_24"] = 0.0

    out["spread_bps"] = pd.to_numeric(out.get("spread_bps", 0.0), errors="coerce").fillna(0.0)
    out["book_imbalance"] = pd.to_numeric(out.get("book_imbalance", 0.0), errors="coerce").fillna(0.0)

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
    for col in MULTIMODAL_FEATURE_COLS:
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
