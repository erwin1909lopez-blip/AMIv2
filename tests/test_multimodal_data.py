"""Tests unitarios para datos multi-fuente (klines, order flow, funding, basis, L2 y cross-asset)."""

from __future__ import annotations

import numpy as np

from ami_research.data_intelligence import (
    MULTIMODAL_FEATURE_COLS,
    build_causal_dataset,
    fetch_multimodal_market_data,
    generate_synthetic_ohlcv,
)


def test_synthetic_multimodal_dataset_populates_all_features() -> None:
    raw = generate_synthetic_ohlcv(n_bars=250, seed=42)
    for col in ("taker_buy_base", "trades", "funding_rate_bps", "basis_bps", "spread_bps", "book_imbalance", "cross_close"):
        assert col in raw.columns

    ds = build_causal_dataset(raw)
    for col in MULTIMODAL_FEATURE_COLS:
        assert col in ds.columns
        assert np.all(np.isfinite(ds[col].to_numpy(dtype=np.float64)))

    # Verify non-trivial variation in multimodal signals (not all zeros)
    assert np.std(ds["taker_buy_ratio"].to_numpy()) > 1e-3
    assert np.std(ds["funding_rate_bps"].to_numpy()) > 1e-3
    assert np.std(ds["cross_ret_1"].to_numpy()) > 1e-5


def test_multimodal_live_or_fallback_tracks_provenance() -> None:
    df, prov = fetch_multimodal_market_data(symbol="BTCUSDT", cross_symbol="ETHUSDT", interval="15m", limit=250, testnet=True)
    assert len(df) >= 200
    assert "klines_orderflow" in prov
    assert "funding_history" in prov
    assert "open_interest_hist" in prov
    assert prov["open_interest_hist"] == "UNAVAILABLE"
    ds = build_causal_dataset(df)
    assert len(ds) > 100
    assert all(c in ds.columns for c in MULTIMODAL_FEATURE_COLS)
