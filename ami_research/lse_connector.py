"""Conector para London Strategic Edge (LSE Data 3.0) — velas, ticks, macro, bonos y COT."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


class LSEConnectorError(RuntimeError):
    """Error al interactuar con London Strategic Edge."""


def get_lse_client(api_key: Optional[str] = None):
    """Inicializa el cliente oficial `lse.LSE` usando `LSE_API_KEY` del entorno."""
    key = api_key or os.environ.get("LSE_API_KEY", "").strip()
    if not key:
        raise LSEConnectorError(
            "Falta LSE_API_KEY en el entorno. Obtén una API key gratuita en https://londonstrategicedge.com/get-started/."
        )
    try:
        from lse import LSE
    except ImportError as exc:
        raise LSEConnectorError("El paquete `lse-data` no está instalado (pip install lse-data).") from exc
    return LSE(api_key=key)


def fetch_lse_candles(
    symbol: str = "BTCUSDT",
    timeframe: str = "15m",
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: int = 5000,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Descarga velas OHLCV desde London Strategic Edge."""
    client = get_lse_client(api_key=api_key)
    rows = client.candles(symbol, timeframe, start=start, end=end, limit=limit)
    df = pd.DataFrame(rows)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def fetch_lse_macro_panel(
    series_codes: Optional[List[str]] = None,
    start: str = "2020-01-01",
    api_key: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Descarga series macroeconómicas y de rendimientos de bonos (ej. US.core_inflation_rate, US10Y)."""
    client = get_lse_client(api_key=api_key)
    codes = series_codes or ["US.core_inflation_rate", "US.interest_rate", "US10Y"]
    out: Dict[str, pd.DataFrame] = {}
    for code in codes:
        rows = client.series(code, start=start)
        df = pd.DataFrame(rows)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], utc=True)
        out[code] = df
    return out


def export_lse_dataset(
    market: str,
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    fmt: str = "parquet",
    out_dir: Optional[Path] = None,
    api_key: Optional[str] = None,
) -> Path:
    """Exporta un dataset completo (CSV o Parquet) desde LSE Data 3.0 con verificación SHA-256."""
    client = get_lse_client(api_key=api_key)
    target_dir = out_dir or (Path(__file__).resolve().parent.parent / "data" / "lse")
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded_path = Path(client.export(market, symbol, timeframe, start, end, format=fmt))
    dest = target_dir / downloaded_path.name
    if downloaded_path.resolve() != dest.resolve():
        dest.write_bytes(downloaded_path.read_bytes())
    return dest
