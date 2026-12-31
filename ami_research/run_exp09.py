"""EXP-09: Ablaciones de datos y registro explícito de fuentes no disponibles (Sección 13 y 16)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import CausalTemperatureCalibrator, SimplexStacker
from .contracts import SpecialistReport, directional_ic, multiclass_brier_score, multiclass_log_loss
from .data_intelligence import (
    FEATURE_COLS,
    build_causal_dataset,
    fetch_binance_klines,
    generate_synthetic_ohlcv,
    walk_forward_splits_3stage,
)
from .specialists import ARRidgeSpecialist, build_default_specialists


ABLATION_GROUPS: Dict[str, List[str]] = {
    "price_returns_only": ["ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "zscore_20", "zscore_60", "ema_diff_12_48"],
    "price_plus_volatility": [
        "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "zscore_20", "zscore_60", "ema_diff_12_48",
        "vol_12", "vol_48", "vol_ratio", "range_pct", "skew_24",
    ],
    "price_plus_volume": [
        "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "zscore_20", "zscore_60", "ema_diff_12_48",
        "vol_z_20",
    ],
    "full_available_ohlcv": list(FEATURE_COLS),
}

UNAVAILABLE_SOURCES: Dict[str, str] = {
    "order_book_l2": "UNAVAILABLE (sin feed L2 histórico en klines REST)",
    "derivatives_funding_oi": "UNAVAILABLE (sin serie histórica de funding/OI adjunta)",
    "macro_fundamentals": "UNAVAILABLE (sin feed macroeconómico externo)",
    "news_sentiment": "UNAVAILABLE (sin feed de noticias/sentimiento)",
    "onchain_flows": "UNAVAILABLE (sin feed on-chain)",
}


def _zero_out_unused_features(df: pd.DataFrame, active_cols: List[str]) -> pd.DataFrame:
    masked = df.copy()
    for col in FEATURE_COLS:
        if col not in active_cols and col in masked.columns:
            masked[col] = 0.0
    return masked


def run_exp09(
    symbol: str = "BTCUSDT",
    interval: str = "15m",
    n_bars: int = 3000,
    use_testnet: bool = True,
    reports_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, float]]:
    raw_df = fetch_binance_klines(symbol, interval, limit=n_bars, testnet=use_testnet) if use_testnet else None
    data_source = "binance_testnet"
    if raw_df is None or len(raw_df) < 400:
        raw_df = generate_synthetic_ohlcv(n_bars=n_bars, seed=42, interval_minutes=15)
        data_source = "synthetic_offline"

    df = build_causal_dataset(raw_df)
    folds = walk_forward_splits_3stage(len(df), n_folds=5, purge_gap=5)

    ablation_results: Dict[str, Dict[str, float]] = {}

    for group_name, active_cols in ABLATION_GROUPS.items():
        all_probs: List[np.ndarray] = []
        all_y: List[np.ndarray] = []
        all_ret: List[np.ndarray] = []
        all_sig: List[np.ndarray] = []

        for fold in folds:
            inner_df = _zero_out_unused_features(df.iloc[fold.inner_train_idx].reset_index(drop=True), active_cols)
            cal_df = _zero_out_unused_features(df.iloc[fold.cal_val_idx].reset_index(drop=True), active_cols)
            meta_df = _zero_out_unused_features(df.iloc[fold.meta_val_idx].reset_index(drop=True), active_cols)
            test_df = _zero_out_unused_features(df.iloc[fold.test_idx].reset_index(drop=True), active_cols)

            y_cal = cal_df["target_cls"].to_numpy(dtype=np.int64)
            y_meta = meta_df["target_cls"].to_numpy(dtype=np.int64)

            specs = build_default_specialists()
            cal_meta: List[SpecialistReport] = []
            cal_test: List[SpecialistReport] = []
            for sp in specs:
                sp.fit(inner_df)
                r_cal = sp.predict(cal_df)
                r_meta = sp.predict(meta_df)
                r_test = sp.predict(test_df)
                cal = CausalTemperatureCalibrator(max_lambda_prior=0.40, l2_lambda_reg=0.002).fit(r_cal.probs, y_cal)
                cal_meta.append(
                    SpecialistReport(r_meta.bot_id, r_meta.family, cal.transform(r_meta.probs), r_meta.expected_return, r_meta.uncertainty)
                )
                cal_test.append(
                    SpecialistReport(r_test.bot_id, r_test.family, cal.transform(r_test.probs), r_test.expected_return, r_test.uncertainty)
                )

            stacker = SimplexStacker(l2_uniform_reg=0.02).fit(cal_meta, y_meta)
            out = stacker.predict(cal_test)
            all_probs.append(out.probs)
            all_y.append(test_df["target_cls"].to_numpy(dtype=np.int64))
            all_ret.append(test_df["target_ret"].to_numpy(dtype=np.float64))
            all_sig.append(out.probs[:, 2] - out.probs[:, 0])

        p_cat = np.vstack(all_probs)
        y_cat = np.concatenate(all_y)
        r_cat = np.concatenate(all_ret)
        s_cat = np.concatenate(all_sig)
        ablation_results[group_name] = {
            "brier": multiclass_brier_score(y_cat, p_cat),
            "log_loss": multiclass_log_loss(y_cat, p_cat),
            "ic": directional_ic(s_cat, r_cat),
            "n_features": float(len(active_cols)),
        }

    out_dir = reports_dir or (Path(__file__).resolve().parent.parent / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = list(ablation_results.keys())
    briers = [ablation_results[n]["brier"] for n in names]
    ax.barh(names, briers, color="#2563eb")
    ax.set_xlim(min(briers) - 0.002, max(briers) + 0.002)
    ax.set_xlabel("Brier Score ↓")
    ax.set_title(f"AMI EXP-09: Ablación de Datos ({symbol} {interval}, {data_source})")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "exp09_data_ablations.png", dpi=150)
    plt.close(fig)

    lines = [
        f"# AMI EXP-09: Ablaciones de Datos y Disponibilidad ({symbol} {interval}, {data_source})",
        "",
        "## Resultados por Grupo de Features Causales",
        "",
        "| Grupo | # Features | Brier ↓ | LogLoss ↓ | Directional IC ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in ablation_results.items():
        lines.append(
            f"| {name} | {int(m['n_features'])} | {m['brier']:.4f} | {m['log_loss']:.4f} | {m['ic']:+.4f} |"
        )
    lines.extend(["", "## Fuentes Externas Marcadas Explícitamente como No Disponibles", ""])
    for src, status in UNAVAILABLE_SOURCES.items():
        lines.append(f"- **{src}:** `{status}`")
    (out_dir / "AMI_EXP09_DATA_ABLATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    return ablation_results


if __name__ == "__main__":
    print("EXP-09 completed:", run_exp09())
