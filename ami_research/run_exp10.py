"""EXP-10: Generalización por régimen (alcista, bajista, lateral y transiciones de régimen)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import CausalTemperatureCalibrator, SimplexStacker
from .contracts import (
    SpecialistReport,
    compute_net_return,
    directional_ic,
    multiclass_brier_score,
    multiclass_log_loss,
)
from .data_intelligence import (
    build_causal_dataset,
    fetch_binance_klines,
    generate_synthetic_ohlcv,
    walk_forward_splits_3stage,
)
from .specialists import build_default_specialists


def classify_market_regimes(df: pd.DataFrame) -> np.ndarray:
    """
    Etiqueta causalmente cada barra usando solo información pasada/actual:
      - BULL: tendencia positiva (ema_diff_12_48 > 0.0015)
      - BEAR: tendencia negativa (ema_diff_12_48 < -0.0015)
      - SIDEWAYS: rango lateral
    """
    ema_diff = df["ema_diff_12_48"].to_numpy(dtype=np.float64)
    labels = np.full(len(df), "SIDEWAYS", dtype=object)
    labels[ema_diff > 0.0015] = "BULL"
    labels[ema_diff < -0.0015] = "BEAR"
    return labels


def run_exp10(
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

    all_probs: List[np.ndarray] = []
    all_test_dfs: List[pd.DataFrame] = []

    for fold in folds:
        inner_df = df.iloc[fold.inner_train_idx].reset_index(drop=True)
        cal_df = df.iloc[fold.cal_val_idx].reset_index(drop=True)
        meta_df = df.iloc[fold.meta_val_idx].reset_index(drop=True)
        test_df = df.iloc[fold.test_idx].reset_index(drop=True)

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
        all_test_dfs.append(test_df)

    oos_df = pd.concat(all_test_dfs, ignore_index=True)
    probs = np.vstack(all_probs)
    y_true = oos_df["target_cls"].to_numpy(dtype=np.int64)
    ret_true = oos_df["target_ret"].to_numpy(dtype=np.float64)
    regimes = classify_market_regimes(oos_df)

    transitions = np.zeros(len(regimes), dtype=bool)
    transitions[1:] = regimes[1:] != regimes[:-1]

    subsets: Dict[str, np.ndarray] = {
        "ALL": np.ones(len(regimes), dtype=bool),
        "BULL": regimes == "BULL",
        "BEAR": regimes == "BEAR",
        "SIDEWAYS": regimes == "SIDEWAYS",
        "TRANSITION": transitions,
    }

    regime_metrics: Dict[str, Dict[str, float]] = {}
    for name, mask in subsets.items():
        cnt = int(np.sum(mask))
        if cnt < 5:
            regime_metrics[name] = {"count": float(cnt), "brier": 0.0, "log_loss": 0.0, "ic": 0.0, "net_return_pct": 0.0}
            continue
        p_sub = probs[mask]
        y_sub = y_true[mask]
        r_sub = ret_true[mask]
        sig_sub = p_sub[:, 2] - p_sub[:, 0]
        net = compute_net_return(p_sub, r_sub, confidence_threshold=0.38, cost_bps_per_side=5.0)
        regime_metrics[name] = {
            "count": float(cnt),
            "brier": multiclass_brier_score(y_sub, p_sub),
            "log_loss": multiclass_log_loss(y_sub, p_sub),
            "ic": directional_ic(sig_sub, r_sub),
            "net_return_pct": net["net_return_pct"],
        }

    out_dir = reports_dir or (Path(__file__).resolve().parent.parent / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    reg_names = [k for k in ("BULL", "BEAR", "SIDEWAYS", "TRANSITION") if regime_metrics[k]["count"] >= 5]
    briers = [regime_metrics[k]["brier"] for k in reg_names]
    ax.bar(reg_names, briers, color=["#16a34a", "#dc2626", "#64748b", "#d97706"][: len(reg_names)])
    ax.set_ylabel("Brier Score ↓")
    ax.set_title(f"AMI EXP-10: Generalización por Régimen ({symbol} {interval}, {data_source})")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "exp10_regime_generalization.png", dpi=150)
    plt.close(fig)

    lines = [
        f"# AMI EXP-10: Generalización por Régimen ({symbol} {interval}, {data_source})",
        "",
        "| Régimen | Barras | Brier ↓ | LogLoss ↓ | Directional IC ↑ | Retorno Neto (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in regime_metrics.items():
        lines.append(
            f"| {name} | {int(m['count'])} | {m['brier']:.4f} | {m['log_loss']:.4f} | {m['ic']:+.4f} | {m['net_return_pct']:+.2f}% |"
        )
    (out_dir / "AMI_EXP10_REGIME_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return regime_metrics


if __name__ == "__main__":
    print("EXP-10 completed:", run_exp10())
