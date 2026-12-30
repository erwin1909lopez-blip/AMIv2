"""Runner de EXP-08: Escalabilidad progresiva (10, 25, 50, 100, 250, 500 bots) y fusión jerárquica 500."""

from __future__ import annotations

import argparse
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .calibration import CausalTemperatureCalibrator, SimplexStacker
from .contracts import compute_net_return, multiclass_brier_score, multiclass_log_loss
from .data_intelligence import (
    build_causal_dataset,
    fetch_binance_klines,
    generate_synthetic_ohlcv,
    walk_forward_splits_3stage,
)
from .swarm_500 import Swarm500Runtime

SCALES = [10, 25, 50, 100, 250, 500]


def benchmark_scales(df_train, df_test) -> List[Dict[str, object]]:
    y_test = df_test["target_cls"].to_numpy(dtype=np.int64)
    rows: List[Dict[str, object]] = []

    for n in SCALES:
        tracemalloc.start()
        t0 = time.perf_counter()
        runtime = Swarm500Runtime(n_bots=n)
        runtime.fit(df_train)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        reports = runtime.predict_reports(df_test)
        hier = runtime.aggregate_hierarchical(reports)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        brier = multiclass_brier_score(y_test, hier["probs"])
        logloss = multiclass_log_loss(y_test, hier["probs"])
        rows.append(
            {
                "n_bots": n,
                "fit_ms": fit_ms,
                "pred_ms": pred_ms,
                "total_ms": fit_ms + pred_ms,
                "peak_mb": peak_bytes / (1024.0 * 1024.0),
                "brier": brier,
                "logloss": logloss,
            }
        )
    return rows


def evaluate_500_walkforward(df, n_folds: int = 5) -> Dict[str, object]:
    """Evaluate full 500-bot hierarchical swarm with 3-stage causal calibration across 10 departments."""
    folds = walk_forward_splits_3stage(len(df), n_folds=n_folds, purge_gap=5)
    raw_briers: List[float] = []
    cal_dept_briers: List[float] = []
    simplex_briers: List[float] = []
    simplex_rets: List[float] = []
    dept_briers_accum: Dict[str, List[float]] = {}

    for fold in folds:
        inner_df = df.iloc[fold.inner_train_idx].reset_index(drop=True)
        cal_df = df.iloc[fold.cal_val_idx].reset_index(drop=True)
        meta_df = df.iloc[fold.meta_val_idx].reset_index(drop=True)
        test_df = df.iloc[fold.test_idx].reset_index(drop=True)

        y_cal = cal_df["target_cls"].to_numpy(dtype=np.int64)
        y_meta = meta_df["target_cls"].to_numpy(dtype=np.int64)
        y_test = test_df["target_cls"].to_numpy(dtype=np.int64)
        r_test = test_df["target_ret"].to_numpy(dtype=np.float64)

        swarm = Swarm500Runtime(n_bots=500).fit(inner_df)
        hier_cal = swarm.aggregate_hierarchical(swarm.predict_reports(cal_df))
        hier_meta = swarm.aggregate_hierarchical(swarm.predict_reports(meta_df))
        hier_test = swarm.aggregate_hierarchical(swarm.predict_reports(test_df))

        raw_briers.append(multiclass_brier_score(y_test, hier_test["probs"]))

        # Calibrate each of the 10 department aggregates causally on cal_df
        cal_dept_meta = []
        cal_dept_test = []
        for idx, d_rep_cal in enumerate(hier_cal["dept_reports"]):
            calibrator = CausalTemperatureCalibrator(max_lambda_prior=0.35).fit(d_rep_cal.probs, y_cal)
            cal_dept_meta.append(calibrator.transform_report(hier_meta["dept_reports"][idx]))
            d_test_cal = calibrator.transform_report(hier_test["dept_reports"][idx])
            cal_dept_test.append(d_test_cal)
            dept_briers_accum.setdefault(d_test_cal.bot_id, []).append(
                multiclass_brier_score(y_test, d_test_cal.probs)
            )

        cal_equal = np.mean(np.stack([r.probs for r in cal_dept_test], axis=0), axis=0)
        cal_dept_briers.append(multiclass_brier_score(y_test, cal_equal))

        stacker = SimplexStacker(l2_uniform_reg=0.02).fit(cal_dept_meta, y_meta)
        s_out = stacker.predict(cal_dept_test)
        simplex_briers.append(multiclass_brier_score(y_test, s_out.probs))
        simplex_rets.append(compute_net_return(s_out.probs, r_test)["net_return_pct"])

    return {
        "n_folds": len(folds),
        "raw_500_brier": float(np.mean(raw_briers)),
        "cal_dept_equal_brier": float(np.mean(cal_dept_briers)),
        "cal_dept_simplex_brier": float(np.mean(simplex_briers)),
        "simplex_net_ret_pct": float(np.sum(simplex_rets)),
        "dept_briers": {k: float(np.mean(v)) for k, v in sorted(dept_briers_accum.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMI EXP-08 Scalability & 500-Bot Swarm")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out-dir", type=str, default="reports")
    args = parser.parse_args()

    raw_df = (
        fetch_binance_klines(args.symbol, args.interval, limit=args.limit, testnet=True)
        if not args.offline
        else None
    )
    source = "binance_testnet"
    if raw_df is None or len(raw_df) < 500:
        raw_df = generate_synthetic_ohlcv(n_bars=args.limit, seed=42)
        source = "synthetic_offline"

    df = build_causal_dataset(raw_df)
    split = int(len(df) * 0.7)
    bench = benchmark_scales(df.iloc[:split].reset_index(drop=True), df.iloc[split + 5 :].reset_index(drop=True))
    wf500 = evaluate_500_walkforward(df, n_folds=5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# AMI EXP-08: Escalabilidad y Enjambre de 500 Bots ({args.symbol} {args.interval}, {source})",
        "",
        "## Benchmark por Escala (10 → 500 bots)",
        "",
        "| Bots | Fit (ms) | Predict + Fusión (ms) | Total (ms) | Memoria pico (MB) | Brier ↓ | LogLoss ↓ |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bench:
        lines.append(
            f"| {r['n_bots']} | {r['fit_ms']:.1f} | {r['pred_ms']:.1f} | {r['total_ms']:.1f} | "
            f"{r['peak_mb']:.2f} | {r['brier']:.4f} | {r['logloss']:.4f} |"
        )

    lines.extend([
        "",
        "## Evaluación Walk-Forward 500 Bots (10 Departamentos, Pipeline 3 Etapas)",
        "",
        f"- **RAW 500 (jerárquico igual):** {wf500['raw_500_brier']:.4f}",
        f"- **CAL 10 Departamentos (igual):** {wf500['cal_dept_equal_brier']:.4f}",
        f"- **AMI_500_simplex_stack:** **{wf500['cal_dept_simplex_brier']:.4f}** (Retorno neto: `{wf500['simplex_net_ret_pct']:+.2f}%`)",
        "",
        "| Departamento (50 bots c/u) | Brier Calibrado ↓ |",
        "|---|---:|",
    ])
    for d_id, d_b in wf500["dept_briers"].items():
        lines.append(f"| {d_id} | {d_b:.4f} |")

    (out_dir / "AMI_EXP08_SWARM500_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    ns = [r["n_bots"] for r in bench]
    ms = [r["total_ms"] for r in bench]
    mbs = [r["peak_mb"] for r in bench]
    ax1.plot(ns, ms, marker="o", label="Tiempo total (ms)")
    ax1.set_xlabel("Número de bots activos")
    ax1.set_ylabel("Latencia total (ms)")
    ax2 = ax1.twinx()
    ax2.plot(ns, mbs, marker="s", color="tab:orange", linestyle="--", label="Memoria pico (MB)")
    ax2.set_ylabel("Memoria pico (MB)")
    fig.suptitle("EXP-08: Escalabilidad Ligera de AMI (10 → 500 bots)")
    fig.tight_layout()
    fig.savefig(out_dir / "exp08_scalability_500.png", dpi=140)
    plt.close(fig)
    print(f"EXP-08 completado. Reporte guardado en {out_dir / 'AMI_EXP08_SWARM500_REPORT.md'}")


if __name__ == "__main__":
    main()
