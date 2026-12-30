"""Runner de EXP-05: Inteligencia Colectiva y Fusión Multi-Perspectiva (walk-forward 7 folds)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .collective import (
    compute_pairwise_report_correlation,
    leave_one_out_brier,
    run_all_collective_methods,
)
from .contracts import compute_net_return, multiclass_brier_score
from .data_intelligence import (
    build_causal_dataset,
    fetch_binance_klines,
    generate_synthetic_ohlcv,
    walk_forward_splits,
)
from .specialists import build_default_specialists


def evaluate_series_exp05(
    symbol: str,
    interval: str,
    limit: int = 1500,
    n_folds: int = 7,
    use_testnet: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    raw_df = fetch_binance_klines(symbol, interval, limit=limit, testnet=use_testnet) if use_testnet else None
    source = "binance_testnet"
    if raw_df is None or len(raw_df) < 300:
        mins = {"5m": 5, "15m": 15, "1h": 60}.get(interval, 15)
        raw_df = generate_synthetic_ohlcv(n_bars=limit, seed=seed, interval_minutes=mins)
        source = "synthetic_offline"

    df = build_causal_dataset(raw_df)
    folds = walk_forward_splits(len(df), n_folds=n_folds, purge_gap=5)
    specialists = build_default_specialists()

    indiv_briers: Dict[str, List[float]] = {s.bot_id: [] for s in specialists}
    coll_briers: Dict[str, List[float]] = {}
    coll_rets: Dict[str, List[float]] = {}
    loo_accum: Dict[str, List[float]] = {s.bot_id: [] for s in specialists}
    corrs: List[float] = []

    for fold in folds:
        train_df = df.iloc[fold.train_idx].reset_index(drop=True)
        test_df = df.iloc[fold.test_idx].reset_index(drop=True)
        y_test = test_df["target_cls"].to_numpy(dtype=np.int64)
        r_test = test_df["target_ret"].to_numpy(dtype=np.float64)
        reg_test = test_df["regime"].to_numpy(dtype=np.int64)

        reports = []
        for spec in specialists:
            spec.fit(train_df)
            rep = spec.predict(test_df)
            reports.append(rep)
            indiv_briers[spec.bot_id].append(multiclass_brier_score(y_test, rep.probs))

        corrs.append(compute_pairwise_report_correlation(reports))
        loo = leave_one_out_brier(reports, y_test)
        for bid, delta in loo.items():
            loo_accum[bid].append(delta)

        methods = run_all_collective_methods(reports, y_test, reg_test)
        for m_name, out in methods.items():
            coll_briers.setdefault(m_name, []).append(multiclass_brier_score(y_test, out.probs))
            ret_info = compute_net_return(out.probs, r_test, gate_mask=out.gate_mask)
            coll_rets.setdefault(m_name, []).append(ret_info["net_return_pct"])

    mean_indiv = {k: float(np.mean(v)) for k, v in indiv_briers.items()}
    mean_coll = {k: float(np.mean(v)) for k, v in coll_briers.items()}
    mean_rets = {k: float(np.sum(v)) for k, v in coll_rets.items()}
    mean_loo = {k: float(np.mean(v)) for k, v in loo_accum.items()}

    best_coll_name = min(mean_coll, key=mean_coll.get)
    best_indiv_name = min(mean_indiv, key=mean_indiv.get)
    avg_9_indiv = float(np.mean(list(mean_indiv.values())))

    return {
        "series": f"{symbol} {interval}",
        "source": source,
        "corr_abs": float(np.mean(corrs)),
        "best_collective_name": best_coll_name,
        "best_collective_brier": mean_coll[best_coll_name],
        "avg_9_indiv_brier": avg_9_indiv,
        "delta_vs_avg_indiv": mean_coll[best_coll_name] - avg_9_indiv,
        "best_indiv_name": best_indiv_name,
        "best_indiv_brier": mean_indiv[best_indiv_name],
        "best_collective_net_ret_pct": mean_rets[best_coll_name],
        "loo_brier_x1e3": {k: v * 1000.0 for k, v in mean_loo.items()},
        "all_collective_briers": mean_coll,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMI EXP-05 Collective Intelligence")
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--offline", action="store_true", help="Force deterministic synthetic data")
    parser.add_argument("--out-dir", type=str, default="reports")
    args = parser.parse_args()

    series_list = [
        ("BTCUSDT", "5m", 101),
        ("BTCUSDT", "15m", 102),
        ("ETHUSDT", "5m", 201),
        ("ETHUSDT", "15m", 202),
    ]
    results = [
        evaluate_series_exp05(sym, itv, limit=args.limit, n_folds=args.folds, use_testnet=not args.offline, seed=sd)
        for sym, itv, sd in series_list
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# AMI EXP-05: Inteligencia Colectiva y Fusión Multi-Perspectiva",
        "",
        "| Serie | Fuente | Correlación \\|r\\| | Mejor AMI colectivo | Brier AMI ↓ | Prom. 9 indiv. | Δ vs prom. | Mejor indiv. | Ret. neto AMI |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['series']} | {r['source']} | {r['corr_abs']:.3f} | {r['best_collective_name']} | "
            f"{r['best_collective_brier']:.4f} | {r['avg_9_indiv_brier']:.4f} | {r['delta_vs_avg_indiv']:+.4f} | "
            f"{r['best_indiv_brier']:.4f} ({r['best_indiv_name']}) | {r['best_collective_net_ret_pct']:+.2f}% |"
        )
    (out_dir / "AMI_EXP05_COLLECTIVE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    # Summary plot
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(results))
    w = 0.28
    ax.bar(x - w, [r["avg_9_indiv_brier"] for r in results], width=w, label="Prom. 9 indiv.")
    ax.bar(x, [r["best_collective_brier"] for r in results], width=w, label="Mejor AMI colectivo")
    ax.bar(x + w, [r["best_indiv_brier"] for r in results], width=w, label="Mejor indiv.")
    ax.set_xticks(x)
    ax.set_xticklabels([r["series"] for r in results])
    ax.set_ylabel("Brier Score ↓")
    ax.set_title("EXP-05: Colectivo No Neuronal vs Especialistas Individuales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp05_brier_comparison.png", dpi=140)
    plt.close(fig)
    print(f"EXP-05 completado. Reporte guardado en {out_dir / 'AMI_EXP05_COLLECTIVE_REPORT.md'}")


if __name__ == "__main__":
    main()
