"""Runner de EXP-05v2: Calibración causal (3 etapas con purge gap) + Simplex & Online BMA."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .calibration import CausalTemperatureCalibrator, OnlineBMA, SimplexStacker
from .collective import equal_weight_pool, leave_one_out_brier
from .contracts import compute_net_return, directional_ic, multiclass_brier_score, multiclass_log_loss
from .data_intelligence import (
    build_causal_dataset,
    fetch_binance_klines,
    generate_synthetic_ohlcv,
    walk_forward_splits_3stage,
)
from .specialists import build_default_specialists


def _resolve_calibrator_hparams(interval: str, cal_mode: str) -> tuple[float, float]:
    if cal_mode == "temp_only":
        return 0.0, 0.0
    if cal_mode == "reg_lambda":
        return 0.15, 0.01
    if cal_mode == "full":
        return 0.40, 0.002
    # auto: regularized shrinkage on 5m (fast class drift), standard on 15m/1h
    if interval == "5m":
        return 0.15, 0.01
    return 0.40, 0.002


def evaluate_series_exp05v2(
    symbol: str,
    interval: str,
    limit: int = 10000,
    n_folds: int = 7,
    use_testnet: bool = True,
    seed: int = 42,
    cal_mode: str = "auto",
) -> Dict[str, object]:
    raw_df = fetch_binance_klines(symbol, interval, limit=limit, testnet=use_testnet) if use_testnet else None
    source = "binance_testnet"
    if raw_df is None or len(raw_df) < 400:
        mins = {"5m": 5, "15m": 15, "1h": 60}.get(interval, 15)
        raw_df = generate_synthetic_ohlcv(n_bars=limit, seed=seed, interval_minutes=mins)
        source = "synthetic_offline"

    df = build_causal_dataset(raw_df)
    folds = walk_forward_splits_3stage(len(df), n_folds=n_folds, purge_gap=5)
    specialists = build_default_specialists()

    max_lam, l2_lam = _resolve_calibrator_hparams(interval, cal_mode)

    raw_indiv_brier: Dict[str, List[float]] = {s.bot_id: [] for s in specialists}
    cal_indiv_brier: Dict[str, List[float]] = {s.bot_id: [] for s in specialists}
    learned_temps: List[float] = []
    learned_lams: List[float] = []

    raw_pool_briers: List[float] = []
    cal_pool_briers: List[float] = []
    simplex_briers: List[float] = []
    bma_briers: List[float] = []
    bma_logloss: List[float] = []
    bma_ic: List[float] = []
    cal_pool_rets: List[float] = []
    simplex_rets: List[float] = []
    bma_rets: List[float] = []
    loo_raw_accum: Dict[str, List[float]] = {s.bot_id: [] for s in specialists}
    loo_cal_accum: Dict[str, List[float]] = {s.bot_id: [] for s in specialists}
    folds_beat_best_raw = 0

    for fold in folds:
        inner_df = df.iloc[fold.inner_train_idx].reset_index(drop=True)
        cal_df = df.iloc[fold.cal_val_idx].reset_index(drop=True)
        meta_df = df.iloc[fold.meta_val_idx].reset_index(drop=True)
        test_df = df.iloc[fold.test_idx].reset_index(drop=True)

        y_cal = cal_df["target_cls"].to_numpy(dtype=np.int64)
        y_meta = meta_df["target_cls"].to_numpy(dtype=np.int64)
        y_test = test_df["target_cls"].to_numpy(dtype=np.int64)
        r_test = test_df["target_ret"].to_numpy(dtype=np.float64)

        raw_reports_test = []
        cal_reports_meta = []
        cal_reports_test = []

        for spec in specialists:
            spec.fit(inner_df)
            rep_cal = spec.predict(cal_df)
            rep_meta = spec.predict(meta_df)
            rep_test = spec.predict(test_df)

            calibrator = CausalTemperatureCalibrator(
                max_lambda_prior=max_lam, l2_lambda_reg=l2_lam
            ).fit(rep_cal.probs, y_cal)
            learned_temps.append(calibrator.params_.temperature)
            learned_lams.append(calibrator.params_.lambda_prior)

            cal_rep_meta = calibrator.transform_report(rep_meta)
            cal_rep_test = calibrator.transform_report(rep_test)

            raw_reports_test.append(rep_test)
            cal_reports_meta.append(cal_rep_meta)
            cal_reports_test.append(cal_rep_test)

            raw_indiv_brier[spec.bot_id].append(multiclass_brier_score(y_test, rep_test.probs))
            cal_indiv_brier[spec.bot_id].append(multiclass_brier_score(y_test, cal_rep_test.probs))

        raw_pool = equal_weight_pool(raw_reports_test)
        cal_pool = equal_weight_pool(cal_reports_test)
        raw_pool_briers.append(multiclass_brier_score(y_test, raw_pool.probs))
        cal_pool_briers.append(multiclass_brier_score(y_test, cal_pool.probs))
        cal_pool_rets.append(compute_net_return(cal_pool.probs, r_test)["net_return_pct"])

        stacker = SimplexStacker(l2_uniform_reg=0.01).fit(cal_reports_meta, y_meta)
        simplex_out = stacker.predict(cal_reports_test)
        s_brier = multiclass_brier_score(y_test, simplex_out.probs)
        simplex_briers.append(s_brier)
        simplex_rets.append(compute_net_return(simplex_out.probs, r_test)["net_return_pct"])

        bma = OnlineBMA(decay=0.96, jsd_quantile=0.70).fit(cal_reports_meta, y_meta)
        bma_out = bma.predict_online(cal_reports_test, y_test)
        b_brier = multiclass_brier_score(y_test, bma_out.probs)
        bma_briers.append(b_brier)
        bma_logloss.append(multiclass_log_loss(y_test, bma_out.probs))
        bma_ic.append(directional_ic(bma_out.probs[:, 2] - bma_out.probs[:, 0], r_test))
        bma_rets.append(compute_net_return(bma_out.probs, r_test, gate_mask=bma_out.gate_mask)["net_return_pct"])

        best_raw_fold = min(raw_indiv_brier[s.bot_id][-1] for s in specialists)
        if min(s_brier, b_brier) < best_raw_fold:
            folds_beat_best_raw += 1

        loo_raw = leave_one_out_brier(raw_reports_test, y_test)
        loo_cal = leave_one_out_brier(cal_reports_test, y_test)
        for bid in loo_cal:
            loo_raw_accum[bid].append(loo_raw[bid])
            loo_cal_accum[bid].append(loo_cal[bid])

    mean_raw_indiv = {k: float(np.mean(v)) for k, v in raw_indiv_brier.items()}
    mean_cal_indiv = {k: float(np.mean(v)) for k, v in cal_indiv_brier.items()}
    best_raw_id = min(mean_raw_indiv, key=mean_raw_indiv.get)
    best_cal_id = min(mean_cal_indiv, key=mean_cal_indiv.get)

    simplex_mean = float(np.mean(simplex_briers))
    bma_mean = float(np.mean(bma_briers))
    if bma_mean <= simplex_mean:
        best_ami_name, best_ami_brier = "AMI_CAL_consensus_bma", bma_mean
    else:
        best_ami_name, best_ami_brier = "AMI_CAL_simplex_stack", simplex_mean

    return {
        "series": f"{symbol} {interval}",
        "interval": interval,
        "n_bars": len(raw_df),
        "source": source,
        "n_folds": len(folds),
        "mean_temp": float(np.mean(learned_temps)),
        "mean_lambda": float(np.mean(learned_lams)),
        "best_raw_indiv": f"{mean_raw_indiv[best_raw_id]:.4f} ({best_raw_id})",
        "best_raw_brier": mean_raw_indiv[best_raw_id],
        "best_cal_indiv": f"{mean_cal_indiv[best_cal_id]:.4f} ({best_cal_id})",
        "raw_equal_pool": float(np.mean(raw_pool_briers)),
        "cal_equal_pool": float(np.mean(cal_pool_briers)),
        "best_ami_name": best_ami_name,
        "best_ami_brier": best_ami_brier,
        "delta_vs_best_raw": best_ami_brier - mean_raw_indiv[best_raw_id],
        "folds_beat_best_raw": f"{folds_beat_best_raw}/{len(folds)}",
        "bma_logloss": float(np.mean(bma_logloss)),
        "bma_ic": float(np.mean(bma_ic)),
        "bma_net_ret_pct": float(np.sum(bma_rets)),
        "simplex_net_ret_pct": float(np.sum(simplex_rets)),
        "loo_raw_x1e3": {k: float(np.mean(v)) * 1000.0 for k, v in loo_raw_accum.items()},
        "loo_cal_x1e3": {k: float(np.mean(v)) * 1000.0 for k, v in loo_cal_accum.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMI EXP-05v2 Calibrated Collective")
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--cal-mode", type=str, default="auto", choices=["auto", "temp_only", "reg_lambda", "full"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out-dir", type=str, default="reports")
    args = parser.parse_args()

    series_list = [
        ("BTCUSDT", "5m", 101),
        ("BTCUSDT", "15m", 102),
        ("BTCUSDT", "1h", 103),
        ("ETHUSDT", "5m", 201),
        ("ETHUSDT", "15m", 202),
        ("ETHUSDT", "1h", 203),
    ]
    results = [
        evaluate_series_exp05v2(
            sym,
            itv,
            limit=args.limit,
            n_folds=args.folds,
            use_testnet=not args.offline,
            seed=sd,
            cal_mode=args.cal_mode,
        )
        for sym, itv, sd in series_list
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# AMI EXP-05v2: Reporte Calibrado ({args.limit} velas, cal_mode={args.cal_mode})",
        "",
        "| Serie | Velas | T prom. | λ prom. | Mejor indiv. raw | Mejor indiv. cal. | RAW_equal_pool | CAL_equal_pool | Mejor AMI colectivo cal. | Δ vs mejor raw | Folds > mejor raw |",
        "|---|---:|---:|---:|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['series']} | {r['n_bars']} | {r['mean_temp']:.2f} | {r['mean_lambda']:.2f} | "
            f"{r['best_raw_indiv']} | {r['best_cal_indiv']} | "
            f"{r['raw_equal_pool']:.4f} | {r['cal_equal_pool']:.4f} | "
            f"{r['best_ami_name']} ({r['best_ami_brier']:.4f}) | {r['delta_vs_best_raw']:+.4f} | "
            f"{r['folds_beat_best_raw']} |"
        )

    # Leave-One-Out marginal Brier table (x1e-3) after calibration
    bot_ids = list(results[0]["loo_cal_x1e3"].keys())
    lines.extend([
        "",
        "## Aporte Marginal Leave-One-Out tras Calibración (×10⁻³ Brier; positivo = suma al colectivo)",
        "",
        "| Especialista | " + " | ".join(r["series"] for r in results) + " | Promedio |",
        "|---|" + "|".join(["---:"] * (len(results) + 1)) + "|",
    ])
    avg_loo_by_bot: Dict[str, float] = {}
    for bid in bot_ids:
        vals = [r["loo_cal_x1e3"][bid] for r in results]
        avg_v = float(np.mean(vals))
        avg_loo_by_bot[bid] = avg_v
        lines.append(f"| {bid} | " + " | ".join(f"{v:+.3f}" for v in vals) + f" | {avg_v:+.3f} |")

    (out_dir / "AMI_EXP05V2_CALIBRATED_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    # Plot 1: Brier comparison
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(results))
    w = 0.25
    ax.bar(x - w, [r["raw_equal_pool"] for r in results], width=w, label="RAW equal pool")
    ax.bar(x, [r["cal_equal_pool"] for r in results], width=w, label="CAL equal pool")
    ax.bar(x + w, [r["best_ami_brier"] for r in results], width=w, label="Mejor AMI cal.")
    ax.set_xticks(x)
    ax.set_xticklabels([r["series"] for r in results])
    ax.set_ylabel("Brier Score ↓")
    ax.set_title(f"EXP-05v2 ({args.limit} velas): Impacto de Calibración Causal + Fusión")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp05v2_calibrated_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 2: LOO average contribution per specialist
    fig2, ax2 = plt.subplots(figsize=(10, 4.5))
    sorted_bots = sorted(bot_ids, key=lambda b: avg_loo_by_bot[b], reverse=True)
    vals_sorted = [avg_loo_by_bot[b] for b in sorted_bots]
    colors = ["tab:green" if v >= 0 else "tab:red" for v in vals_sorted]
    ax2.barh(sorted_bots[::-1], vals_sorted[::-1], color=colors[::-1])
    ax2.axvline(0.0, color="black", linewidth=0.8)
    ax2.set_xlabel("Aporte marginal LOO (×10⁻³ Brier, >0 mejora al colectivo)")
    ax2.set_title("EXP-05v2: Contribución Media de los 9 Especialistas Calibrados")
    fig2.tight_layout()
    fig2.savefig(out_dir / "exp05v2_loo_contributions.png", dpi=140)
    plt.close(fig2)

    print(f"EXP-05v2 completado. Reporte guardado en {out_dir / 'AMI_EXP05V2_CALIBRATED_REPORT.md'}")


if __name__ == "__main__":
    main()
