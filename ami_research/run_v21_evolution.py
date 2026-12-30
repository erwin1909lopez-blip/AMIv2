"""Runner unificado de AMI v2.1 — Auditoría 500 bots → Evolución Champion/Challenger → Colectivo Dinámico."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audit_500 import audit_swarm_500
from .collective_v21 import evaluate_collective_strategies
from .data_intelligence import build_causal_dataset, fetch_binance_klines, generate_synthetic_ohlcv
from .evolution_v21 import evolve_swarm_500


def _load_market_series(
    symbol: str,
    interval: str,
    limit: int,
    offline: bool,
    seed: int,
) -> tuple[pd.DataFrame, str]:
    raw_df = None
    source = "synthetic_offline"
    if not offline:
        raw_df = fetch_binance_klines(symbol, interval, limit=limit, testnet=True)
        if raw_df is not None and len(raw_df) >= 600:
            source = "binance_testnet"
        else:
            raw_df = fetch_binance_klines(symbol, interval, limit=limit, testnet=False)
            if raw_df is not None and len(raw_df) >= 600:
                source = "binance_mainnet"
    if raw_df is None or len(raw_df) < 600:
        mins = {"5m": 5, "15m": 15, "1h": 60}.get(interval, 15)
        raw_df = generate_synthetic_ohlcv(n_bars=limit, seed=seed, interval_minutes=mins)
        source = "synthetic_offline"
    return build_causal_dataset(raw_df), source


def _plot_audit_overview(audit: Dict[str, object], out_path: Path) -> None:
    dept_lb = audit["dept_leaderboard"]
    audit_df = audit["audit_df"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    x = np.arange(len(dept_lb))
    axes[0].bar(x - 0.18, dept_lb["brier_raw_mean"], width=0.35, label="Raw")
    axes[0].bar(x + 0.18, dept_lb["brier_cal_mean"], width=0.35, label="Calibrado")
    axes[0].axhline(2.0 / 3.0, color="red", linestyle="--", linewidth=1, label="Uniforme (0.6667)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dept_lb["department"], rotation=30)
    axes[0].set_ylabel("Brier Score ↓")
    axes[0].set_title("Brier promedio por departamento")
    axes[0].legend(fontsize=8)

    axes[1].bar(x, dept_lb["avg_dept_abs_corr"], color="tab:orange")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dept_lb["department"], rotation=30)
    axes[1].set_ylabel("|r| promedio intra-depto")
    axes[1].set_title("Redundancia interna por departamento")
    axes[1].set_ylim(0, 1.05)

    diag_counts = audit_df["diagnosis"].value_counts().head(8)
    axes[2].barh(diag_counts.index[::-1], diag_counts.values[::-1], color="tab:green")
    axes[2].set_xlabel("Número de bots")
    axes[2].set_title("Diagnósticos principales (500 bots)")

    fig.suptitle("AMI v2.1 — Auditoría Integral de los 500 Bots")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_dept_corr(dept_corr_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(dept_corr_df.to_numpy(dtype=np.float64), vmin=-1.0, vmax=1.0, cmap="coolwarm")
    ticks = np.arange(len(dept_corr_df))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(dept_corr_df.columns, rotation=35, ha="right")
    ax.set_yticklabels(dept_corr_df.index)
    vals = dept_corr_df.to_numpy(dtype=np.float64)
    for i in range(len(dept_corr_df)):
        for j in range(len(dept_corr_df)):
            ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("AMI v2.1 — Matriz de Correlación entre 10 Departamentos")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_evolution(evo_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    promoted = evo_df[evo_df["promoted"]]
    if len(promoted) > 0:
        mech_stats = (
            promoted.groupby("winning_mechanism")
            .agg(promovidos=("bot_id", "count"), sobrevivieron_oos=("survived_oos", "sum"))
            .sort_values("promovidos", ascending=True)
        )
        y = np.arange(len(mech_stats))
        axes[0].barh(y - 0.18, mech_stats["promovidos"], height=0.35, label="Promovidos (evo_val)")
        axes[0].barh(y + 0.18, mech_stats["sobrevivieron_oos"], height=0.35, label="Sobrevivieron (OOS intacto)")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(mech_stats.index)
        axes[0].set_xlabel("Número de bots")
        axes[0].set_title("Promociones vs Supervivencia OOS por mecanismo")
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(0.5, 0.5, "Sin promociones", ha="center", va="center")

    gains = promoted["oos_gain_x1000"].to_numpy(dtype=np.float64) if len(promoted) else np.array([0.0])
    axes[1].hist(gains, bins=25, color="tab:blue", alpha=0.8, edgecolor="white")
    axes[1].axvline(0.0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Δ Brier OOS (v2.0 - v2.1) × 1000  [> 0 mejora]")
    axes[1].set_ylabel("Número de bots promovidos")
    axes[1].set_title("Distribución de ganancia OOS real en bots promovidos")

    fig.suptitle("AMI v2.1 — Evolución Champion vs Challenger (500 Bots)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_collective(col_res: Dict[str, object], out_path: Path) -> None:
    comp_df = col_res["comparison_df"]
    w_df = col_res["dept_regime_weights_df"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))

    y = np.arange(len(comp_df))
    colors = ["tab:green" if "v2.1" in s else "tab:gray" for s in comp_df["strategy"]]
    axes[0].barh(y, comp_df["brier_oos"], color=colors)
    axes[0].axvline(2.0 / 3.0, color="red", linestyle="--", linewidth=1, label="Uniforme (0.6667)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(comp_df["strategy"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Brier OOS ↓")
    axes[0].set_title("Estrategias colectivas en OOS intacto")
    axes[0].set_xlim(max(0.60, float(comp_df["brier_oos"].min()) - 0.005), float(comp_df["brier_oos"].max()) + 0.005)
    axes[0].legend(fontsize=8)

    w_cols = ["w_global", "w_reg0_lowvol", "w_reg1_trend", "w_reg2_highvol"]
    w_mat = w_df[w_cols].to_numpy(dtype=np.float64)
    im = axes[1].imshow(w_mat, aspect="auto", cmap="YlGnBu")
    axes[1].set_yticks(np.arange(len(w_df)))
    axes[1].set_yticklabels(w_df["department"], fontsize=8.5)
    axes[1].set_xticks(np.arange(len(w_cols)))
    axes[1].set_xticklabels(["Global", "Reg 0\n(LowVol)", "Reg 1\n(Trend)", "Reg 2\n(HighVol)"], fontsize=8)
    for i in range(w_mat.shape[0]):
        for j in range(w_mat.shape[1]):
            axes[1].text(j, i, f"{w_mat[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=axes[1], shrink=0.85)
    axes[1].set_title("Pesos dinámicos aprendidos por régimen")

    fig.suptitle("AMI v2.1 — Cooperación Adaptativa entre Departamentos")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMI v2.1 Audit + Evolution + Dynamic Collective")
    parser.add_argument("--limit", type=int, default=6000)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="reports_v21")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    # 1. Load multi-market causal datasets
    specs = [
        ("BTCUSDT_15m", "BTCUSDT", "15m", args.seed),
        ("ETHUSDT_15m", "ETHUSDT", "15m", args.seed + 1),
        ("BTCUSDT_1h", "BTCUSDT", "1h", args.seed + 2),
        ("ETHUSDT_1h", "ETHUSDT", "1h", args.seed + 3),
    ]
    datasets: Dict[str, pd.DataFrame] = {}
    sources: Dict[str, str] = {}
    for key, sym, itv, sd in specs:
        df_s, src = _load_market_series(sym, itv, args.limit, args.offline, sd)
        datasets[key] = df_s
        sources[key] = src
        print(f"[DATA] {key}: {len(df_s)} barras causales ({src})")

    # 2. Full Audit of existing 500 bots
    print("\n[1/3] Ejecutando auditoría completa de los 500 bots...")
    t0 = time.perf_counter()
    audit = audit_swarm_500(datasets, primary_key="BTCUSDT_15m", purge_gap=5, redundancy_threshold=0.90)
    audit_s = time.perf_counter() - t0
    print(f"[1/3] Auditoría completada en {audit_s:.2f}s | Pares redundantes (|r|>=0.90): {audit['total_redundant_pairs']}")

    audit_df: pd.DataFrame = audit["audit_df"]
    dept_lb: pd.DataFrame = audit["dept_leaderboard"]
    red_df: pd.DataFrame = audit["redundancy_pairs_df"]
    comp_pairs_df: pd.DataFrame = audit["complementary_pairs_df"]
    dept_corr_df: pd.DataFrame = audit["dept_corr_df"]

    audit_df.to_csv(out_dir / "audit_500_full.csv", index=False)
    dept_lb.to_csv(out_dir / "audit_department_leaderboards.csv", index=False)
    red_df.to_csv(out_dir / "audit_redundancy_pairs.csv", index=False)
    comp_pairs_df.to_csv(out_dir / "audit_complementary_pairs.csv", index=False)
    dept_corr_df.to_csv(out_dir / "audit_dept_corr_matrix.csv")

    _plot_audit_overview(audit, out_dir / "v21_audit_overview.png")
    _plot_dept_corr(dept_corr_df, out_dir / "v21_dept_correlation_heatmap.png")

    # 3. Champion vs Challenger Evolution across ALL 500 bots
    print("\n[2/3] Ejecutando motor evolutivo v2.1 sobre los 500 bots...")
    evo = evolve_swarm_500(
        df=datasets["BTCUSDT_15m"],
        audit_df=audit_df,
        cross_df=datasets["ETHUSDT_15m"],
        purge_gap=5,
        n_candidates_per_bot=args.candidates,
        seed=args.seed,
    )
    evo_df: pd.DataFrame = evo["evo_results_df"]
    hof: List[Dict[str, object]] = evo["hall_of_fame"]
    evo_df.to_csv(out_dir / "evolution_500_results.csv", index=False)
    (out_dir / "discovery_hall_of_fame.json").write_text(json.dumps(hof, indent=2), encoding="utf-8")
    _plot_evolution(evo_df, out_dir / "v21_evolution_mechanisms.png")

    n_promoted = int(evo_df["promoted"].sum())
    n_survived = int(evo_df["survived_oos"].sum())
    surv_rate = (n_survived / n_promoted * 100.0) if n_promoted else 0.0
    print(f"[2/3] Evolución completada en {evo['elapsed_s']:.2f}s | Promovidos: {n_promoted}/{len(evo_df)} | Sobrevivieron OOS: {n_survived} ({surv_rate:.1f}%)")

    # 4. Dynamic Collective Cooperation Evaluation on untouched OOS
    print("\n[3/3] Evaluando cooperación colectiva dinámica v2.1 en OOS intacto...")
    col_res = evaluate_collective_strategies(
        meta_reports_v20=evo["meta_reports_v20"],
        meta_reports_v21=evo["meta_reports_v21"],
        oos_raw_reports_v20=evo["oos_raw_reports_v20"],
        oos_reports_v20=evo["oos_reports_v20"],
        oos_reports_v21=evo["oos_reports_v21"],
        y_meta=evo["y_meta"],
        y_oos=evo["y_oos"],
        r_oos=evo["r_oos"],
        reg_meta=evo["reg_meta"],
        reg_oos=evo["reg_oos"],
        cost_bps_per_side=5.0,
    )
    comp_df: pd.DataFrame = col_res["comparison_df"]
    weights_df: pd.DataFrame = col_res["dept_regime_weights_df"]
    comp_df.to_csv(out_dir / "collective_v21_comparison.csv", index=False)
    weights_df.to_csv(out_dir / "dept_regime_weights_v21.csv", index=False)
    _plot_collective(col_res, out_dir / "v21_collective_comparison.png")

    # 5. Write Markdown Reports
    audit_lines = [
        "# AMI v2.1 — Reporte de Auditoría (500 Bots)",
        "",
        f"- **Series auditadas:** {', '.join(f'{k} ({sources[k]})' for k in sorted(sources))}",
        f"- **Bots auditados:** {len(audit_df)} (10 departamentos × 50)",
        f"- **Pares redundantes (`|r| >= 0.90`):** {audit['total_redundant_pairs']}",
        f"- **Bots marcados `is_redundant`:** {int(audit_df['is_redundant'].sum())} / {len(audit_df)}",
        "",
        "## Clasificación por Departamento",
        "",
        "| Departamento | Brier Raw | Brier Cal | Mejor Bot | ECE Raw → Cal | |r| interno | Redundantes | Latencia (ms) | Brier Ensamble ↓ |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in dept_lb.iterrows():
        audit_lines.append(
            f"| {r['department']} | {r['brier_raw_mean']:.4f} | {r['brier_cal_mean']:.4f} | {r['brier_cal_best']:.4f} | "
            f"{r['ece_raw_mean']:.4f} → {r['ece_cal_mean']:.4f} | {r['avg_dept_abs_corr']:.3f} | "
            f"{int(r['n_redundant'])} | {r['total_ms_mean']:.1f} | **{r['dept_ensemble_brier']:.4f}** |"
        )
    audit_lines.extend([
        "",
        "## Top 10 Pares Complementarios Inter-Departamento (Mayor Sinergia)",
        "",
        "| Bot A | Bot B | |r| | Blend Brier | Mejor indiv. | Sinergia (×10⁻³) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for _, r in comp_pairs_df.head(10).iterrows():
        audit_lines.append(
            f"| {r['bot_a']} | {r['bot_b']} | {r['abs_corr']:.3f} | {r['blend_brier']:.4f} | "
            f"{r['best_single_brier']:.4f} | +{r['synergy_gain_x1000']:.3f} |"
        )
    (out_dir / "AMI_V21_AUDIT_REPORT.md").write_text("\n".join(audit_lines), encoding="utf-8")

    # Evolution Report
    prom_df = evo_df[evo_df["promoted"]]
    cm_valid = prom_df["cross_market_gain_x1000"].dropna()
    cm_surv_rate = float((cm_valid > 0).mean() * 100.0) if len(cm_valid) else 0.0
    evo_lines = [
        "# AMI v2.1 — Reporte del Programa Evolutivo (500 Bots)",
        "",
        f"- **Splits cronológicos estrictos (con purge gap=5):** `{evo['splits']}`",
        f"- **Bots evaluados:** {len(evo_df)}",
        f"- **Challengers promovidos (mejoraron `evo_val`):** {n_promoted} ({n_promoted/len(evo_df)*100:.1f}%)",
        f"- **Sobrevivieron en `oos_test` intacto (v2.1 < v2.0):** **{n_survived} / {n_promoted} ({surv_rate:.1f}%)**",
        f"- **Robustez cross-market (`ETHUSDT 15m`):** {int((cm_valid > 0).sum())}/{len(cm_valid)} ({cm_surv_rate:.1f}%) mejoraron",
        f"- **Brier medio 500 bots (OOS intacto):** v2.0 `{evo_df['brier_v20_oos'].mean():.5f}` → v2.1 `{evo_df['brier_v21_oos'].mean():.5f}`",
        f"- **Descubrimientos AST en Hall of Fame:** {len(hof)}",
        "",
        "## Desglose por Mecanismo Ganador",
        "",
        "| Mecanismo | Promovidos | Sobrevivieron OOS | Supervivencia % | Δ evo (×10⁻³) | Δ OOS (×10⁻³) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if len(prom_df):
        for mech, grp in prom_df.groupby("winning_mechanism"):
            s_cnt = int(grp["survived_oos"].sum())
            p_cnt = len(grp)
            evo_lines.append(
                f"| {mech} | {p_cnt} | {s_cnt} | {s_cnt/p_cnt*100:.1f}% | "
                f"{grp['evo_gain_x1000'].mean():+.3f} | {grp['oos_gain_x1000'].mean():+.3f} |"
            )
    evo_lines.extend([
        "",
        "## Top 10 Descubrimientos Matemáticos (DSL Causal Extendido)",
        "",
        "| Bot | Dept | Mecanismo | Δ evo (×10⁻³) | Expresión descubierta |",
        "|---|---|---|---:|---|",
    ])
    for item in hof[:10]:
        evo_lines.append(
            f"| {item['bot_id']} | {item['department']} | {item['mechanism']} | "
            f"+{item['evo_gain_x1000']:.3f} | `{item['expr']}` |"
        )
    (out_dir / "AMI_V21_EVOLUTION_REPORT.md").write_text("\n".join(evo_lines), encoding="utf-8")

    # Collective Report
    col_lines = [
        "# AMI v2.1 — Reporte de Inteligencia Colectiva Dinámica (OOS Intacto)",
        "",
        f"- **Costes simulados:** 5 bps/lado | **JSD threshold (dept):** `{col_res['jsd_threshold_dept']:.6f}`",
        f"- **Especialistas seleccionados por poda diversa:** {len(col_res['selected_diverse_bots'])} (`{col_res['selected_dept_counts']}`)",
        "",
        "| Estrategia | Brier ↓ | LogLoss ↓ | ECE ↓ | Ret. Neto % | Max DD % | Sharpe-like | Hit Rate | Active % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df.iterrows():
        col_lines.append(
            f"| {r['strategy']} | **{r['brier_oos']:.5f}** | {r['logloss_oos']:.5f} | {r['ece_oos']:.4f} | "
            f"{r['net_return_pct']:+.2f}% | {r['max_drawdown_pct']:.2f}% | {r['sharpe_like']:+.2f} | "
            f"{r['hit_rate']*100:.1f}% | {r['active_pct']:.1f}% |"
        )
    col_lines.extend([
        "",
        "## Pesos Dinámicos por Departamento y Régimen (`meta_val`)",
        "",
        "| Departamento | Global | Reg 0 (LowVol) | Reg 1 (Trend) | Reg 2 (HighVol) |",
        "|---|---:|---:|---:|---:|",
    ])
    for _, r in weights_df.iterrows():
        col_lines.append(
            f"| {r['department']} | {r['w_global']:.3f} | {r['w_reg0_lowvol']:.3f} | "
            f"{r['w_reg1_trend']:.3f} | {r['w_reg2_highvol']:.3f} |"
        )
    (out_dir / "AMI_V21_COLLECTIVE_REPORT.md").write_text("\n".join(col_lines), encoding="utf-8")

    summary = {
        "total_runtime_s": round(time.perf_counter() - t_total, 2),
        "sources": sources,
        "audit_redundant_pairs": int(audit["total_redundant_pairs"]),
        "audit_redundant_bots": int(audit_df["is_redundant"].sum()),
        "evolution_bots": int(len(evo_df)),
        "evolution_promoted": n_promoted,
        "evolution_survived_oos": n_survived,
        "evolution_survival_rate_pct": round(surv_rate, 2),
        "evolution_cross_market_survival_pct": round(cm_surv_rate, 2),
        "hall_of_fame_count": len(hof),
        "mean_brier_v20_oos": round(float(evo_df["brier_v20_oos"].mean()), 6),
        "mean_brier_v21_oos": round(float(evo_df["brier_v21_oos"].mean()), 6),
        "best_collective_strategy": str(comp_df.iloc[0]["strategy"]),
        "best_collective_brier_oos": round(float(comp_df.iloc[0]["brier_oos"]), 6),
        "baseline_fixed_500_brier_oos": round(
            float(comp_df.loc[comp_df["strategy"] == "v2.0_RAW_500_fixed_vote", "brier_oos"].iloc[0]), 6
        ),
        "splits": evo["splits"],
    }
    (out_dir / "v21_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] AMI v2.1 finalizado en {summary['total_runtime_s']:.2f}s. Reportes en {out_dir}")


if __name__ == "__main__":
    main()
