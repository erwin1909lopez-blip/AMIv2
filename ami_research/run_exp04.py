"""Runner de EXP-04: Mutation Engine (paramétrica, operacional, estructural, composicional) en sandbox."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data_intelligence import build_causal_dataset, fetch_binance_klines, generate_synthetic_ohlcv
from .mutation_engine import run_evolution_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMI EXP-04 Mutation Engine")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out-dir", type=str, default="reports")
    args = parser.parse_args()

    raw_df = (
        fetch_binance_klines(args.symbol, args.interval, limit=args.limit, testnet=True)
        if not args.offline
        else None
    )
    source = "binance_testnet"
    if raw_df is None or len(raw_df) < 300:
        raw_df = generate_synthetic_ohlcv(n_bars=args.limit, seed=42)
        source = "synthetic_offline"

    df = build_causal_dataset(raw_df)
    split = int(len(df) * 0.7)
    train_df = df.iloc[:split].reset_index(drop=True)
    val_df = df.iloc[split + 5 :].reset_index(drop=True)

    res = run_evolution_experiment(
        train_df,
        val_df,
        n_generations=args.generations,
        pop_size=args.pop_size,
        seed=42,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# AMI EXP-04: Mutation Engine (Sandbox AST)",
        "",
        f"- **Serie:** {args.symbol} {args.interval} ({source})",
        f"- **Intentos totales:** {res['total_attempts']} | **Inválidas:** {res['invalid_attempts']} ({res['invalid_rate']*100:.1f}%)",
        f"- **Mejor Brier (val):** {res['best_brier']:.4f} | **Mejor IC (val):** {res['best_ic']:+.4f}",
        f"- **Diversidad final:** {res['final_diversity']:.3f}",
        f"- **Mejor expresión:** `{res['best_expr']}`",
        "",
        "| Generación | Válidos | Diversidad | Mejor Brier ↓ | Mejor IC |",
        "|---:|---:|---:|---:|---:|",
    ]
    for h in res["history"]:
        lines.append(
            f"| {h['generation']} | {h['valid_count']} | {h['diversity']:.3f} | {h['best_brier']:.4f} | {h['best_ic']:+.4f} |"
        )
    (out_dir / "AMI_EXP04_MUTATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    gens = [h["generation"] for h in res["history"]]
    briers = [h["best_brier"] for h in res["history"]]
    divs = [h["diversity"] for h in res["history"]]
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(gens, briers, marker="o", label="Mejor Brier ↓")
    ax1.set_xlabel("Generación")
    ax1.set_ylabel("Brier Score ↓")
    ax2 = ax1.twinx()
    ax2.plot(gens, divs, marker="s", color="tab:orange", linestyle="--", label="Diversidad")
    ax2.set_ylabel("Diversidad (1 - |r|)")
    fig.suptitle("EXP-04: Evolución en Sandbox (Brier vs Diversidad)")
    fig.tight_layout()
    fig.savefig(out_dir / "exp04_mutation_evolution.png", dpi=140)
    plt.close(fig)
    print(f"EXP-04 completado. Reporte guardado en {out_dir / 'AMI_EXP04_MUTATION_REPORT.md'}")


if __name__ == "__main__":
    main()
