"""EXP-11 (Predicción vs Baselines) y EXP-12 (Shadow Mode + Execution Engine en Testnet/Paper)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import CausalTemperatureCalibrator, SimplexStacker
from .contracts import SpecialistReport, jensen_shannon_divergence, multiclass_brier_score, multiclass_log_loss
from .data_intelligence import (
    build_causal_dataset,
    fetch_binance_klines,
    generate_synthetic_ohlcv,
    walk_forward_splits_3stage,
)
from .decision_risk import DecisionEngine, MarketSnapshot, PositionState, RiskEngine
from .execution_engine import ExecutionEngine, PaperExchangeBackend, ShadowModeRunner
from .prediction_engine import PredictionEngine
from .specialists import build_default_specialists


def compute_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Baselines obligatorios (Sección 14): uniforme, persistencia y frecuencia histórica."""
    n = len(test_df)
    uniform = np.full((n, 3), 1.0 / 3.0, dtype=np.float64)

    counts = np.bincount(train_df["target_cls"].to_numpy(dtype=np.int64), minlength=3).astype(np.float64) + 1.0
    hist_prior = np.tile(counts / counts.sum(), (n, 1))

    r1 = test_df["ret_1"].to_numpy(dtype=np.float64)
    persist = np.full((n, 3), 0.25, dtype=np.float64)
    persist[r1 > 0.0005] = [0.20, 0.25, 0.55]
    persist[r1 < -0.0005] = [0.55, 0.25, 0.20]
    persist[(r1 >= -0.0005) & (r1 <= 0.0005)] = [0.25, 0.50, 0.25]

    return {
        "baseline_uniform": uniform,
        "baseline_hist_prior": hist_prior,
        "baseline_persistence": persist,
    }


def run_exp11_exp12(
    symbol: str = "BTCUSDT",
    interval: str = "15m",
    n_bars: int = 3000,
    use_testnet: bool = True,
    reports_dir: Optional[Path] = None,
) -> Dict[str, object]:
    raw_df = fetch_binance_klines(symbol, interval, limit=n_bars, testnet=use_testnet) if use_testnet else None
    data_source = "binance_testnet"
    if raw_df is None or len(raw_df) < 400:
        mins = {"5m": 5, "15m": 15, "1h": 60}.get(interval, 15)
        raw_df = generate_synthetic_ohlcv(n_bars=n_bars, seed=42, interval_minutes=mins)
        data_source = "synthetic_offline"

    df = build_causal_dataset(raw_df)
    folds = walk_forward_splits_3stage(len(df), n_folds=5, purge_gap=5)
    specialists = build_default_specialists()
    pred_engine = PredictionEngine(instrument=symbol, exchange=data_source, horizon=interval)

    all_preds = []
    all_test_dfs = []
    baseline_probs: Dict[str, List[np.ndarray]] = {
        "baseline_uniform": [],
        "baseline_hist_prior": [],
        "baseline_persistence": [],
    }

    for fold in folds:
        inner_df = df.iloc[fold.inner_train_idx].reset_index(drop=True)
        cal_df = df.iloc[fold.cal_val_idx].reset_index(drop=True)
        meta_df = df.iloc[fold.meta_val_idx].reset_index(drop=True)
        test_df = df.iloc[fold.test_idx].reset_index(drop=True)

        y_cal = cal_df["target_cls"].to_numpy(dtype=np.int64)
        y_meta = meta_df["target_cls"].to_numpy(dtype=np.int64)

        cal_reports_meta: List[SpecialistReport] = []
        cal_reports_test: List[SpecialistReport] = []

        for spec in specialists:
            spec.fit(inner_df)
            rep_cal = spec.predict(cal_df)
            rep_meta = spec.predict(meta_df)
            rep_test = spec.predict(test_df)

            calibrator = CausalTemperatureCalibrator(max_lambda_prior=0.40, l2_lambda_reg=0.002).fit(
                rep_cal.probs, y_cal
            )
            cal_reports_meta.append(
                SpecialistReport(
                    bot_id=rep_meta.bot_id,
                    family=rep_meta.family,
                    probs=calibrator.transform(rep_meta.probs),
                    expected_return=rep_meta.expected_return,
                    uncertainty=rep_meta.uncertainty,
                )
            )
            cal_reports_test.append(
                SpecialistReport(
                    bot_id=rep_test.bot_id,
                    family=rep_test.family,
                    probs=calibrator.transform(rep_test.probs),
                    expected_return=rep_test.expected_return,
                    uncertainty=rep_test.uncertainty,
                )
            )

        stacker = SimplexStacker(l2_uniform_reg=0.02).fit(cal_reports_meta, y_meta)
        out = stacker.predict(cal_reports_test)
        jsd = out.jsd
        gate_mask = jsd <= np.quantile(jsd, 0.80)
        exp_ret = np.tensordot(
            out.weights_mean,
            np.stack([r.expected_return for r in cal_reports_test], axis=0),
            axes=(0, 0),
        )

        preds = pred_engine.build_predictions(
            df=test_df,
            probs=out.probs,
            expected_returns=exp_ret,
            jsd=jsd,
            gate_mask=gate_mask,
            participating_bots=[r.bot_id for r in cal_reports_test],
        )
        all_preds.extend(preds)
        all_test_dfs.append(test_df)

        train_full = pd.concat([inner_df, cal_df, meta_df], ignore_index=True)
        b_dict = compute_baselines(train_full, test_df)
        for k, v in b_dict.items():
            baseline_probs[k].append(v)

    oos_df = pd.concat(all_test_dfs, ignore_index=True)
    y_true = oos_df["target_cls"].to_numpy(dtype=np.int64)
    ami_probs = np.vstack([p.probs for p in all_preds])

    exp11_metrics: Dict[str, Dict[str, float]] = {}
    for k, chunks in baseline_probs.items():
        p_b = np.vstack(chunks)
        exp11_metrics[k] = {
            "brier": multiclass_brier_score(y_true, p_b),
            "log_loss": multiclass_log_loss(y_true, p_b),
        }
    exp11_metrics["AMI_PredictionEngine"] = {
        "brier": multiclass_brier_score(y_true, ami_probs),
        "log_loss": multiclass_log_loss(y_true, ami_probs),
    }

    # EXP-12A: Shadow Mode
    prices = oos_df["close"].to_numpy(dtype=np.float64)
    volumes_usd = oos_df["volume"].to_numpy(dtype=np.float64) * prices
    shadow = ShadowModeRunner(
        decision_engine=DecisionEngine(confidence_threshold=0.36, min_net_edge_bps=0.5),
        risk_engine=RiskEngine(max_exposure_usd=5_000.0, max_leverage=1.5, max_drawdown_pct=0.10),
        initial_equity=10_000.0,
    )
    shadow_res = shadow.run(all_preds, prices=prices, volumes_usd=volumes_usd)

    # EXP-12B: Isolated Paper Execution Engine
    backend = PaperExchangeBackend(initial_equity=10_000.0, fee_bps=4.0, slippage_bps=1.5)
    exec_engine = ExecutionEngine(backend=backend)
    dec_engine = DecisionEngine(confidence_threshold=0.36, min_net_edge_bps=0.5)
    risk_engine = RiskEngine(max_exposure_usd=5_000.0, max_leverage=1.5, max_drawdown_pct=0.10)
    pos = PositionState(instrument=symbol, equity=10_000.0, peak_equity=10_000.0, mark_price=float(prices[0]))

    paper_equity: List[float] = []
    for i, pred in enumerate(all_preds):
        px = float(prices[i])
        pos.mark_price = px
        pos.equity = backend.mark_to_market_equity(symbol, px)
        pos.peak_equity = max(pos.peak_equity, pos.equity)
        mkt = MarketSnapshot(price=px, spread_bps=1.5, volume_usd=float(volumes_usd[i]), data_quality=pred.data_quality)
        prop = dec_engine.decide(pred, pos, mkt)
        verdict = risk_engine.evaluate(prop, pos, mkt)
        exec_engine.execute_verdict(verdict, prop, pos, mkt, bar_tag=f"bar_{i}")
        paper_equity.append(pos.equity)

    out_dir = reports_dir or (Path(__file__).resolve().parent.parent / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(shadow_res["equity_curve"], label="Shadow Mode Equity (USD)", linewidth=1.8)
    ax.plot(paper_equity, label="Paper Execution Equity (USD)", linewidth=1.4, linestyle="--")
    ax.set_title(f"AMI EXP-12: Shadow Mode vs Paper Execution ({symbol} {interval}, {data_source})")
    ax.set_xlabel("Out-of-Sample Bars")
    ax.set_ylabel("Equity (USD)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp11_exp12_equity_risk.png", dpi=150)
    plt.close(fig)

    lines = [
        f"# AMI EXP-11 & EXP-12: Prediction, Decision, Risk & Execution ({symbol} {interval}, {data_source})",
        "",
        "## EXP-11 — Comparativa Out-of-Sample vs Baselines",
        "",
        "| Modelo / Baseline | Brier ↓ | LogLoss ↓ |",
        "|---|---:|---:|",
    ]
    for name, m in exp11_metrics.items():
        lines.append(f"| {name} | {m['brier']:.4f} | {m['log_loss']:.4f} |")

    lines.extend(
        [
            "",
            "## EXP-12 — Shadow Mode y Execution Engine (Paper Simulator)",
            "",
            f"- **Barras evaluadas:** {shadow_res['total_bars']}",
            f"- **Shadow Mode Equity Final:** ${shadow_res['final_equity']:,.2f} ({shadow_res['net_return_pct']:+.2f}%)",
            f"- **Shadow Max Drawdown:** {shadow_res['max_drawdown_pct']:.2f}%",
            f"- **Bloqueos / Restricciones de Riesgo:** {shadow_res['blocked_count']}",
            f"- **Paper Execution Equity Final:** ${paper_equity[-1]:,.2f}",
            f"- **Órdenes únicas ejecutadas (idempotentes):** {len(exec_engine.seen_cids)}",
            f"- **Comisiones totales simuladas:** ${backend.total_fees_usd:,.2f}",
            "",
        ]
    )
    (out_dir / "AMI_EXP11_EXP12_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "data_source": data_source,
        "exp11": exp11_metrics,
        "shadow_final_equity": shadow_res["final_equity"],
        "paper_final_equity": paper_equity[-1],
        "orders_executed": len(exec_engine.seen_cids),
    }


if __name__ == "__main__":
    res = run_exp11_exp12()
    print("EXP-11/12 completed:", res)
