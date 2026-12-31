"""Tests unitarios para Etapa G y Etapa H: Prediction, Decision, Risk, Shadow Mode y Execution Engine."""

from __future__ import annotations

import numpy as np

from ami_research.data_intelligence import build_causal_dataset, generate_synthetic_ohlcv
from ami_research.decision_risk import DecisionEngine, MarketSnapshot, PositionState, RiskEngine
from ami_research.execution_engine import (
    BinanceTestnetBackend,
    ExecutionEngine,
    OrderRequest,
    PaperExchangeBackend,
    ShadowModeRunner,
)
from ami_research.prediction_engine import PredictionEngine, PredictionOutput


def _sample_prediction(
    p_down: float = 0.15,
    p_flat: float = 0.25,
    p_up: float = 0.60,
    exp_ret: float = 0.0025,
    consensus_passed: bool = True,
    data_quality: float = 1.0,
) -> PredictionOutput:
    return PredictionOutput(
        instrument="BTCUSDT",
        exchange="binance_testnet",
        horizon="15m",
        generated_at="2026-12-30T00:00:00+00:00",
        target_at="2026-12-30T00:15:00+00:00",
        probs=np.array([p_down, p_flat, p_up]),
        direction="UP" if p_up > p_down else "DOWN",
        expected_return=exp_ret,
        return_q10=exp_ret - 0.004,
        return_q50=exp_ret,
        return_q90=exp_ret + 0.004,
        volatility=0.003,
        epistemic_uncertainty=0.02,
        regime=1,
        expected_cost_bps=10.5,
        data_quality=data_quality,
        algo_version="AMI-v2.0",
        participating_bots=["STA-005", "MAT-016"],
        consensus_passed=consensus_passed,
    )


def test_prediction_engine_builds_valid_outputs() -> None:
    raw = generate_synthetic_ohlcv(n_bars=120, seed=7)
    feat = build_causal_dataset(raw)
    n = len(feat)
    probs = np.tile([0.2, 0.3, 0.5], (n, 1))
    exp_ret = np.full(n, 0.002)
    jsd = np.full(n, 0.015)

    pe = PredictionEngine(instrument="BTCUSDT", exchange="synthetic", horizon="15m")
    preds = pe.build_predictions(feat, probs, exp_ret, jsd)
    assert len(preds) == n
    assert preds[0].instrument == "BTCUSDT"
    assert preds[0].direction == "UP"
    assert preds[0].return_q10 < preds[0].return_q50 < preds[0].return_q90
    assert 0.0 <= preds[0].data_quality <= 1.0


def test_risk_engine_blocks_high_confidence_on_kill_switch_and_drawdown() -> None:
    dec = DecisionEngine(confidence_threshold=0.38, min_net_edge_bps=1.0)
    risk = RiskEngine(max_exposure_usd=5_000.0, max_leverage=1.5, max_drawdown_pct=0.10, max_spread_bps=10.0)
    pred = _sample_prediction(p_up=0.85, exp_ret=0.005)

    # 1. Wide spread blocks even high-confidence BUY
    pos = PositionState(equity=10_000.0, peak_equity=10_000.0, mark_price=50_000.0)
    wide_mkt = MarketSnapshot(price=50_000.0, spread_bps=25.0, volume_usd=1_000_000.0)
    prop = dec.decide(pred, pos, wide_mkt)
    assert prop.action == "BUY"
    verdict = risk.evaluate(prop, pos, wide_mkt)
    assert verdict.approved is False
    assert verdict.action == "ABSTAIN"
    assert any("spread_too_wide" in r for r in verdict.blocked_reasons)

    # 2. Drawdown >= 10% triggers independent Kill Switch and forces EMERGENCY_CLOSE
    pos_dd = PositionState(qty=0.1, equity=8_900.0, peak_equity=10_000.0, mark_price=50_000.0)
    ok_mkt = MarketSnapshot(price=50_000.0, spread_bps=1.5, volume_usd=1_000_000.0)
    verdict_dd = risk.evaluate(prop, pos_dd, ok_mkt)
    assert risk.kill_switch_active is True
    assert verdict_dd.kill_switch_triggered is True
    assert verdict_dd.action == "EMERGENCY_CLOSE"
    assert np.isclose(verdict_dd.approved_target_qty, 0.0)


def test_execution_engine_idempotency_and_partial_fills() -> None:
    backend = PaperExchangeBackend(initial_equity=10_000.0, fee_bps=4.0, slippage_bps=1.0, partial_fill_ratio=0.5)
    engine = ExecutionEngine(backend=backend)

    req = OrderRequest(instrument="BTCUSDT", side="BUY", qty=0.10, client_order_id="cid_unique_1")
    r1 = engine.submit_idempotent(req, mark_price=50_000.0)
    assert r1.status == "PARTIALLY_FILLED"
    assert np.isclose(r1.filled_qty, 0.05)
    assert np.isclose(backend.get_position_qty("BTCUSDT"), 0.05)

    # Duplicate client_order_id must be ignored without changing position
    r2 = engine.submit_idempotent(req, mark_price=50_000.0)
    assert r2.status == "DUPLICATE_IGNORED"
    assert r2.filled_qty == 0.0
    assert np.isclose(backend.get_position_qty("BTCUSDT"), 0.05)


def test_binance_testnet_backend_masks_credentials() -> None:
    client = BinanceTestnetBackend(api_key="secret_key_123", api_secret="secret_val_456")
    rep = repr(client)
    assert "secret_key_123" not in rep
    assert "secret_val_456" not in rep


def test_shadow_mode_runner_end_to_end() -> None:
    raw = generate_synthetic_ohlcv(n_bars=150, seed=11)
    feat = build_causal_dataset(raw)
    n = len(feat)
    probs = np.tile([0.15, 0.25, 0.60], (n, 1))
    exp_ret = np.full(n, 0.0025)
    jsd = np.full(n, 0.01)

    pe = PredictionEngine()
    preds = pe.build_predictions(feat, probs, exp_ret, jsd)
    runner = ShadowModeRunner(
        decision_engine=DecisionEngine(confidence_threshold=0.38, min_net_edge_bps=0.5),
        risk_engine=RiskEngine(max_exposure_usd=5_000.0, max_leverage=1.5),
        initial_equity=10_000.0,
    )
    res = runner.run(preds, prices=feat["close"].to_numpy(dtype=np.float64))
    assert res["total_bars"] == n
    assert len(res["audit"]) == n
    assert res["final_equity"] > 0.0
