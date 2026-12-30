"""Tests unitarios para EXP-06 (Knowledge Exchange), EXP-09 (Ablaciones) y EXP-10 (Regímenes)."""

from __future__ import annotations

import numpy as np

from ami_research.contracts import SpecialistReport
from ami_research.data_intelligence import build_causal_dataset, generate_synthetic_ohlcv
from ami_research.knowledge_exchange import (
    reports_to_messages,
    run_async_exchange,
    run_direct_exchange,
    run_hierarchical_exchange,
    run_pubsub_exchange,
    run_shared_memory_exchange,
)
from ami_research.run_exp09 import ABLATION_GROUPS, UNAVAILABLE_SOURCES, _zero_out_unused_features
from ami_research.run_exp10 import classify_market_regimes


def test_knowledge_exchange_all_patterns_agree() -> None:
    rng = np.random.default_rng(123)
    reports = [
        SpecialistReport(
            bot_id=f"QNT-{i+1:03d}",
            family="dept_qnt",
            probs=rng.dirichlet([2.0, 2.0, 2.0], size=50),
            expected_return=rng.normal(0.0, 0.001, size=50),
            uncertainty=rng.uniform(0.1, 0.4, size=50),
        )
        for i in range(10)
    ]
    msgs = reports_to_messages(reports)

    r_dir = run_direct_exchange(msgs)
    r_asy = run_async_exchange(msgs)
    r_pub = run_pubsub_exchange(msgs)
    r_shm = run_shared_memory_exchange(msgs)
    r_hie = run_hierarchical_exchange(msgs)

    for res in (r_dir, r_asy, r_pub, r_shm, r_hie):
        assert res.n_bots == 10
        assert res.n_bars == 50
        assert res.total_bytes > 0
        assert np.allclose(res.aggregated_probs, r_shm.aggregated_probs, atol=1e-5)


def test_exp09_ablation_masking_and_unavailable_sources() -> None:
    raw = generate_synthetic_ohlcv(n_bars=120, seed=5)
    df = build_causal_dataset(raw)
    masked = _zero_out_unused_features(df, ABLATION_GROUPS["price_returns_only"])
    assert np.allclose(masked["vol_12"].to_numpy(), 0.0)
    assert np.any(masked["ret_1"].to_numpy() != 0.0)
    assert "order_book_l2" in UNAVAILABLE_SOURCES


def test_exp10_regime_classification() -> None:
    raw = generate_synthetic_ohlcv(n_bars=200, seed=9)
    df = build_causal_dataset(raw)
    regimes = classify_market_regimes(df)
    assert len(regimes) == len(df)
    assert set(regimes).issubset({"BULL", "BEAR", "SIDEWAYS"})
