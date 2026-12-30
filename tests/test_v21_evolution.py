"""Tests unitarios para AMI v2.1 (Auditoría 500, DSL extendido, Evolución y Colectivo Dinámico)."""

import numpy as np

from ami_research.audit_500 import audit_swarm_500, compute_ece, compute_financial_metrics
from ami_research.collective_v21 import evaluate_collective_strategies, select_diverse_specialists
from ami_research.data_intelligence import build_causal_dataset, generate_synthetic_ohlcv
from ami_research.evolution_v21 import (
    ALL_CAUSAL_FEATURES,
    eval_ext_ast,
    evolve_swarm_500,
    mutate_ext_ast,
    random_ext_ast,
)


def test_extended_ast_dsl_causal_and_finite():
    raw = generate_synthetic_ohlcv(n_bars=400, seed=7)
    df = build_causal_dataset(raw)
    rng = np.random.default_rng(7)
    for _ in range(15):
        node = random_ext_ast(rng, feature_pool=ALL_CAUSAL_FEATURES, max_depth=3)
        child = mutate_ext_ast(rng, node, feature_pool=ALL_CAUSAL_FEATURES)
        vals = eval_ext_ast(child, df)
        assert vals.shape == (len(df),)
        assert np.all(np.isfinite(vals))


def test_ece_and_financial_metrics():
    rng = np.random.default_rng(0)
    probs = np.full((100, 3), 1.0 / 3.0)
    y = rng.integers(0, 3, size=100)
    r = rng.normal(0.0, 0.002, size=100)
    ece = compute_ece(y, probs)
    assert 0.0 <= ece <= 1.0
    fin = compute_financial_metrics(probs, r, confidence_threshold=0.40)
    assert fin["active_bars"] == 0
    assert fin["net_return_pct"] == 0.0
    assert fin["max_drawdown_pct"] == 0.0


def test_audit_and_evolution_pipeline_end_to_end():
    df_a = build_causal_dataset(generate_synthetic_ohlcv(n_bars=750, seed=11))
    df_b = build_causal_dataset(generate_synthetic_ohlcv(n_bars=750, seed=12))
    audit = audit_swarm_500({"BTC_15m": df_a, "ETH_15m": df_b}, primary_key="BTC_15m")
    assert len(audit["audit_df"]) == 500
    assert len(audit["dept_leaderboard"]) == 10

    evo = evolve_swarm_500(
        df=df_a,
        audit_df=audit["audit_df"],
        cross_df=df_b,
        n_candidates_per_bot=3,
        seed=11,
    )
    assert len(evo["evo_results_df"]) == 500
    col = evaluate_collective_strategies(
        evo["meta_reports_v20"],
        evo["meta_reports_v21"],
        evo["oos_raw_reports_v20"],
        evo["oos_reports_v20"],
        evo["oos_reports_v21"],
        evo["y_meta"],
        evo["y_oos"],
        evo["r_oos"],
        evo["reg_meta"],
        evo["reg_oos"],
    )
    assert len(col["comparison_df"]) >= 8
    sel, _ = select_diverse_specialists(evo["meta_reports_v21"], evo["y_meta"], k_total=20)
    assert len(sel) >= 10
