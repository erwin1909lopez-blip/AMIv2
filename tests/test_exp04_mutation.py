"""Tests para EXP-04: Mutation Engine (4 tipos de mutación), sandbox AST y métricas de diversidad."""

import numpy as np

from ami_research.data_intelligence import build_causal_dataset, generate_synthetic_ohlcv
from ami_research.mutation_engine import (
    MUTATION_TYPES,
    ASTNode,
    MutationEngine,
    SandboxEvaluator,
    compute_population_diversity,
    run_evolution_experiment,
)


def test_all_four_mutation_types():
    engine = MutationEngine(seed=123)
    parent = ASTNode(
        "binary",
        "add",
        ASTNode("binary", "mul", ASTNode("feature", "ret_1"), ASTNode("const", 1.5)),
        ASTNode("unary", "tanh", ASTNode("feature", "zscore_20")),
    )
    partner = ASTNode("feature", "ema_diff_12_48")

    for m_type in MUTATION_TYPES:
        child, used = engine.mutate(parent, mutation_type=m_type, partner=partner)
        assert used == m_type
        assert child.depth() >= 1


def test_sandbox_rejects_invalid_and_degenerate_candidates():
    raw = generate_synthetic_ohlcv(n_bars=500, seed=5)
    df = build_causal_dataset(raw)
    train_df, val_df = df.iloc[:250].reset_index(drop=True), df.iloc[255:].reset_index(drop=True)
    sandbox = SandboxEvaluator(max_depth=3, max_nodes=10)

    # Constant degenerate signal
    const_node = ASTNode("const", 1.0)
    res_const = sandbox.evaluate_candidate(const_node, "parametric", train_df, val_df)
    assert not res_const.valid
    assert res_const.reason == "degenerate_constant"

    # Unknown feature
    bad_feat = ASTNode("feature", "non_existent_col")
    res_bad = sandbox.evaluate_candidate(bad_feat, "structural", train_df, val_df)
    assert not res_bad.valid
    assert "eval_error" in res_bad.reason

    # Complexity overflow
    deep = ASTNode("unary", "tanh", ASTNode("unary", "abs", ASTNode("unary", "neg", ASTNode("feature", "ret_1"))))
    res_deep = sandbox.evaluate_candidate(deep, "structural", train_df, val_df)
    assert not res_deep.valid
    assert res_deep.reason == "complexity_limit"


def test_evolution_experiment_and_diversity():
    raw = generate_synthetic_ohlcv(n_bars=600, seed=9)
    df = build_causal_dataset(raw)
    train_df, val_df = df.iloc[:350].reset_index(drop=True), df.iloc[355:].reset_index(drop=True)

    res = run_evolution_experiment(train_df, val_df, n_generations=4, pop_size=10, seed=9)
    assert res["total_attempts"] == 40
    assert 0.0 <= res["invalid_rate"] <= 1.0
    assert res["best_brier"] < 0.72
    assert len(res["history"]) == 4

    s1 = np.array([1.0, -1.0, 1.0, -1.0])
    s2 = np.array([1.0, 1.0, -1.0, -1.0])
    assert np.isclose(compute_population_diversity([s1, s2]), 1.0, atol=1e-6)
