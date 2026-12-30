"""Tests para EXP-05: 9 especialistas, contratos y 6 reglas de fusión colectiva no neuronal."""

import numpy as np

from ami_research.collective import (
    compute_pairwise_report_correlation,
    consensus_gated_collective,
    entropy_precision_pool,
    equal_weight_pool,
    inverse_brier_pool,
    leave_one_out_brier,
    log_opinion_pool,
    regime_memory_pool,
    run_all_collective_methods,
)
from ami_research.contracts import (
    compute_net_return,
    jensen_shannon_divergence,
    multiclass_brier_score,
    multiclass_log_loss,
)
from ami_research.data_intelligence import (
    build_causal_dataset,
    generate_synthetic_ohlcv,
    walk_forward_splits,
)
from ami_research.specialists import build_default_specialists


def _make_dataset(n_bars: int = 800):
    raw = generate_synthetic_ohlcv(n_bars=n_bars, seed=7)
    df = build_causal_dataset(raw)
    split = int(len(df) * 0.65)
    return df.iloc[:split].reset_index(drop=True), df.iloc[split + 5 :].reset_index(drop=True)


def test_nine_specialists_contract():
    train_df, test_df = _make_dataset()
    specs = build_default_specialists()
    assert len(specs) == 9
    for spec in specs:
        spec.fit(train_df)
        rep = spec.predict(test_df)
        assert rep.probs.shape == (len(test_df), 3)
        assert np.allclose(rep.probs.sum(axis=1), 1.0, atol=1e-5)
        assert np.all(rep.probs >= 0.0)
        assert len(rep.expected_return) == len(test_df)


def test_brier_and_logloss_uniform_baseline():
    y = np.array([0, 1, 2, 0, 1, 2])
    u = np.full((6, 3), 1.0 / 3.0)
    assert np.isclose(multiclass_brier_score(y, u), 2.0 / 3.0, atol=1e-5)
    assert np.isclose(multiclass_log_loss(y, u), np.log(3.0), atol=1e-5)


def test_walk_forward_purge_gap():
    folds = walk_forward_splits(n_samples=1000, n_folds=7, purge_gap=5)
    assert len(folds) == 7
    for f in folds:
        assert f.train_idx[-1] + 5 <= f.test_idx[0]


def test_all_six_collective_methods():
    train_df, test_df = _make_dataset()
    specs = build_default_specialists()
    reports = [s.fit(train_df).predict(test_df) for s in specs]
    y_test = test_df["target_cls"].to_numpy()
    reg_test = test_df["regime"].to_numpy()

    methods = run_all_collective_methods(reports, y_test, reg_test)
    assert len(methods) == 6
    for name, out in methods.items():
        assert out.probs.shape == (len(test_df), 3), name
        assert np.allclose(out.probs.sum(axis=1), 1.0, atol=1e-5)
        assert out.gate_mask.shape == (len(test_df),)


def test_jsd_epistemic_uncertainty_nonnegative():
    p1 = np.array([[0.8, 0.1, 0.1], [0.33, 0.34, 0.33]])
    p2 = np.array([[0.1, 0.1, 0.8], [0.33, 0.34, 0.33]])
    jsd = jensen_shannon_divergence(np.stack([p1, p2], axis=0))
    assert jsd[0] > 0.2
    assert jsd[1] < 1e-6


def test_consensus_gate_reduces_active_bars():
    train_df, test_df = _make_dataset()
    specs = build_default_specialists()
    reports = [s.fit(train_df).predict(test_df) for s in specs]
    gated = consensus_gated_collective(reports, jsd_quantile=0.50)
    assert gated.gate_mask.sum() < len(test_df)
    r_test = test_df["target_ret"].to_numpy()
    res_all = compute_net_return(gated.probs, r_test, gate_mask=None)
    res_gated = compute_net_return(gated.probs, r_test, gate_mask=gated.gate_mask)
    assert res_gated["active_bars"] <= res_all["active_bars"]


def test_pairwise_correlation_and_loo():
    train_df, test_df = _make_dataset()
    specs = build_default_specialists()
    reports = [s.fit(train_df).predict(test_df) for s in specs]
    corr = compute_pairwise_report_correlation(reports)
    assert 0.0 <= corr <= 1.0
    loo = leave_one_out_brier(reports, test_df["target_cls"].to_numpy())
    assert len(loo) == 9


def test_individual_pool_functions_run():
    train_df, test_df = _make_dataset()
    specs = build_default_specialists()
    reports = [s.fit(train_df).predict(test_df) for s in specs]
    y_test = test_df["target_cls"].to_numpy()
    reg_test = test_df["regime"].to_numpy()

    assert equal_weight_pool(reports).probs.shape == (len(test_df), 3)
    assert inverse_brier_pool(reports, y_test).probs.shape == (len(test_df), 3)
    assert entropy_precision_pool(reports).probs.shape == (len(test_df), 3)
    assert log_opinion_pool(reports).probs.shape == (len(test_df), 3)
    assert regime_memory_pool(reports, y_test, reg_test).probs.shape == (len(test_df), 3)
