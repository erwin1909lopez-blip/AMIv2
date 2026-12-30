"""Tests para el enjambre completo de 500 bots (10 departamentos x 50 especialistas)."""

import numpy as np

from ami_research.contracts import multiclass_brier_score
from ami_research.data_intelligence import build_causal_dataset, generate_synthetic_ohlcv
from ami_research.swarm_500 import (
    Swarm500Runtime,
    build_500_bots,
    load_catalog_500,
)


def test_catalog_has_exact_500_bots_across_10_departments():
    catalog = load_catalog_500()
    assert len(catalog) == 500
    depts = {}
    for item in catalog:
        depts[item["department"]] = depts.get(item["department"], 0) + 1
    assert len(depts) == 10
    assert all(count == 50 for count in depts.values())


def test_balanced_subsets_and_flagship_bindings():
    for n in [10, 25, 50, 100, 250, 500]:
        bots = build_500_bots(limit=n, balanced=True)
        assert len(bots) == n

    all_bots = build_500_bots(limit=500)
    ids = {b.bot_id for b in all_bots}
    for expected in [
        "STA-005_student_t",
        "MAT-016_markov_regime",
        "STA-003_kalman_trend",
        "STA-014_bayesian_nig",
        "MAT-025_spectral_fft",
        "QNT-014_ou_mean_rev",
        "QNT-007_ar_ridge",
        "MOM-001_vol_momentum",
        "EVO-012_symbolic_gp",
    ]:
        assert expected in ids


def test_swarm_500_fit_predict_and_hierarchical_fusion():
    raw = generate_synthetic_ohlcv(n_bars=600, seed=42)
    df = build_causal_dataset(raw)
    train_df = df.iloc[:350].reset_index(drop=True)
    test_df = df.iloc[355:].reset_index(drop=True)

    swarm = Swarm500Runtime(n_bots=500).fit(train_df)
    reports = swarm.predict_reports(test_df)
    assert len(reports) == 500

    hier = swarm.aggregate_hierarchical(reports)
    assert hier["n_bots"] == 500
    assert hier["n_departments"] == 10
    assert hier["probs"].shape == (len(test_df), 3)
    assert np.allclose(hier["probs"].sum(axis=1), 1.0, atol=1e-5)

    brier = multiclass_brier_score(test_df["target_cls"].to_numpy(), hier["probs"])
    assert brier < 0.72
