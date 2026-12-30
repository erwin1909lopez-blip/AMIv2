"""Tests para EXP-05v2: pipeline 3 etapas con purge gap, calibración causal, Simplex y Online BMA."""

import numpy as np

from ami_research.calibration import CausalTemperatureCalibrator, OnlineBMA, SimplexStacker
from ami_research.contracts import multiclass_brier_score
from ami_research.data_intelligence import (
    build_causal_dataset,
    generate_synthetic_ohlcv,
    walk_forward_splits_3stage,
)
from ami_research.specialists import build_default_specialists


def test_three_stage_splits_no_overlap_and_purge_gap():
    folds = walk_forward_splits_3stage(n_samples=1500, n_folds=7, purge_gap=5)
    assert len(folds) >= 5
    for f in folds:
        assert f.inner_train_idx[-1] + 5 <= f.cal_val_idx[0]
        assert f.cal_val_idx[-1] + 5 <= f.meta_val_idx[0]
        assert f.meta_val_idx[-1] + 5 <= f.test_idx[0]


def test_temperature_only_vs_shrinkage_calibrator():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([0.5, 0.5, 0.5], size=200)
    y = rng.integers(0, 3, size=200)

    cal_temp = CausalTemperatureCalibrator(max_lambda_prior=0.0).fit(probs, y)
    assert cal_temp.params_.lambda_prior == 0.0
    assert cal_temp.params_.temperature >= 0.4

    cal_full = CausalTemperatureCalibrator(max_lambda_prior=0.45).fit(probs, y)
    assert 0.0 <= cal_full.params_.lambda_prior <= 0.45
    out = cal_full.transform(probs)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_simplex_stacker_and_online_bma_end_to_end():
    raw = generate_synthetic_ohlcv(n_bars=1200, seed=11)
    df = build_causal_dataset(raw)
    folds = walk_forward_splits_3stage(len(df), n_folds=3, purge_gap=5)
    f = folds[0]

    inner_df = df.iloc[f.inner_train_idx].reset_index(drop=True)
    cal_df = df.iloc[f.cal_val_idx].reset_index(drop=True)
    meta_df = df.iloc[f.meta_val_idx].reset_index(drop=True)
    test_df = df.iloc[f.test_idx].reset_index(drop=True)

    y_cal = cal_df["target_cls"].to_numpy()
    y_meta = meta_df["target_cls"].to_numpy()
    y_test = test_df["target_cls"].to_numpy()

    specs = build_default_specialists()
    cal_meta, cal_test = [], []
    for s in specs:
        s.fit(inner_df)
        cal = CausalTemperatureCalibrator(max_lambda_prior=0.35).fit(s.predict(cal_df).probs, y_cal)
        cal_meta.append(cal.transform_report(s.predict(meta_df)))
        cal_test.append(cal.transform_report(s.predict(test_df)))

    stacker = SimplexStacker().fit(cal_meta, y_meta)
    assert np.isclose(stacker.weights_.sum(), 1.0, atol=1e-6)
    assert np.all(stacker.weights_ >= 0.0)
    s_out = stacker.predict(cal_test)
    assert multiclass_brier_score(y_test, s_out.probs) < 0.75

    bma = OnlineBMA().fit(cal_meta, y_meta)
    b_out = bma.predict_online(cal_test, y_test)
    assert b_out.probs.shape == (len(test_df), 3)
    assert multiclass_brier_score(y_test, b_out.probs) < 0.75
