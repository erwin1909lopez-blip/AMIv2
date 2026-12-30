"""Tests unitarios para las 10 perspectivas departamentales y sub-perspectivas por bot."""

from __future__ import annotations

import numpy as np

from ami_research.data_intelligence import build_causal_dataset, generate_synthetic_ohlcv
from ami_research.perspectives import apply_bot_subperspective, build_department_view
from ami_research.swarm_500 import DepartmentSpecialist


DEPTS = ["QNT", "MAT", "STA", "MIC", "LIQ", "VOL", "MOM", "PRD", "RSK", "EVO"]


def test_ten_departments_have_distinct_views() -> None:
    raw = generate_synthetic_ohlcv(n_bars=220, seed=42)
    df = build_causal_dataset(raw)
    col_sets = []
    for dept in DEPTS:
        view = build_department_view(df, dept)
        assert len(view) == len(df)
        assert view.shape[1] >= 6
        assert np.all(np.isfinite(view.to_numpy(dtype=np.float64)))
        col_sets.append(set(view.columns))

    # Every department has a completely disjoint set of perspective columns
    for i in range(len(DEPTS)):
        for j in range(i + 1, len(DEPTS)):
            assert col_sets[i].isdisjoint(col_sets[j])


def test_bots_within_same_department_have_diverse_predictions() -> None:
    raw = generate_synthetic_ohlcv(n_bars=260, seed=7)
    df = build_causal_dataset(raw)
    train_df = df.iloc[:150].reset_index(drop=True)
    test_df = df.iloc[150:].reset_index(drop=True)

    bots = [
        DepartmentSpecialist(f"QNT-{i:03d}", "QNT", f"Quant {i}", "test")
        for i in range(1, 6)
    ]
    preds = []
    for b in bots:
        b.fit(train_df)
        preds.append(b.predict(test_df).probs)

    # Pairwise predictions must not be identical
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            assert not np.allclose(preds[i], preds[j], atol=1e-4)

    # Verify subperspective transform differs across bot indices
    base = np.ones((20, 3), dtype=np.float64) * 0.5
    assert not np.allclose(apply_bot_subperspective(base, 1), apply_bot_subperspective(base, 2))
