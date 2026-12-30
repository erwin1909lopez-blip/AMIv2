# AMI v2.1 — Reporte de Auditoría (500 Bots)

- **Series auditadas:** BTCUSDT_15m (binance_testnet), BTCUSDT_1h (binance_testnet), ETHUSDT_15m (binance_testnet), ETHUSDT_1h (binance_testnet)
- **Bots auditados:** 500 (10 departamentos × 50)
- **Pares redundantes (`|r| >= 0.90`):** 8047
- **Bots marcados `is_redundant`:** 491 / 500

## Clasificación por Departamento

| Departamento | Brier Raw | Brier Cal | Mejor Bot | ECE Raw → Cal | |r| interno | Redundantes | Latencia (ms) | Brier Ensamble ↓ |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| MAT | 0.6669 | 0.6653 | 0.6652 | 0.0179 → 0.0097 | 0.957 | 49 | 38.2 | **0.6652** |
| EVO | 0.6868 | 0.6661 | 0.6653 | 0.0735 → 0.0129 | 0.470 | 49 | 3.5 | **0.6660** |
| MIC | 0.7011 | 0.6672 | 0.6662 | 0.1004 → 0.0284 | 0.905 | 50 | 5.1 | **0.6671** |
| VOL | 0.6960 | 0.6674 | 0.6665 | 0.0821 → 0.0270 | 0.995 | 50 | 5.0 | **0.6674** |
| LIQ | 0.6986 | 0.6675 | 0.6665 | 0.0942 → 0.0281 | 0.812 | 49 | 5.0 | **0.6675** |
| MOM | 0.6982 | 0.6678 | 0.6671 | 0.0867 → 0.0279 | 0.724 | 49 | 4.9 | **0.6677** |
| PRD | 0.6704 | 0.6690 | 0.6665 | 0.0350 → 0.0280 | 0.479 | 47 | 17.0 | **0.6678** |
| QNT | 0.7013 | 0.6679 | 0.6655 | 0.0959 → 0.0274 | 0.631 | 50 | 5.0 | **0.6679** |
| STA | 0.7044 | 0.6681 | 0.6671 | 0.0912 → 0.0290 | 0.758 | 48 | 11.9 | **0.6681** |
| RSK | 0.7014 | 0.6687 | 0.6682 | 0.0783 → 0.0260 | 0.756 | 50 | 6.7 | **0.6687** |

## Top 10 Pares Complementarios Inter-Departamento (Mayor Sinergia)

| Bot A | Bot B | |r| | Blend Brier | Mejor indiv. | Sinergia (×10⁻³) |
|---|---|---:|---:|---:|---:|
| MAT-027_spectral_analysis | EVO-011_genetic_programming | 0.011 | 0.6646 | 0.6653 | +0.690 |
| MAT-004_calculus | EVO-011_genetic_programming | 0.011 | 0.6646 | 0.6653 | +0.689 |
| EVO-011_genetic_programming | MAT-008_convex_optimization | 0.013 | 0.6646 | 0.6653 | +0.689 |
| MAT-005_integral_calculus | EVO-011_genetic_programming | 0.010 | 0.6646 | 0.6653 | +0.689 |
| MAT-032_discrete_mathematics | EVO-011_genetic_programming | 0.010 | 0.6646 | 0.6653 | +0.686 |
| MAT-010_numerical_methods | EVO-011_genetic_programming | 0.009 | 0.6646 | 0.6653 | +0.686 |
| MAT-043_sensitivity_mathematics | EVO-011_genetic_programming | 0.010 | 0.6646 | 0.6653 | +0.686 |
| MAT-021_graph_theory | EVO-011_genetic_programming | 0.009 | 0.6646 | 0.6653 | +0.685 |
| MAT-018_brownian_models | EVO-011_genetic_programming | 0.008 | 0.6646 | 0.6653 | +0.682 |
| MAT-041_multiobjective_optimization | EVO-011_genetic_programming | 0.006 | 0.6646 | 0.6653 | +0.682 |