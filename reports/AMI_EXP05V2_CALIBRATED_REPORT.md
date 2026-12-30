# AMI EXP-05v2: Reporte Calibrado (10000 velas, cal_mode=auto)

| Serie | Velas | T prom. | λ prom. | Mejor indiv. raw | Mejor indiv. cal. | RAW_equal_pool | CAL_equal_pool | Mejor AMI colectivo cal. | Δ vs mejor raw | Folds > mejor raw |
|---|---:|---:|---:|---|---|---|---|---|---|---|
| BTCUSDT 5m | 10000 | 3.16 | 0.13 | 0.6614 (EVO-012_symbolic_gp) | 0.6592 (EVO-012_symbolic_gp) | 0.6771 | 0.6646 | AMI_CAL_simplex_stack (0.6607) | -0.0007 | 4/7 |
| BTCUSDT 15m | 10000 | 2.45 | 0.39 | 0.6659 (MAT-016_markov_regime) | 0.6649 (MAT-016_markov_regime) | 0.7021 | 0.6654 | AMI_CAL_consensus_bma (0.6631) | -0.0028 | 5/7 |
| BTCUSDT 1h | 10000 | 2.16 | 0.37 | 0.6627 (MAT-016_markov_regime) | 0.6616 (QNT-014_ou_mean_rev) | 0.6658 | 0.6620 | AMI_CAL_consensus_bma (0.6591) | -0.0036 | 6/7 |
| ETHUSDT 5m | 10000 | 2.97 | 0.14 | 0.6660 (MAT-016_markov_regime) | 0.6652 (QNT-014_ou_mean_rev) | 0.6691 | 0.6654 | AMI_CAL_simplex_stack (0.6649) | -0.0011 | 4/7 |
| ETHUSDT 15m | 10000 | 2.25 | 0.37 | 0.6665 (MAT-016_markov_regime) | 0.6663 (EVO-012_symbolic_gp) | 0.6857 | 0.6667 | AMI_CAL_simplex_stack (0.6655) | -0.0010 | 4/7 |
| ETHUSDT 1h | 10000 | 2.10 | 0.35 | 0.6649 (MAT-016_markov_regime) | 0.6620 (QNT-014_ou_mean_rev) | 0.6666 | 0.6617 | AMI_CAL_consensus_bma (0.6594) | -0.0056 | 7/7 |

## Aporte Marginal Leave-One-Out tras Calibración (×10⁻³ Brier; positivo = suma al colectivo)

| Especialista | BTCUSDT 5m | BTCUSDT 15m | BTCUSDT 1h | ETHUSDT 5m | ETHUSDT 15m | ETHUSDT 1h | Promedio |
|---|---:|---:|---:|---:|---:|---:|---:|
| STA-005_student_t | -0.284 | -0.136 | -0.223 | -0.099 | -0.106 | -0.093 | -0.157 |
| MAT-016_markov_regime | +0.900 | +1.475 | +0.249 | +0.158 | +0.560 | +0.063 | +0.568 |
| STA-003_kalman_trend | -1.218 | -0.523 | -0.282 | -0.276 | -0.356 | -0.231 | -0.481 |
| STA-014_bayesian_nig | -0.449 | -0.499 | -0.590 | -0.147 | -0.338 | -0.503 | -0.421 |
| MAT-025_spectral_fft | +0.440 | -0.028 | +0.438 | +0.338 | +0.011 | +0.393 | +0.265 |
| QNT-014_ou_mean_rev | +0.821 | +0.039 | +0.731 | +0.582 | +0.263 | +0.846 | +0.547 |
| QNT-007_ar_ridge | -0.859 | -0.208 | -0.258 | -0.174 | -0.160 | -0.231 | -0.315 |
| MOM-001_vol_momentum | -0.005 | +0.116 | -0.117 | -0.273 | +0.100 | -0.324 | -0.084 |
| EVO-012_symbolic_gp | +1.194 | +0.098 | +0.588 | +0.374 | +0.314 | +0.670 | +0.540 |