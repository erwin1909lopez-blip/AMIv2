# AMI EXP-05v2: Reporte Calibrado (10000 velas, cal_mode=auto)

| Serie | Velas | T prom. | λ prom. | Mejor indiv. raw | Mejor indiv. cal. | RAW_equal_pool | CAL_equal_pool | Mejor AMI colectivo cal. | Δ vs mejor raw | Folds > mejor raw |
|---|---:|---:|---:|---|---|---|---|---|---|---|
| BTCUSDT 5m | 10000 | 3.12 | 0.13 | 0.6614 (EVO-012_symbolic_gp) | 0.6592 (EVO-012_symbolic_gp) | 0.6759 | 0.6644 | AMI_CAL_simplex_stack (0.6607) | -0.0007 | 4/7 |
| BTCUSDT 15m | 10000 | 2.41 | 0.39 | 0.6659 (MAT-016_markov_regime) | 0.6649 (MAT-016_markov_regime) | 0.7007 | 0.6653 | AMI_CAL_consensus_bma (0.6631) | -0.0028 | 5/7 |
| BTCUSDT 1h | 10000 | 2.11 | 0.37 | 0.6627 (MAT-016_markov_regime) | 0.6616 (QNT-014_ou_mean_rev) | 0.6659 | 0.6620 | AMI_CAL_consensus_bma (0.6592) | -0.0035 | 6/7 |
| ETHUSDT 5m | 10000 | 2.94 | 0.14 | 0.6661 (MAT-016_markov_regime) | 0.6652 (QNT-014_ou_mean_rev) | 0.6689 | 0.6654 | AMI_CAL_simplex_stack (0.6650) | -0.0012 | 4/7 |
| ETHUSDT 15m | 10000 | 2.20 | 0.37 | 0.6665 (MAT-016_markov_regime) | 0.6663 (EVO-012_symbolic_gp) | 0.6848 | 0.6666 | AMI_CAL_simplex_stack (0.6655) | -0.0010 | 4/7 |
| ETHUSDT 1h | 10000 | 2.05 | 0.35 | 0.6649 (MAT-016_markov_regime) | 0.6620 (QNT-014_ou_mean_rev) | 0.6668 | 0.6618 | AMI_CAL_consensus_bma (0.6595) | -0.0055 | 7/7 |

## Aporte Marginal Leave-One-Out tras Calibración (×10⁻³ Brier; positivo = suma al colectivo)

| Especialista | BTCUSDT 5m | BTCUSDT 15m | BTCUSDT 1h | ETHUSDT 5m | ETHUSDT 15m | ETHUSDT 1h | Promedio |
|---|---:|---:|---:|---:|---:|---:|---:|
| STA-005_student_t | -0.302 | -0.147 | -0.214 | -0.097 | -0.109 | -0.077 | -0.158 |
| MAT-016_markov_regime | +0.867 | +1.463 | +0.257 | +0.144 | +0.552 | +0.070 | +0.559 |
| STA-003_kalman_trend | -1.235 | -0.528 | -0.290 | -0.256 | -0.344 | -0.261 | -0.486 |
| STA-014_bayesian_nig | -0.351 | -0.450 | -0.584 | -0.107 | -0.337 | -0.502 | -0.388 |
| MAT-025_spectral_fft | +0.419 | -0.043 | +0.428 | +0.319 | +0.001 | +0.382 | +0.251 |
| QNT-014_ou_mean_rev | +0.797 | +0.026 | +0.716 | +0.560 | +0.251 | +0.830 | +0.530 |
| QNT-007_ar_ridge | -0.785 | -0.164 | -0.230 | -0.136 | -0.116 | -0.179 | -0.269 |
| MOM-001_vol_momentum | -0.034 | +0.101 | -0.127 | -0.295 | +0.087 | -0.336 | -0.101 |
| EVO-012_symbolic_gp | +1.156 | +0.076 | +0.570 | +0.339 | +0.297 | +0.649 | +0.514 |