# AMI v2.1 — Reporte de Inteligencia Colectiva Dinámica (OOS Intacto)

- **Costes simulados:** 5 bps/lado | **JSD threshold (dept):** `0.002640`
- **Especialistas seleccionados por poda diversa:** 26 (`{'PRD': 5, 'QNT': 3, 'MIC': 2, 'EVO': 4, 'VOL': 1, 'LIQ': 3, 'MOM': 2, 'RSK': 2, 'MAT': 2, 'STA': 2}`)

| Estrategia | Brier ↓ | LogLoss ↓ | ECE ↓ | Ret. Neto % | Max DD % | Sharpe-like | Hit Rate | Active % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v2.1_10dept_simplex | **0.66277** | 1.09223 | 0.0107 | -6.78% | 7.24% | -10.42 | 46.9% | 10.4% |
| v2.1_PRUNED_26_diverse_equal | **0.66287** | 1.09239 | 0.0160 | -5.43% | 6.27% | -8.84 | 44.6% | 6.9% |
| v2.1_10dept_REGIME_dynamic | **0.66287** | 1.09240 | 0.0208 | -6.26% | 6.82% | -9.84 | 46.2% | 9.6% |
| v2.1_10dept_REGIME_jsd_gated | **0.66287** | 1.09240 | 0.0208 | +0.00% | 0.00% | +0.00 | 0.0% | 0.0% |
| v2.1_EVOLVED_500_equal | **0.66289** | 1.09232 | 0.0146 | -5.79% | 7.43% | -7.92 | 47.2% | 15.2% |
| v2.1_PRUNED_26_REGIME_dynamic | **0.66349** | 1.09352 | 0.0108 | -0.77% | 2.40% | -1.65 | 62.5% | 2.5% |
| v2.1_PRUNED_26_REGIME_jsd_gated | **0.66349** | 1.09352 | 0.0108 | +0.00% | 0.00% | +0.00 | 0.0% | 0.0% |
| v2.0_CAL_10dept_simplex | **0.66527** | 1.09640 | 0.0164 | +0.00% | 0.00% | +0.00 | 0.0% | 0.0% |
| v2.0_CAL_10dept_equal | **0.66599** | 1.09749 | 0.0204 | +0.00% | 0.00% | +0.00 | 0.0% | 0.0% |
| v2.0_RAW_500_fixed_vote | **0.67971** | 1.12170 | 0.0594 | -4.52% | 12.36% | -3.68 | 51.3% | 74.3% |

## Pesos Dinámicos por Departamento y Régimen (`meta_val`)

| Departamento | Global | Reg 0 (LowVol) | Reg 1 (Trend) | Reg 2 (HighVol) |
|---|---:|---:|---:|---:|
| DEPT-EVO | 0.093 | 0.096 | 0.102 | 0.082 |
| DEPT-LIQ | 0.081 | 0.089 | 0.091 | 0.059 |
| DEPT-MAT | 0.146 | 0.137 | 0.136 | 0.130 |
| DEPT-MIC | 0.091 | 0.092 | 0.094 | 0.097 |
| DEPT-MOM | 0.079 | 0.086 | 0.083 | 0.075 |
| DEPT-PRD | 0.192 | 0.167 | 0.166 | 0.213 |
| DEPT-QNT | 0.077 | 0.085 | 0.081 | 0.073 |
| DEPT-RSK | 0.081 | 0.079 | 0.081 | 0.111 |
| DEPT-STA | 0.078 | 0.084 | 0.081 | 0.080 |
| DEPT-VOL | 0.081 | 0.085 | 0.085 | 0.081 |