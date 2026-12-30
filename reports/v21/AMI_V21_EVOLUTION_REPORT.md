# AMI v2.1 — Reporte del Programa Evolutivo (500 Bots)

- **Splits cronológicos estrictos (con purge gap=5):** `{'inner_train': 2492, 'cal_val': 826, 'evo_val': 944, 'meta_val': 707, 'oos_test': 945}`
- **Bots evaluados:** 500
- **Challengers promovidos (mejoraron `evo_val`):** 447 (89.4%)
- **Sobrevivieron en `oos_test` intacto (v2.1 < v2.0):** **439 / 447 (98.2%)**
- **Robustez cross-market (`ETHUSDT 15m`):** 270/442 (61.1%) mejoraron
- **Brier medio 500 bots (OOS intacto):** v2.0 `0.66761` → v2.1 `0.66423`
- **Descubrimientos AST en Hall of Fame:** 2

## Desglose por Mecanismo Ganador

| Mecanismo | Promovidos | Sobrevivieron OOS | Supervivencia % | Δ evo (×10⁻³) | Δ OOS (×10⁻³) |
|---|---:|---:|---:|---:|---:|
| adaptive_regime | 395 | 395 | 100.0% | +1.657 | +3.902 |
| algorithmic_discovery | 2 | 2 | 100.0% | +3.067 | +1.526 |
| parametric | 36 | 34 | 94.4% | +1.395 | +3.583 |
| structural | 14 | 8 | 57.1% | +1.588 | +1.374 |

## Top 10 Descubrimientos Matemáticos (DSL Causal Extendido)

| Bot | Dept | Mecanismo | Δ evo (×10⁻³) | Expresión descubierta |
|---|---|---|---:|---|
| STA-014_bayesian_nig | STA | algorithmic_discovery | +4.065 | `min2(geom_mean(0.362, vol_12), vol_12)` |
| STA-003_kalman_trend | STA | algorithmic_discovery | +2.068 | `min2(tanh(body_ratio), 0.276)` |