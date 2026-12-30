# AMI EXP-11 & EXP-12: Prediction, Decision, Risk & Execution (BTCUSDT 15m, binance_testnet)

## EXP-11 — Comparativa Out-of-Sample vs Baselines

| Modelo / Baseline | Brier ↓ | LogLoss ↓ |
|---|---:|---:|
| baseline_uniform | 0.6667 | 1.0986 |
| baseline_hist_prior | 0.6675 | 1.0998 |
| baseline_persistence | 0.7223 | 1.1761 |
| AMI_PredictionEngine | 0.6665 | 1.0982 |

## EXP-12 — Shadow Mode y Execution Engine (Paper Simulator)

- **Barras evaluadas:** 1605
- **Shadow Mode Equity Final:** $10,000.00 (+0.00%)
- **Shadow Max Drawdown:** 0.00%
- **Bloqueos / Restricciones de Riesgo:** 0
- **Paper Execution Equity Final:** $10,000.00
- **Órdenes únicas ejecutadas (idempotentes):** 0
- **Comisiones totales simuladas:** $0.00
