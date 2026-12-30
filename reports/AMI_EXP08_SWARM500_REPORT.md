# AMI EXP-08: Escalabilidad y Enjambre de 500 Bots (BTCUSDT 15m, binance_testnet)

## Benchmark por Escala (10 → 500 bots)

| Bots | Fit (ms) | Predict + Fusión (ms) | Total (ms) | Memoria pico (MB) | Brier ↓ | LogLoss ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 37.3 | 69.5 | 106.8 | 1.40 | 0.6734 | 1.1087 |
| 25 | 92.7 | 298.2 | 390.9 | 1.95 | 0.6771 | 1.1157 |
| 50 | 197.9 | 413.2 | 611.1 | 2.93 | 0.6784 | 1.1185 |
| 100 | 369.4 | 752.9 | 1122.3 | 4.74 | 0.6788 | 1.1192 |
| 250 | 817.7 | 1799.6 | 2617.2 | 11.08 | 0.6764 | 1.1151 |
| 500 | 1651.1 | 3138.2 | 4789.2 | 21.52 | 0.6766 | 1.1152 |

## Evaluación Walk-Forward 500 Bots (10 Departamentos, Pipeline 3 Etapas)

- **RAW 500 (jerárquico igual):** 0.6779
- **CAL 10 Departamentos (igual):** 0.6656
- **AMI_500_simplex_stack:** **0.6656** (Retorno neto: `+0.00%`)

| Departamento (50 bots c/u) | Brier Calibrado ↓ |
|---|---:|
| DEPT-EVO | 0.6658 |
| DEPT-LIQ | 0.6656 |
| DEPT-MAT | 0.6656 |
| DEPT-MIC | 0.6649 |
| DEPT-MOM | 0.6657 |
| DEPT-PRD | 0.6656 |
| DEPT-QNT | 0.6655 |
| DEPT-RSK | 0.6662 |
| DEPT-STA | 0.6660 |
| DEPT-VOL | 0.6657 |