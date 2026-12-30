# AMI EXP-08: Escalabilidad y Enjambre de 500 Bots (BTCUSDT 15m, binance_testnet)

## Benchmark por Escala (10 → 500 bots)

| Bots | Fit (ms) | Predict + Fusión (ms) | Total (ms) | Memoria pico (MB) | Brier ↓ | LogLoss ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 110.5 | 142.4 | 252.9 | 1.70 | 0.6671 | 1.0986 |
| 25 | 531.7 | 468.2 | 999.9 | 1.96 | 0.6682 | 1.1007 |
| 50 | 681.1 | 700.2 | 1381.3 | 2.92 | 0.6684 | 1.1012 |
| 100 | 997.0 | 1219.2 | 2216.2 | 4.78 | 0.6685 | 1.1014 |
| 250 | 1737.4 | 2998.0 | 4735.4 | 11.15 | 0.6676 | 1.0999 |
| 500 | 3136.5 | 5485.2 | 8621.7 | 21.78 | 0.6678 | 1.1002 |

## Evaluación Walk-Forward 500 Bots (10 Departamentos, Pipeline 3 Etapas)

- **RAW 500 (jerárquico igual):** 0.6687
- **CAL 10 Departamentos (igual):** 0.6648
- **AMI_500_simplex_stack:** **0.6652** (Retorno neto: `+0.00%`)

| Departamento (50 bots c/u) | Brier Calibrado ↓ |
|---|---:|
| DEPT-EVO | 0.6673 |
| DEPT-LIQ | 0.6657 |
| DEPT-MAT | 0.6653 |
| DEPT-MIC | 0.6649 |
| DEPT-MOM | 0.6656 |
| DEPT-PRD | 0.6664 |
| DEPT-QNT | 0.6658 |
| DEPT-RSK | 0.6667 |
| DEPT-STA | 0.6660 |
| DEPT-VOL | 0.6655 |