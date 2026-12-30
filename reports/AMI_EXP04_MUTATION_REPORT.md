# AMI EXP-04: Mutation Engine (Sandbox AST)

- **Serie:** BTCUSDT 15m (binance_testnet)
- **Intentos totales:** 72 | **Inválidas:** 9 (12.5%)
- **Mejor Brier (val):** 0.7062 | **Mejor IC (val):** +0.0532
- **Diversidad final:** 0.040
- **Mejor expresión:** `sub(safe_div(abs(vol_48), sub(skew_24, tanh(ret_3))), safe_div(skew_24, tanh(ret_3)))`

| Generación | Válidos | Diversidad | Mejor Brier ↓ | Mejor IC |
|---:|---:|---:|---:|---:|
| 0 | 11 | 0.880 | 0.7062 | +0.0379 |
| 1 | 12 | 0.672 | 0.7062 | +0.0532 |
| 2 | 12 | 0.773 | 0.7062 | +0.0532 |
| 3 | 11 | 0.544 | 0.7062 | +0.0532 |
| 4 | 10 | 0.519 | 0.7062 | +0.0532 |
| 5 | 7 | 0.040 | 0.7062 | +0.0532 |