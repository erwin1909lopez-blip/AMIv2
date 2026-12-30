# AMI EXP-09: Ablaciones de Datos y Disponibilidad (BTCUSDT 15m, binance_testnet)

## Resultados por Grupo de Features Causales

| Grupo | # Features | Brier ↓ | LogLoss ↓ | Directional IC ↑ |
|---|---:|---:|---:|---:|
| price_returns_only | 8 | 0.6691 | 1.1022 | +0.0418 |
| price_plus_volatility | 13 | 0.6665 | 1.0983 | +0.0316 |
| price_plus_volume | 9 | 0.6692 | 1.1023 | +0.0417 |
| full_available_ohlcv | 14 | 0.6665 | 1.0982 | +0.0355 |

## Fuentes Externas Marcadas Explícitamente como No Disponibles

- **order_book_l2:** `UNAVAILABLE (sin feed L2 histórico en klines REST)`
- **derivatives_funding_oi:** `UNAVAILABLE (sin serie histórica de funding/OI adjunta)`
- **macro_fundamentals:** `UNAVAILABLE (sin feed macroeconómico externo)`
- **news_sentiment:** `UNAVAILABLE (sin feed de noticias/sentimiento)`
- **onchain_flows:** `UNAVAILABLE (sin feed on-chain)`