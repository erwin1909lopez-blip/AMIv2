# AMIv2 — Autonomous Mutational Intelligence

Inteligencia financiera colectiva **no neuronal** basada en un enjambre de especialistas en Python, calibración causal, fusión multi-perspectiva (Knowledge Exchange) y evolución controlada (Mutation Engine en sandbox).

## Arquitectura del repositorio

```text
ami_research/
├── contracts.py            # Contratos de datos, reportes probabilísticos, régimen y métricas (Brier, LogLoss, IC)
├── data_intelligence.py    # Carga de OHLCV (Binance Futures Testnet + fallback determinístico offline) y features causales
├── specialists.py          # 9 especialistas no neuronales (STA-005, MAT-016, STA-003, STA-014, MAT-025, QNT-014, QNT-007, MOM-001, EVO-012)
├── collective.py           # EXP-05: 6 reglas de fusión no neuronales + divergencia Jensen-Shannon + Leave-One-Out
├── calibration.py          # EXP-05v2: calibración causal (T, λ_prior, temp-only), simplex stack y BMA online + consensus gating
├── mutation_engine.py      # EXP-04: Mutation Engine (paramétrica, operacional, estructural, composicional) en sandbox AST
├── run_exp05.py            # Runner de EXP-05 (walk-forward + reporte + gráficas)
├── run_exp05_calibrated.py # Runner de EXP-05v2 (pipeline 3 etapas con purge gap + comparativa antes/después)
└── run_exp04.py            # Runner de EXP-04 (evolución, diversidad, tasa de mutaciones inválidas)
tests/
├── test_exp05_collective.py
├── test_exp05v2_calibrated.py
└── test_exp04_mutation.py
```

## Principios (Documento Maestro v1.0)
- **No neuronal**: cero Transformers, LLMs o redes neuronales en el núcleo predictivo.
- **Protocolo científico**: separación cronológica estricta (`inner_train -> cal_val -> meta_val -> test_df`) con *purge gap* para evitar *leakage*.
- **Incertidumbre epistémica**: uso de divergencia Jensen-Shannon entre perspectivas para abstención segura (*consensus gating*).
- **Autonomía acotada**: mutaciones ejecutadas en sandbox sin acceso a red ni credenciales.
