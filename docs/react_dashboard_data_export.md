# Exportador de Datos para Dashboard React

Este script extrae y optimiza los datos generados por el pipeline de F1 (telemetría, anomalías, métricas del modelo, SHAP) y los exporta como JSONs ligeros y estáticos.

Estos JSONs son el puente entre el backend pesado en Python y el futuro frontend React + Vite, permitiendo que el dashboard se ejecute sin necesidad de un servidor activo ni el uso de `pandas`/`pyarrow` en el navegador.

## ¿Qué hace el exportador?

1. **Lectura de Artefactos Reales:** Lee los resultados directamente de `data/artifacts/anomaly`, `data/artifacts/models`, y `data/processed/final_dataset.parquet`.
2. **Filtrado:** Selecciona solo las $N$ vueltas más anómalas (por defecto 100).
3. **Optimización:**
   - Redondea todos los números de coma flotante a 4 decimales.
   - Selecciona solo las columnas necesarias de telemetría (X, Y, Speed, Throttle, etc.).
   - Combina la telemetría, el score de anomalía y la vuelta de referencia en un solo archivo por vuelta.
4. **Exportación Estática:** Escribe todo en la ruta `frontend/public/data/`.

## Artefactos de Entrada

El script **requiere** que los siguientes artefactos existan (es decir, el pipeline debe haberse ejecutado previamente):
- `data/processed/final_dataset.parquet`
- `data/artifacts/anomaly/anomaly_scores.parquet`
- `data/artifacts/anomaly/anomaly_by_lap.parquet`

**Opcionalmente** usa:
- `data/artifacts/models/model_metadata.json`
- `data/artifacts/model_results.csv`
- `data/artifacts/anomaly/thresholds.json`
- `data/artifacts/explainability/shap_summary.json`
- `data/artifacts/explainability/shap_local.parquet`

## Cómo ejecutarlo

Asegúrate de estar en el entorno de desarrollo y ejecuta:

```bash
uv run python -m src.dashboard.export_react_data
```

Parámetros opcionales:
- `--top-n`: Número de vueltas a exportar (ej. `--top-n 50`)
- `--output-dir`: Directorio donde escribir los JSON (ej. `--output-dir tmp/data`)

## Salida Generada

El exportador generará la siguiente estructura en el directorio de salida (por defecto `frontend/public/data/`):

- **`global_state.json`**: Contiene la configuración global, thresholds, métricas del modelo activo y el manifiesto.
- **`laps_index.json`**: Una lista ligera con el metadata del top de vueltas anómalas (usado para renderizar la tabla o sidebar en React).
- **`laps/lap_<LapUID>.json`**: Un archivo por cada vuelta que contiene:
  - Metadatos de la vuelta.
  - Telemetría (`X`, `Y`, `Speed`, etc.) combinada con `prediction_error`, `anomaly_score` e `is_anomaly`.
  - Telemetría de referencia.
  - SHAP local de la muestra más anómala (si está disponible).
