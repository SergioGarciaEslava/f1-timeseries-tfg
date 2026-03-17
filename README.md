# F1 Time Series TFG

Proyecto de TFG para predecir dinámica temporal de telemetría de Fórmula 1 usando FastF1 y series temporales a **1 Hz**.

El objetivo principal es predecir:

- **`y_delta_d_1s`**: distancia recorrida en el siguiente segundo.

El diseño del código prioriza:

- simplicidad
- ejecución por fases
- trazabilidad de datos
- facilidad para defender decisiones metodológicas

## Objetivo del TFG

Construir un pipeline reproducible que:

1. extraiga telemetría limpia con FastF1,
2. construya un dataset temporal por muestras dentro de vuelta,
3. incorpore features físicas + rolling + TSFEL,
4. entrene modelos baseline defendibles,
5. compare resultados de forma offline.

## Decisiones metodológicas (fijas)

- Frecuencia de trabajo: **1 Hz**.
- Unidad de análisis: **muestra temporal dentro de vuelta**.
- Target: **`y_delta_d_1s`**.
- Fase actual con **vueltas limpias**.
- Uso obligatorio de **TSFEL**.
- Selección de TSFEL con filtros simples:
  - limpieza de columnas problemáticas,
  - correlación,
  - mutual information.
- Modelos baseline prioritarios:
  - Linear Regression,
  - Decision Tree Regressor,
  - Random Forest Regressor.
- Split de entrenamiento/test por **vuelta completa (`LapUID`)**.
- Persistencia de resultados intermedios a disco.

## Estructura del proyecto

```text
f1-timeseries-tfg/
├── main.py
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── data_pipeline.py
│   ├── extract_data.py
│   ├── build_dataset.py
│   ├── build_base_dataset.py
│   ├── build_final_dataset.py
│   ├── feature_selection_tsfel.py
│   ├── train_baseline.py
│   ├── training.py
│   └── evaluate_models.py
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── artifacts/
│       ├── feature_selection/
│       ├── models/
│       └── evaluation/
└── cache/
```

## Flujo completo del pipeline

```mermaid
flowchart TD
    A[Phase 1: extract_data.py] --> B[Phase 2: build_base_dataset]
    B --> C[Phase 3: feature_selection_tsfel.py]
    C --> D[Phase 4: build_final_dataset]
    D --> E[Phase 5: train_baseline.py]
    E --> F[Phase 6: evaluate_models.py]
```

## Scripts y qué hace cada uno

- `src/extract_data.py`
  - Carga sesiones FastF1.
  - Filtra vueltas limpias.
  - Extrae telemetría a 1 Hz.
  - Guarda parquet en `data/raw/`.

- `src/build_base_dataset.py`
  - Fase 2 explícita.
  - Construye dataset base (`data/interim/base_dataset.parquet`) con:
    - target `y_delta_d_1s`,
    - features físicas,
    - rolling features.

- `src/build_final_dataset.py`
  - Fase 4 explícita.
  - Construye dataset final (`data/processed/final_dataset.parquet`) añadiendo TSFEL por vuelta.

- `src/build_dataset.py`
  - Módulo compartido con la lógica de `build_base_dataset` y `build_final_dataset`.

- `src/feature_selection_tsfel.py`
  - Toma muestra controlada de vueltas.
  - Extrae TSFEL estadístico.
  - Limpia columnas constantes/NaN.
  - Filtra correlación alta.
  - Calcula mutual information.
  - Guarda ranking y lista final de features TSFEL.

- `src/train_baseline.py`
  - Lee dataset final.
  - Split por `LapUID`.
  - Entrena baseline models.
  - Guarda métricas, predicciones y modelos.

- `src/evaluate_models.py`
  - Crea tablas y gráficos offline de comparación.

- `main.py`
  - Orquestador simple sin CLI (activa/desactiva fases por flags en `src/config.py`).

## Artefactos generados por fase

- Phase 1 (`extract_data.py`)
  - `data/raw/*.parquet`

- Phase 2 (`build_base_dataset`)
  - `data/interim/base_dataset.parquet`

- Phase 3 (`feature_selection_tsfel.py`)
  - `data/artifacts/feature_selection/tsfel_feature_ranking.csv`
  - `data/artifacts/feature_selection/selected_tsfel_features.json`
  - `data/artifacts/feature_selection/feature_selection_summary.json`

- Phase 4 (`build_final_dataset`)
  - `data/processed/final_dataset.parquet`

- Phase 5 (`train_baseline.py`)
  - `data/artifacts/model_results.csv`
  - `data/artifacts/model_results.json`
  - `data/artifacts/test_predictions.parquet`
  - `data/artifacts/train_test_laps.json`
  - `data/artifacts/models/*.joblib`

- Phase 6 (`evaluate_models.py`)
  - `data/artifacts/evaluation/model_comparison.csv`
  - `data/artifacts/evaluation/metrics_barplot.png`
  - `data/artifacts/evaluation/real_vs_predicted.png`
  - `data/artifacts/evaluation/residuals_histogram.png`

## Configuración simple

Toda la configuración está en **`src/config.py`**.

Parámetros importantes:

- Datos FastF1:
  - `YEARS`, `GPS_BY_YEAR`, `DRIVERS_BY_YEAR`, `SESSION_TYPE`, `RUN_MODE`
- Modo de ejecución manual:
  - `RUN_MODE = "PRUEBA"` o `RUN_MODE = "COMPLETO"`
  - En `PRUEBA`: pocos GPs por año, `USE_SMALL_SAMPLE=True`, `MAX_LAPS_PER_DRIVER` pequeño
  - En `COMPLETO`: todos los GPs/pilotos, `USE_SMALL_SAMPLE=False`, `MAX_LAPS_PER_DRIVER=None`
- Serie temporal:
  - `SAMPLE_RATE_HZ`, `TARGET_SECONDS`, `ROLLING_WINDOW_SECONDS`
- TSFEL:
  - `TSFEL_WINDOW_SECONDS`, `TSFEL_INPUT_COLUMNS`, umbrales de selección
- Entrenamiento:
  - `TEST_LAP_RATIO`, hiperparámetros de árbol y bosque
- Fases del pipeline:
  - `RUN_EXTRACT_PHASE`, `RUN_BUILD_BASE_PHASE`, ...

Ejemplo de configuración manual en `src/config.py`:

```python
YEARS = [2021, 2022, 2023, 2024, 2025]
RUN_MODE = "PRUEBA"  # cambia a "COMPLETO" para dataset completo

FULL_GPS_BY_YEAR = {
    2021: [...],
    2022: [...],
    2023: [...],
    2024: [...],
    2025: [...],
}

TEST_GPS_BY_YEAR = {
    2021: ["Bahrain", "Monaco", "Abu Dhabi"],
    2022: ["Bahrain", "Monaco", "Abu Dhabi"],
    2023: ["Bahrain", "Monaco", "Abu Dhabi"],
    2024: ["Bahrain", "Monaco", "Abu Dhabi"],
    2025: ["Australia", "Monaco", "Abu Dhabi"],
}

FULL_DRIVERS_BY_YEAR = {
    2021: [...],
    2022: [...],
    2023: [...],
    2024: [...],
    2025: [...],
}

if RUN_MODE == "PRUEBA":
    GPS_BY_YEAR = TEST_GPS_BY_YEAR
    DRIVERS_BY_YEAR = FULL_DRIVERS_BY_YEAR
    USE_SMALL_SAMPLE = True
    MAX_LAPS_PER_DRIVER = 6
elif RUN_MODE == "COMPLETO":
    GPS_BY_YEAR = FULL_GPS_BY_YEAR
    DRIVERS_BY_YEAR = FULL_DRIVERS_BY_YEAR
    USE_SMALL_SAMPLE = False
    MAX_LAPS_PER_DRIVER = None
```

`extract_data.py` recorre de forma directa:

1. `for year in YEARS`
2. `gp_list = GPS_BY_YEAR[year]`
3. `driver_list = DRIVERS_BY_YEAR[year]`

## Ejecución paso a paso (recomendado)

Usa el Python del entorno local:

```bash
./.venv/bin/python src/extract_data.py
./.venv/bin/python src/build_base_dataset.py
./.venv/bin/python src/feature_selection_tsfel.py
./.venv/bin/python src/build_final_dataset.py
./.venv/bin/python src/train_baseline.py
./.venv/bin/python src/evaluate_models.py
```

## Ejecución orquestada (sin CLI)

1. Activa fases en `src/config.py` poniendo `True/False`.
2. Ejecuta:

```bash
./.venv/bin/python main.py
```

## Modo PRUEBA vs modo COMPLETO

En `src/config.py`, cambia solo:

- `RUN_MODE = "PRUEBA"` para validar rápido.
- `RUN_MODE = "COMPLETO"` para ejecutar todo.

Con eso se ajustan automáticamente:

- `GPS_BY_YEAR` (subset de prueba o lista completa)
- `USE_SMALL_SAMPLE`
- `MAX_LAPS_PER_DRIVER`

## Variables principales del dataset

- Identificación:
  - `Year`, `GP`, `Driver`, `LapNumber`, `LapUID`, `SampleInLap`
- Telemetría base:
  - `Speed`, `Throttle`, `RPM`, `Brake`, `DRS`, `nGear`, `X`, `Y`, `Distance`
- Contexto:
  - `Compound`, `TyreLife`, `FreshTyre`, `Team`, clima
- Features derivadas:
  - `Acceleration`, `AngleChange`, rolling stats, TSFEL seleccionadas
- Target:
  - `y_delta_d_1s`

## Justificación de decisiones técnicas

- Split por `LapUID` evita leakage entre muestras de la misma vuelta.
- Baselines simples permiten comparación defendible antes de modelos avanzados.
- TSFEL se usa en dos fases para controlar coste computacional:
  - discovery en muestra,
  - aplicación final con subset seleccionado.
- Parquet reduce I/O y tamaño frente a CSV.
- Configuración única en `config.py` evita sobreingeniería.

## Limitaciones actuales

- Se asume definición estricta de vuelta limpia (`TrackStatus == "1"`).
- No hay validación temporal avanzada por stint/carrera completa.
- TSFEL puede tardar en datasets grandes.
- No hay tuning extenso de hiperparámetros (fase baseline).

## Siguientes pasos

1. Añadir validación cruzada por bloques de vueltas.
2. Comparar rendimiento por circuito y piloto.
3. Incorporar features de contexto de tráfico/safety car.
4. Añadir modelo avanzado opcional (XGBoost o LightGBM) como ampliación.
