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
5. compare resultados de forma offline,
6. detecte anomalías puntuales con residual y cambios de régimen con ADWIN,
7. inspeccione visualmente vueltas anómalas frente a una vuelta de referencia.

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
│   ├── evaluate_models.py
│   ├── detect_anomalies.py
│   └── inspect_anomalies.py
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── artifacts/
│       ├── feature_selection/
│       ├── models/
│       ├── evaluation/
│       └── anomaly/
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
    F --> G[Phase 7: detect_anomalies.py]
    G --> H[Phase 8: inspect_anomalies.py]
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

- `src/detect_anomalies.py`
  - Reutiliza un modelo supervisado ya entrenado.
  - Calcula `anomaly_score = abs(y_true - y_hat)`.
  - Define umbral con cuantíl de residuos en train.
  - Marca anomalías puntuales en test.
  - Usa ADWIN para detectar drift/cambios de régimen sobre la serie de scores.
  - Guarda scores, umbrales, eventos de drift y tablas de resumen.

- `src/inspect_anomalies.py`
  - Carga `final_dataset.parquet`, `anomaly_scores.parquet` y `anomaly_by_lap.parquet`.
  - Selecciona las vueltas más anómalas.
  - Busca una vuelta de referencia simple:
    - mismo `Driver` y mismo `GP`,
    - si no existe, mismo `Driver` y mismo `Year`.
  - Alinea ambas por `Distance`.
  - Guarda figuras comparativas offline y un CSV resumen de referencias usadas.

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

- Phase 7 (`detect_anomalies.py`)
  - `data/artifacts/anomaly/anomaly_scores.parquet`
  - `data/artifacts/anomaly/drift_events.json`
  - `data/artifacts/anomaly/thresholds.json`
  - `data/artifacts/anomaly/anomaly_summary.json`
  - `data/artifacts/anomaly/top_anomalous_samples.parquet`
  - `data/artifacts/anomaly/anomaly_by_lap.parquet`
  - `data/artifacts/anomaly/anomaly_by_driver.parquet`
  - `data/artifacts/anomaly/anomaly_by_gp.parquet`

- Phase 8 (`inspect_anomalies.py`)
  - `data/artifacts/anomaly/plots/*_comparison.png`
  - `data/artifacts/anomaly/plots/*_delta.png`
  - `data/artifacts/anomaly/plots/*_track.png` (si existen `X` e `Y`)
  - `data/artifacts/anomaly/inspected_anomalies_summary.csv`

## Definición de anomalía en esta versión

- **Anomalía puntual**: muestra con residual alto del modelo supervisado.
  - `anomaly_score = abs(y_true - y_hat)`
  - `is_anomaly = anomaly_score > threshold`
- **Threshold**: se calcula en **train** con un cuantíl de residuos (por defecto `0.99`).
- Al aplicar ese threshold en **test**, la tasa de anomalías observada puede no coincidir exactamente con el cuantíl configurado.
- **ADWIN**: se usa solo para **drift/cambio de régimen** en la serie de `anomaly_score`.
  - ADWIN **no** se usa como detector puntual de anomalías.
  - El paquete **River** solo es necesario para detectores de drift (ADWIN/KSWIN/PageHinkley). La detección puntual por residual funciona sin River.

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
- Anomalías:
  - `RUN_ANOMALY_PHASE`
  - `RUN_INSPECT_ANOMALY_PHASE`
  - `ANOMALY_MODEL_NAME`, `ANOMALY_THRESHOLD_QUANTILE`
  - `ANOMALY_USE_ADWIN`, `ADWIN_DELTA`, `ADWIN_CLOCK`
  - `ANOMALY_PLOTS_TOP_LAPS`, `ANOMALY_PLOTS_OUTPUT_DIR`, `ANOMALY_REFERENCE_MODE`
  - `ANOMALY_USE_KSWIN`, `ANOMALY_USE_PAGEHINKLEY`, `ANOMALY_USE_HALFSPACETREES` (opcionales, desactivados)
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
./.venv/bin/python src/detect_anomalies.py
./.venv/bin/python src/inspect_anomalies.py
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

## Fase 7: ejecución y salida

Flujo simple de `detect_anomalies.py`:

1. Carga `data/processed/final_dataset.parquet`.
2. Carga modelo desde `data/artifacts/models/` (`best` por métricas o nombre fijo).
3. Reutiliza `data/artifacts/train_test_laps.json` (si no existe, crea split por `LapUID`).
4. Predice en train/test y calcula residual absoluto.
5. Obtiene umbral con cuantíl en train.
6. Marca anomalías en test.
7. Ordena temporalmente (`Year`, `GP`, `Driver`, `LapUID`, `SampleInLap`).
8. Ejecuta ADWIN sobre `anomaly_score` para detectar drift.
9. Guarda artefactos y resumen final.

Resumen que imprime al finalizar:

- `total_samples`
- `total_anomalies`
- `anomaly_rate`
- `total_drift_events`

## Fase 8: inspección visual de anomalías

`inspect_anomalies.py` añade una fase offline y simple para interpretar vueltas anómalas sin web, sin CLI y sin tocar el pipeline principal.

Entradas:

- `data/processed/final_dataset.parquet`
- `data/artifacts/anomaly/anomaly_scores.parquet`
- `data/artifacts/anomaly/anomaly_by_lap.parquet`

Lógica de referencia:

- busca primero una vuelta del mismo `Driver` y mismo `GP`,
- excluye la propia vuelta,
- ordena por `mean_anomaly_score` ascendente,
- si no existe, hace fallback a mismo `Driver` y mismo `Year`.

Salidas:

- figura principal por vuelta con `Speed`, `Throttle`, `Brake`, `RPM` y `anomaly_score`,
- figura de diferencias con `speed_delta`, `throttle_delta` y `brake_delta`,
- mapa del circuito coloreado por `anomaly_score` si existen `X` e `Y`,
- tabla `data/artifacts/anomaly/inspected_anomalies_summary.csv` con la referencia usada.

Cómo interpretar una vuelta anómala frente a su referencia:

- si `anomaly_score` sube en una zona concreta del trazado, el residual del modelo crece ahí;
- si además aparece un `speed_delta`, `throttle_delta` o `brake_delta` marcado en la misma distancia, esa zona es defendible como explicación visual de la anomalía;
- la comparación contra una vuelta del mismo piloto y GP reduce el ruido por estilo de conducción y por características del circuito.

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
- En esta versión no hay reentrenamiento automático tras drift.
- No hay etiquetas reales de anomalía; el análisis es descriptivo (top muestras/vueltas/piloto/GP).
- La inspección visual depende de que exista una vuelta de referencia razonable para ese piloto.

## Siguientes pasos

1. Añadir validación cruzada por bloques de vueltas.
2. Comparar rendimiento por circuito y piloto.
3. Incorporar features de contexto de tráfico/safety car.
4. Añadir recalibración opcional de threshold en ventana reciente.
5. Activar y comparar detectores opcionales: KSWIN y PageHinkley.
6. Añadir baseline no supervisado opcional con HalfSpaceTrees.
7. Evaluar benchmarks con etiquetas débiles de anomalía.
