# F1 Time Series TFG

Proyecto de TFG para predecir dinámica temporal de telemetría de Fórmula 1 con FastF1 y series temporales a **1 Hz**.

El target principal es:

- **`y_delta_d_1s`**: distancia recorrida en el siguiente segundo.

El proyecto prioriza fases simples, artefactos reproducibles y decisiones metodológicas fáciles de defender.

## Objetivo

Construir un pipeline reproducible que:

1. extraiga telemetría limpia con FastF1,
2. construya un dataset temporal por muestras dentro de vuelta,
3. añada features físicas, rolling features y TSFEL,
4. seleccione variables TSFEL con greedy guiado por mutual information,
5. entrene y compare modelos baseline,
6. optimice hiperparámetros con Optuna dentro del entrenamiento,
7. detecte anomalías por residual y drift sobre la serie de scores,
8. inspeccione visualmente vueltas anómalas frente a una vuelta de referencia.

## Decisiones metodológicas fijas

- Frecuencia: **1 Hz**.
- Unidad de análisis: **muestra temporal dentro de vuelta**.
- Target: **`y_delta_d_1s`**.
- Alcance actual: **vueltas limpias**.
- TSFEL es obligatorio para features.
- Selección de TSFEL con greedy guiado por MI:
  - limpieza de columnas problemáticas,
  - mutual information para ordenar candidatas por relevancia con el target,
  - correlación como guardia de redundancia dentro del bucle greedy.
- Split train/test por **vuelta completa (`LapUID`)**, no por filas.
- Modelos baseline mínimos:
  - Linear Regression,
  - Decision Tree Regressor,
  - Random Forest Regressor.
- Persistencia de resultados intermedios a disco.

## Estructura actual

```text
f1-timeseries-tfg/
├── main.py
├── pyproject.toml
├── src/
│   ├── config.py
│   ├── utils.py
│   ├── data/
│   │   ├── extract_data.py
│   │   ├── build_dataset.py
│   │   ├── feature_selection_tsfel.py
│   │   └── data_pipeline.py
│   └── train/
│       ├── train_baseline.py
│       ├── optimize_hyperparams.py
│       ├── detect_anomalies.py
│       ├── evaluate_models.py
│       └── inspect_anomalies.py
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── artifacts/
│       ├── feature_selection/
│       ├── models/
│       ├── evaluation/
│       └── anomaly/
└── tests/
```

## Flujo del pipeline

```mermaid
flowchart TD
    A[Phase 1: src/data/extract_data.py] --> B[Phase 2: src/data/build_dataset.py base]
    B --> C[Phase 3: src/data/feature_selection_tsfel.py]
    C --> D[Phase 4: src/data/build_dataset.py final]
    D --> E[Phase 5: src/train/train_baseline.py]
    E --> E1[GroupKFold CV]
    E1 --> E2[Optuna]
    E2 --> E3[Train + test]
    E3 --> E4[Anomaly scoring + drift]
    E3 --> F[Phase 6: src/train/evaluate_models.py]
    E4 --> H[Phase 8: src/train/inspect_anomalies.py]
```

`train_baseline.py` es ahora el punto único de ejecución del entrenamiento. Dentro de esa fase se ejecutan CV, Optuna, entrenamiento final, evaluación en test y detección de anomalías si sus flags están activos.

## Módulos principales

- `src/data/extract_data.py`
  - Carga sesiones FastF1.
  - Filtra vueltas limpias.
  - Extrae telemetría a 1 Hz.
  - Guarda parquet en `data/raw/`.

- `src/data/build_dataset.py`
  - Construye `data/interim/base_dataset.parquet`.
  - Construye `data/processed/final_dataset.parquet`.
  - Añade target, features físicas, rolling features y TSFEL.
  - Mantiene escritura incremental con fichero temporal para evitar parquets corruptos.

- `src/data/feature_selection_tsfel.py`
  - Toma una muestra controlada de vueltas.
  - Extrae TSFEL estadístico vuelta a vuelta.
  - Limpia columnas constantes o con demasiados NaN.
  - Calcula mutual information con el target para ordenar candidatas.
  - Selecciona de forma greedy: añade una feature solo si no supera el umbral de correlación con ninguna ya elegida.
  - Guarda ranking, resumen y selección final de features.

- `src/train/train_baseline.py`
  - Divide train/test por `LapUID`.
  - Carga solo vueltas y columnas necesarias desde `final_dataset.parquet`.
  - Aplica downcast de tipos para reducir memoria.
  - Codifica categóricas con OHE alineado entre train y test.
  - Ejecuta GroupKFold con grupos por vuelta.
  - Ejecuta Optuna importando los espacios de búsqueda desde `optimize_hyperparams.py`.
  - Entrena modelos finales y guarda métricas, predicciones y modelos.
  - Llama a `detect_anomalies.py` para puntuar anomalías y drift.

- `src/train/optimize_hyperparams.py`
  - Solo contiene `espacio_busqueda(trial, model_name)`.
  - No ejecuta estudios Optuna ni entrena modelos por su cuenta.

- `src/train/detect_anomalies.py`
  - Contiene helpers de scoring por lotes.
  - Calcula umbral por cuantíl sobre residuos de train.
  - Escribe scores de anomalía, resúmenes y eventos de drift.
  - No reconstruye splits ni carga modelos. Esa responsabilidad está en `train_baseline.py`.

- `src/train/evaluate_models.py`
  - Lee predicciones y métricas guardadas.
  - Genera tablas y gráficos offline de comparación.

- `src/train/inspect_anomalies.py`
  - Lee `anomaly_scores.parquet` y `anomaly_by_lap.parquet`.
  - Selecciona las vueltas más anómalas.
  - Busca referencias contextuales.
  - Carga del parquet final solo las `LapUID` necesarias para dibujar.
  - Guarda plots y CSV de inspección.

- `main.py`
  - Orquesta fases con la instancia `config.pipeline`.
  - No tiene CLI.

## Configuración

Toda la configuración vive en `src/config.py`.

### Rutas

`PathConfig` define:

- `paths.raw_data_dir`
- `paths.interim_data_dir`
- `paths.processed_data_dir`
- `paths.artifacts_dir`
- `paths.feature_selection_dir`
- `paths.models_dir`
- `paths.evaluation_dir`
- `paths.anomaly_dir`

### Fases globales

`PipelineConfig` controla las fases principales:

```python
pipeline.run_extract_phase
pipeline.run_build_base_phase
pipeline.run_tsfel_selection_phase
pipeline.run_build_final_phase
pipeline.run_train_phase
pipeline.run_evaluation_phase
pipeline.run_inspect_anomaly_phase
```

Ya no existe una fase global separada para Optuna ni para detección de anomalías. Ambas son subfases de entrenamiento.

### Entrenamiento

`TrainConfig` controla el entrenamiento:

```python
train.target_column
train.test_lap_ratio
train.random_state
train.train_max_rows
train.test_max_rows
train.cv_max_rows
train.cv_n_splits
train.random_forest_n_estimators
train.random_forest_max_depth
train.random_forest_max_samples
train.random_forest_n_jobs
train.decision_tree_max_depth
train.run_cv
train.run_optuna
train.run_anomaly_detection
```

`train_max_rows`, `test_max_rows` y `cv_max_rows` limitan filas mediante selección de vueltas completas. El split sigue siendo por `LapUID`.

### Optuna

`OptunaConfig` controla los estudios:

```python
optuna.models
optuna.n_trials
optuna.timeout_per_model
```

`optimize_hyperparams.py` solo define los rangos. `train_baseline.py` crea los estudios, evalúa con GroupKFold y guarda:

- `data/artifacts/optuna_best_params.json`
- `data/artifacts/optuna_trials.csv`

### Anomalías

`AnomalyConfig` controla scoring y drift:

```python
anomaly.model_name
anomaly.score_type
anomaly.threshold_method
anomaly.threshold_quantile
anomaly.score_batch_rows
anomaly.score_write_rows
anomaly.top_n
anomaly.plots_top_laps
anomaly.time_sort_columns
anomaly.use_adwin
anomaly.adwin_delta
anomaly.adwin_clock
anomaly.use_kswin
anomaly.use_pagehinkley
```

El umbral se calcula sobre residuos de train. Esa decisión evita usar información futura para decidir qué residual cuenta como anómalo.

## Artefactos generados

- Phase 1, extracción:
  - `data/raw/*.parquet`

- Phase 2, dataset base:
  - `data/interim/base_dataset.parquet`

- Phase 3, selección TSFEL:
  - `data/artifacts/feature_selection/tsfel_feature_ranking.csv`
  - `data/artifacts/feature_selection/selected_tsfel_features.json`
  - `data/artifacts/feature_selection/feature_selection_summary.json`

- Phase 4, dataset final:
  - `data/processed/final_dataset.parquet`

- Phase 5, entrenamiento:
  - `data/artifacts/train_test_laps.json`
  - `data/artifacts/cv_results.csv`
  - `data/artifacts/optuna_best_params.json`
  - `data/artifacts/optuna_trials.csv`
  - `data/artifacts/model_results.csv`
  - `data/artifacts/model_results.json`
  - `data/artifacts/test_predictions.parquet`
  - `data/artifacts/models/*.joblib`
  - `data/artifacts/models/linear_scaler.joblib`

- Anomalías, ejecutadas dentro de Phase 5 si `train.run_anomaly_detection=True`:
  - `data/artifacts/anomaly/anomaly_scores.parquet`
  - `data/artifacts/anomaly/drift_events.json`
  - `data/artifacts/anomaly/thresholds.json`
  - `data/artifacts/anomaly/top_anomalous_samples.parquet`
  - `data/artifacts/anomaly/anomaly_by_lap.parquet`
  - `data/artifacts/anomaly/anomaly_by_driver.parquet`
  - `data/artifacts/anomaly/anomaly_by_gp.parquet`

- Phase 6, evaluación offline:
  - `data/artifacts/evaluation/model_comparison.csv`
  - `data/artifacts/evaluation/metrics_barplot.png`
  - `data/artifacts/evaluation/real_vs_predicted.png`
  - `data/artifacts/evaluation/residuals_histogram.png`

- Phase 8, inspección visual:
  - `data/artifacts/anomaly/plots/*_comparison.png`
  - `data/artifacts/anomaly/plots/*_delta.png`
  - `data/artifacts/anomaly/plots/*_track.png`
  - `data/artifacts/anomaly/inspected_anomalies_summary.csv`

## Ejecución

Instala o sincroniza dependencias:

```bash
uv sync
```

Ejecuta el pipeline con los flags activos en `src/config.py`:

```bash
uv run python main.py
```

Ejecuta tests:

```bash
uv run python -m unittest
```

Formatea Python tocado:

```bash
uv run black <paths>
```

## Ejecución por fases

Activa solo la fase que quieras en `config.pipeline` y ejecuta `main.py`.

Ejemplo para entrenar con el dataset final ya existente:

```python
pipeline.run_extract_phase = False
pipeline.run_build_base_phase = False
pipeline.run_tsfel_selection_phase = False
pipeline.run_build_final_phase = False
pipeline.run_train_phase = True
pipeline.run_evaluation_phase = False
pipeline.run_inspect_anomaly_phase = False
```

Si quieres saltar subfases costosas dentro del entrenamiento:

```python
train.run_cv = False
train.run_optuna = False
train.run_anomaly_detection = False
```

## Modo PRUEBA y modo COMPLETO

En `src/config.py`, `RUN_MODE` controla el alcance de extracción:

- `RUN_MODE = "PRUEBA"` usa pocos GPs por año y limita vueltas por piloto.
- `RUN_MODE = "COMPLETO"` usa todos los GPs y pilotos configurados.

Este modo afecta a extracción y construcción de datasets. No reconstruye artefactos ya existentes por sí solo.

## Cómo funciona el entrenamiento consolidado

`train_baseline.py` sigue este orden:

1. lee `data/processed/final_dataset.parquet`;
2. calcula split train/test por `LapUID`;
3. muestrea vueltas completas si `train_max_rows`, `test_max_rows` o `cv_max_rows` lo requieren;
4. guarda `train_test_laps.json`;
5. ejecuta GroupKFold si `train.run_cv=True`;
6. ejecuta Optuna si `train.run_optuna=True`;
7. carga train/test ya recortados;
8. prepara features, target y metadatos;
9. entrena todos los modelos configurados en código;
10. evalúa en test y guarda métricas/predicciones/modelos;
11. selecciona el mejor modelo por RMSE de test;
12. ejecuta scoring de anomalías si `train.run_anomaly_detection=True`.

El entrenamiento usa siempre vueltas completas. Si el proceso limita filas, selecciona vueltas hasta aproximarse al objetivo, sin cortar una vuelta por la mitad.

## Modelos

El entrenamiento final incluye:

- `LinearRegression`
- `DecisionTree`
- `RandomForest`
- `HistGradientBoostingRegressor`
- `XGBoost`
- `LightGBM`

Optuna optimiza por defecto:

- `RandomForest`
- `HistGradientBoostingRegressor`
- `XGBoost`
- `LightGBM`

`LinearRegression` y `DecisionTree` quedan como baselines simples y defendibles.

## Definición de anomalía

Una anomalía puntual es una muestra con residual alto:

```text
anomaly_score = abs(y_true - y_hat)
is_anomaly = anomaly_score > threshold
```

El threshold sale del cuantíl configurado sobre residuos de train:

```python
anomaly.threshold_quantile = 0.99
```

Con `0.99`, el sistema marca como anomalías las muestras cuyo residual supera el percentil 99 de train. Al aplicar ese corte sobre todo el dataset histórico, la tasa final no tiene por qué ser exactamente 1%.

## Drift

El drift se calcula sobre la serie ordenada de `anomaly_score`.

El orden usa:

```python
anomaly.time_sort_columns = ["Year", "GP", "Driver", "LapUID", "SampleInLap"]
```

ADWIN está activo por defecto. KSWIN y PageHinkley quedan desactivados porque necesitan ajuste específico del dataset.

El residual y el drift responden a preguntas distintas:

- residual alto: muestra puntual que el modelo predice mal;
- drift: cambio sostenido en la distribución temporal de los scores.

## Inspección visual de anomalías

`inspect_anomalies.py` carga primero las tablas ligeras de anomalías. Después decide qué vueltas necesita y solo entonces lee telemetría desde `final_dataset.parquet`.

La referencia se elige con criterios contextuales:

- excluye la misma vuelta;
- prioriza mismo piloto, año y GP;
- considera `Compound`, `FreshTyre`, `Stint`, `TyreLife` y `LapNumber`;
- usa menor score medio como desempate.

La salida ayuda a explicar dónde aparece el residual alto:

- comparación de señales (`Speed`, `Throttle`, `Brake`, `RPM`);
- diferencias frente a referencia;
- mapa del trazado si existen `X` e `Y`;
- CSV con la referencia usada y el motivo del matching.

## Problemas de memoria resueltos

- `build_dataset.py` escribe datasets grandes de forma incremental.
- La fase final usa fichero temporal y promoción al terminar para no dejar parquets corruptos.
- TSFEL se calcula por vuelta y puede usar solo features seleccionadas cuando existe `selected_tsfel_features.json`.
- El entrenamiento no carga el dataset final completo.
- CV, train y test pueden limitar filas seleccionando vueltas completas.
- `detect_anomalies.py` puntúa por lotes y escribe resultados de forma incremental.
- `inspect_anomalies.py` no carga todo el parquet final para dibujar unas pocas vueltas.

Estas medidas no hacen barato el pipeline completo. Hacen que sea ejecutable en local con límites explícitos y trazabilidad de qué subconjunto se usó.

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

## Limitaciones

- No hay etiquetas reales de anomalía.
- El score alto indica discrepancia con el modelo, no prueba por sí solo un fallo físico o un incidente.
- El resultado depende del modelo y del subconjunto de vueltas usado para entrenar.
- La validación sigue agrupada por vuelta, pero no modela todavía una separación temporal estricta por temporada o evento.
- La inspección visual depende de encontrar una vuelta de referencia razonable.
- KSWIN y PageHinkley están disponibles como configuración, pero no están calibrados.

## Siguientes pasos

1. Comparar rendimiento por circuito, piloto y temporada.
2. Añadir una validación temporal más estricta por año o GP.
3. Revisar estabilidad de Optuna con más trials cuando el dataset final esté cerrado.
4. Calibrar `anomaly.threshold_quantile` con casos inspeccionados.
5. Comparar ADWIN con KSWIN y PageHinkley.
6. Añadir etiquetas débiles de anomalía si se define una regla defendible.
