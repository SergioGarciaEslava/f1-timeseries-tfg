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
7. detecte anomalías por residual sobre las predicciones del modelo,
8. genere explicabilidad SHAP offline para el modelo activo,
9. visualice anomalías, telemetría, métricas y SHAP en un dashboard exportado a React.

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
- La alineación entre TSFEL y target se hace por posición temporal dentro de la vuelta tras ordenar por `SampleInLap`, no por etiquetas heredadas del índice pandas.
- Split train/test **cronológico** por vuelta completa (`LapUID`), no por filas.
- Modelos baseline mínimos:
  - Linear Regression,
  - Decision Tree Regressor,
  - Random Forest Regressor.
- Persistencia de resultados intermedios a disco.

## Estructura actual

```text
f1-timeseries-tfg/
├── main.py
├── frontend/
│   ├── public/
│   │   └── data/
│   ├── src/
│   │   ├── components/
│   │   ├── data/
│   │   ├── styles/
│   │   ├── utils/
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── vite.config.ts
│   └── index.html
├── src/
│   ├── utils.py
│   ├── config/
│   │   ├── config.py
│   │   └── rosters.py
│   ├── export/
│   │   ├── data.py
│   │   ├── export_react.py
│   │   └── __init__.py
│   ├── data/
│   │   ├── extraction.py
│   │   ├── build_base_dataset.py
│   │   ├── feature_selection.py
│   │   ├── build_final_dataset.py
│   │   ├── features.py
│   │   ├── cleaning.py
│   │   ├── parquet_io.py
│   │   ├── splitting.py
│   │   └── _summary.py
│   └── train/
│       ├── data_loading.py
│       ├── preprocessing.py
│       ├── models.py
│       ├── cross_validation.py
│       ├── hyperparameter_search.py
│       ├── train_baseline.py
│       ├── detect_anomalies.py
│       ├── explain_model.py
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
    A[Phase 1: src/data/extraction.py] --> B[Phase 2: src/data/build_base_dataset.py]
    B --> C[Phase 3: src/data/feature_selection.py]
    C --> D[Phase 4: src/data/build_final_dataset.py]
    D --> E[Phase 5: src/train/train_baseline.py]
    E --> E1[Temporal CV por LapUID]
    E1 --> E2[Optuna]
    E2 --> E3[Train + test]
    E3 --> E4[Phase 6B: anomaly scoring]
    E4 --> G[Phase 7: src/train/explain_model.py]
    E3 --> F[Phase 6: src/train/evaluate_models.py]
    E4 --> H[Phase 8: src/train/inspect_anomalies.py]
    E4 --> I[Phase 8: src/export/export_react.py]
    G --> I
```

`train_baseline.py` es el orquestador de entrenamiento. Dentro de esa fase se ejecutan CV, Optuna, entrenamiento final y evaluación en test. La detección de anomalías puede ejecutarse como fase independiente reutilizando el modelo, el contrato de features y el split ya persistidos. La lógica auxiliar vive en módulos específicos de `src/train/` para mantener separadas carga de datos, preprocesado, modelos, CV, búsqueda de hiperparámetros y scoring.

## Módulos principales

### Estructura de `src/data/`

| Fichero | Responsabilidad |
|---|---|
| `extraction.py` | Fase 1. Carga sesiones FastF1, resamplea telemetría a 1 Hz y persiste raw parquet por piloto. |
| `cleaning.py` | Normalización de tipos/valores faltantes, reglas de vuelta limpia (`es_vuelta_limpia`) y merge meteorológico. |
| `features.py` | Target (`y_delta_d_1s`), variables físicas, rolling y extracción TSFEL. |
| `build_base_dataset.py` | Fase 2. Construye el dataset base (target + físicas + rolling) por bloques. |
| `feature_selection.py` | Fase 3. Selecciona variables TSFEL con mutual information + filtro de correlación. |
| `build_final_dataset.py` | Fase 4. Aplica TSFEL al dataset base y persiste el dataset final. |
| `parquet_io.py` | Escritura/lectura incremental de parquet por bloques de vuelta. |
| `splitting.py` | Split cronológico train/test por vueltas completas (`LapUID`). |
| `_summary.py` | Helper para escribir JSONs de resumen con `meta` (timestamp y snapshot de config). |

- `src/train/data_loading.py`
  - Divide train/test cronológicamente por `LapUID`.
  - Carga solo vueltas y columnas necesarias desde `final_dataset.parquet`.
  - Selecciona columnas de entrenamiento y recorta TSFEL según el ranking guardado.

- `src/train/preprocessing.py`
  - Aplica downcast de tipos para reducir memoria.
  - Codifica categóricas con OHE aprendido solo desde train.

- `src/train/models.py`
  - Construye modelos baseline y modelos optimizables.
  - Calcula métricas de regresión.
  - Carga modelos guardados y aplica predicción con el scaler persistido.

- `src/train/cross_validation.py`
  - Ejecuta `GroupKFold` agrupado por vuelta (`LapUID`): ninguna vuelta cae a la vez en train y validación del mismo pliegue. Determinista (sin `shuffle` ni `random_state`).

- `src/train/hyperparameter_search.py`
  - Define `espacio_busqueda(trial, model_name)`.
  - Ejecuta Optuna con los mismos folds `GroupKFold` y guarda mejores parámetros y trials.

- `src/train/train_baseline.py`
  - Orquesta split, CV, Optuna, entrenamiento final y evaluación en test.
  - Entrena modelos finales y guarda métricas, predicciones y modelos.
  - Selecciona el modelo final por RMSE de CV de Optuna; si la diferencia relativa
    entre los mejores es menor que `train.selection_tie_threshold` (1 % por defecto)
    se considera empate técnico y desempata por RMSE de test (`RMSE_test_tiebreak`).
  - Expone una fase independiente para regenerar anomalías desde artefactos guardados.

- `src/train/detect_anomalies.py`
  - Contiene helpers de scoring por lotes.
  - Calcula umbral por cuantíl sobre residuos de train.
  - Escribe scores de anomalía y resúmenes.
  - No reconstruye splits ni carga modelos. Esa responsabilidad está en `train_baseline.py`.

- `src/train/evaluate_models.py`
  - Lee predicciones y métricas guardadas.
  - Genera tablas y gráficos offline de comparación.

- `src/train/explain_model.py`
  - Calcula SHAP offline para el mejor modelo persistido.
  - Genera importancia global y explicaciones locales para top anomalías.
  - No se ejecuta desde Streamlit.

- `src/train/inspect_anomalies.py`
  - Lee `anomaly_scores.parquet` y `anomaly_by_lap.parquet`.
  - Selecciona las vueltas más anómalas.
  - Busca referencias contextuales.
  - Carga del parquet final solo las `LapUID` necesarias para dibujar.
  - Guarda plots y CSV de inspección.

- `src/export/`
  - Exporta artefactos en JSON para consumirlos de forma estática desde el frontend React.
  - Genera un archivo de estado global, un índice de vueltas y un JSON por cada vuelta anómala que consolida telemetría, predicciones y SHAP.
  - No entrena modelos, no recalcula anomalías y no calcula SHAP en runtime.

- `main.py`
  - Orquesta fases con la instancia `config.pipeline`.
  - No tiene CLI.

## Configuración

Toda la configuración vive en `src/config/config.py` y se expone como `config` desde `src.config`.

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
- `paths.explainability_dir`

### Fases globales

`PipelineConfig` controla las fases principales:

```python
pipeline.run_extract_phase
pipeline.run_build_base_phase
pipeline.run_tsfel_selection_phase
pipeline.run_build_final_phase
pipeline.run_train_phase
pipeline.run_evaluation_phase
pipeline.run_anomaly_detection_phase
pipeline.run_inspect_anomaly_phase
pipeline.run_explainability
pipeline.parallel_workers
```

Optuna sigue siendo una subfase de entrenamiento. La detección de anomalías puede ejecutarse como fase global independiente con `pipeline.run_anomaly_detection_phase=True`, sin repetir CV, Optuna ni entrenamiento.

`pipeline.parallel_workers = 4` activa el modo paralelo de la fase 4 usando procesos con `spawn`. En modo paralelo, la fase 4 lee `data/interim/base_dataset.parquet` por chunks acotados de vueltas completas para no cargar el dataset base entero en memoria. Si necesitas reducir consumo de CPU o depurar, usa `pipeline.parallel_workers = 0` para modo secuencial.

### Extracción y señales

`ExtractConfig` controla el alcance de FastF1:

```python
extract.run_mode
extract.session_type
extract.clean_track_status
extract.years
extract.gps_by_year
extract.drivers_by_year
extract.use_small_sample
extract.max_laps_per_driver
```

`SignalConfig` controla la frecuencia y ventanas temporales:

```python
signal.sample_rate_hz
signal.target_seconds
signal.rolling_window_seconds
```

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
train.selection_tie_threshold
train.run_cv
train.run_optuna
train.run_anomaly_detection
```

`train_max_rows`, `test_max_rows` y `cv_max_rows` limitan filas mediante selección de vueltas completas. El split sigue siendo por `LapUID`.

`selection_tie_threshold` define el empate técnico en la selección del modelo final:
si la diferencia relativa de RMSE de CV de Optuna entre los mejores modelos es menor
que este umbral, gana el de menor RMSE en test.

Valores actuales:

```python
train.train_max_rows = 1_000_000
train.test_max_rows = 500_000
train.cv_max_rows = 500_000
train.random_forest_n_estimators = 150
train.random_forest_max_depth = 14
```

### Optuna

`OptunaConfig` controla los estudios:

```python
optuna.models
optuna.n_trials
optuna.timeout_per_model
```

`hyperparameter_search.py` define los rangos y crea los estudios Optuna. Evalúa con folds `GroupKFold` por vuelta y guarda:

- `data/artifacts/optuna_best_params.json`
- `data/artifacts/optuna_trials.csv`

Valores actuales:

```python
optuna.n_trials = 12
optuna.timeout_per_model = 7200  # cap de 2 h por modelo
```

`RandomForest` queda fuera de la búsqueda: un solo trial sobre la CV (5 folds,
~500k filas) tarda ~3.7 h y agotaba el presupuesto de los demás. El cap de 7200 s
deja a los tres boosters completar sus 12 trials con margen.

### Anomalías

`AnomalyConfig` controla scoring de anomalias:

```python
anomaly.score_type
anomaly.threshold_method
anomaly.threshold_quantile
anomaly.warning_quantile
anomaly.score_batch_rows
anomaly.score_write_rows
anomaly.top_n
anomaly.plots_top_laps
anomaly.report_min_sample_in_lap
anomaly.time_sort_columns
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
  - `data/artifacts/models/feature_columns.json`
  - `data/artifacts/models/model_metadata.json`

- Anomalías, ejecutadas como Phase 6B con `pipeline.run_anomaly_detection_phase=True` o dentro de Phase 5 si se conserva `train.run_anomaly_detection=True`:
  - `data/artifacts/evaluation/train_residuals.parquet` (residuos con signo, predicho − real, del modelo final sobre el train muestreado)
  - `data/artifacts/anomaly/anomaly_scores.parquet`
  - `data/artifacts/anomaly/thresholds.json`
  - `data/artifacts/anomaly/top_anomalous_samples.parquet`
  - `data/artifacts/anomaly/anomaly_by_lap.parquet`
  - `data/artifacts/anomaly/anomaly_by_driver.parquet`
  - `data/artifacts/anomaly/anomaly_by_gp.parquet`

  Los artefactos enriquecidos de anomalías añaden:
  - en `anomaly_scores.parquet`: `prediction_error`, `absolute_error`, `severity`, `threshold`, `visual_warning_threshold`;
  - en `anomaly_by_lap.parquet`: `max_severity`, `top_sample_in_lap`;
  - en `thresholds.json`: `score_type`, `warning_quantile`, `visual_warning_threshold`.

- Phase 6, evaluación offline:
  - `data/artifacts/evaluation/model_comparison.csv`
  - `data/artifacts/evaluation/metrics_MAE.png`
  - `data/artifacts/evaluation/metrics_MSE.png`
  - `data/artifacts/evaluation/metrics_RMSE.png`
  - `data/artifacts/evaluation/metrics_R2.png`
  - `data/artifacts/evaluation/real_vs_predicted.png`
  - `data/artifacts/evaluation/residuals_histogram.png`
  - `data/artifacts/evaluation/residuals_train_histogram.png` (a partir de `train_residuals.parquet`; se omite si el artefacto no existe)

- Phase 7, explicabilidad SHAP:
  - `data/artifacts/explainability/shap_local.parquet`
  - `data/artifacts/explainability/shap_global.parquet`
  - `data/artifacts/explainability/shap_summary.json`

  SHAP se calcula solo para top anomalías y una muestra global de entrenamiento. No se calcula para todo el dataset.

- Phase 8, inspección visual:
  - `data/artifacts/anomaly/plots/*_comparison.png`
  - `data/artifacts/anomaly/plots/*_delta.png`
  - `data/artifacts/anomaly/plots/*_track.png`
  - `data/artifacts/anomaly/inspected_anomalies_summary.csv`

- Phase 9, exportación React:
  - `frontend/public/data/global_state.json`
  - `frontend/public/data/laps_index.json`
  - `frontend/public/data/laps/*.json`

## Ejecución

Instala o sincroniza dependencias:

```bash
uv sync
```

Ejecuta el pipeline con los flags activos en `src/config/config.py`:

```bash
uv run python main.py
```

Ejecuta tests:

```bash
uv run python -m unittest
```

El dashboard ahora está construido en React y Vite y consume JSONs pregenerados por la fase de exportación (`export_react_phase`). Para levantarlo:

```bash
cd frontend
npm install
npm run dev
```

El dashboard consume los artefactos exportados a `frontend/public/data/`. Si falta SHAP o los artefactos todavía no están generados, muestra estados vacíos o degradados; no fabrica datos.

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
pipeline.run_anomaly_detection_phase = False
pipeline.run_inspect_anomaly_phase = False
pipeline.run_explainability = False
```

Si quieres saltar subfases costosas dentro del entrenamiento:

```python
train.run_cv = False
train.run_optuna = False
train.run_anomaly_detection = False
```

## Modo PRUEBA y modo COMPLETO

En `src/config/config.py`, `extract.run_mode` controla el alcance de extracción:

- `extract.run_mode = "PRUEBA"` usa pocos GPs por año y limita vueltas por piloto.
- `extract.run_mode = "COMPLETO"` usa todos los GPs y pilotos configurados.

Este modo afecta a extracción y construcción de datasets. No reconstruye artefactos ya existentes por sí solo.

## Cómo funciona el entrenamiento consolidado

`train_baseline.py` sigue este orden:

1. lee `data/processed/final_dataset.parquet`;
2. calcula split train/test cronológico por `LapUID`;
3. muestrea vueltas completas si `train_max_rows`, `test_max_rows` o `cv_max_rows` lo requieren;
4. guarda `train_test_laps.json`;
5. ejecuta CV `GroupKFold` agrupada por vuelta si `train.run_cv=True`;
6. ejecuta Optuna sobre esos mismos folds `GroupKFold` si `train.run_optuna=True`;
7. carga train/test ya recortados;
8. prepara features, target y metadatos;
9. entrena todos los modelos configurados en código;
10. evalúa en test y guarda métricas/predicciones/modelos;
11. selecciona el mejor modelo por RMSE medio de Optuna o CV `GroupKFold` (o RMSE de test como fallback si `run_cv=False`);
12. opcionalmente ejecuta scoring de anomalías si `train.run_anomaly_detection=True`.

Para regenerar anomalías sin reentrenar, activar:

```python
pipeline.run_train_phase = False
pipeline.run_anomaly_detection_phase = True
pipeline.run_explainability = True
pipeline.run_inspect_anomaly_phase = True
```

El entrenamiento usa siempre vueltas completas. Si el proceso limita filas, selecciona vueltas hasta aproximarse al objetivo, sin cortar una vuelta por la mitad.

Cuando existe `selected_tsfel_features.json`, esa lista es la fuente de verdad para las columnas TSFEL usadas en entrenamiento. El ranking `tsfel_feature_ranking.csv` queda como artefacto explicativo y fallback, pero no debe sustituir a la selección final MI + correlación.

## Modelos

El entrenamiento final incluye:

- `LinearRegression`
- `DecisionTree`
- `RandomForest`
- `HistGradientBoostingRegressor`
- `XGBoost`
- `LightGBM`

Optuna optimiza por defecto:

- `HistGradientBoostingRegressor`
- `XGBoost`
- `LightGBM`

`RandomForest` se entrena como baseline con los hiperparámetros fijos de
`TrainConfig`, pero se excluye de Optuna por su coste por trial.

`LinearRegression` y `DecisionTree` quedan como baselines simples y defendibles.

## Definición de anomalía

Una anomalía puntual es una muestra con residual alto:

```text
anomaly_score = abs(y_true - y_hat)
is_anomaly = anomaly_score > threshold
```

En los artefactos enriquecidos, el error firmado se guarda como:

```text
prediction_error = y_hat - y_true
absolute_error = abs(prediction_error)
severity = normal | warning | high
```

`severity` es una categoría visual derivada de los umbrales. No es una etiqueta real de incidente.

El threshold sale del cuantíl configurado sobre residuos de train:

```python
anomaly.threshold_quantile = 0.99
anomaly.warning_quantile = 0.95
```

Con `0.99`, el sistema marca como anomalías las muestras cuyo residual supera el percentil 99 de train. `warning_quantile=0.95` crea un aviso visual previo para el dashboard. Al aplicar ese corte sobre todo el dataset histórico, la tasa final no tiene por qué ser exactamente 1%.

El scoring bruto se calcula para todas las muestras, incluyendo `SampleInLap=0`. Para ranking, SHAP local, frontend e inspección visual se excluye el borde inicial de vuelta con:

```python
anomaly.report_min_sample_in_lap = 10
```

Esto evita que la selección visual quede dominada por el primer instante de cada vuelta, que es una zona de borde temporal menos estable para un target a 1 Hz.

## Inspección visual de anomalías

`inspect_anomalies.py` carga primero las tablas ligeras de anomalías. Después decide qué vueltas necesita y solo entonces lee telemetría desde `final_dataset.parquet`.

La referencia se elige con una cascada de 3 ámbitos (para en el primero que encuentra candidatos):

- **Ámbito 0** (stint adyacente): mismo Driver, Year, GP, Stint, Compound, FreshTyre. Filtra candidatos con `anomaly_rate <= 0.02` (como máximo 2% de muestras anómalas). Ordena por cercanía en número de vuelta (N-1, N+1, N-2...) y menor mean_anomaly_score.
- **Ámbito 1** (misma carrera): mismo Driver, Year, GP. Ordena por Compound, FreshTyre, Stint, TyreLife, LapNumber y menor score.
- **Ámbito 2** (mismo circuito): mismo Driver, GP (cualquier año). Mismo criterio de ordenación que Ámbito 1.

El criterio de normalidad en Ámbito 0 usa `anomaly_rate <= 0.02` en vez de `max_severity == "normal"` porque con q=0.99 el 98.9% de vueltas tienen al menos un sample por encima del umbral. El 2% de rate admite vueltas con comportamiento global claramente normal (mean_score ~0.73) frente a las target (~2.0+).

La salida ayuda a explicar dónde aparece el residual alto:

- comparación de señales (`Speed`, `Throttle`, `Brake`, `RPM`);
- diferencias frente a referencia;
- mapa del trazado si existen `X` e `Y`;
- CSV con la referencia usada y el motivo del matching.

## Dashboard React

Frontend SPA (React + Vite + TypeScript) que consume los JSONs estáticos de la fase de exportación. Sin servidor backend, sin Python en el navegador.

Componentes principales:

- **Sidebar** — lista de vueltas anómalas (top N) filtrable por GP, con badge de severidad y score.
- **CircuitAnomalyMap** — mapa SVG del circuito con coordenadas reales X/Y, coloreado por intensidad de anomaly score. Panel fijo en esquina superior izquierda con speed, throttle, brake, RPM y score de la muestra en hover/seleccion.
- **TelemetryChart** — graficos Plotly (WebGL) multi-canal sincronizados: Speed y Anomaly Score (grandes), Throttle, Brake y RPM (secundarios). Superposicion de telemetria de referencia, regiones de severidad, lineas de umbral.
- **DistanceTimelineBar** — barra horizontal de la vuelta con regiones de severidad y navegacion por click.
- **SelectedAnomalyPanel** — metricas de la muestra seleccionada: y_true, y_hat, anomaly score.
- **ModelMetricsPanel** — tabla comparativa de todos los modelos con modelo activo destacado e hiperparametros Optuna.
- **ExplainabilityPanel** — SHAP local (top features de la muestra seleccionada).
- **GlobalExplainabilityPanel** — SHAP global (top 10 features del modelo).

Interaccion: cursor sincronizado entre mapa, graficos y barra de distancia (hover + click). Todos los componentes hoja estan envueltos en `React.memo`; datos derivados memoizados con `useMemo`; callbacks estabilizados con `useCallback`.

La app consume los artefactos exportados a `frontend/public/data/`. Si falta SHAP u otros artefactos, muestra estados vacios informativos; nunca crashea ni fabrica datos.

## Problemas de memoria resueltos

- `build_base_dataset.py` y `build_final_dataset.py` escriben datasets grandes de forma incremental.
- La fase final usa fichero temporal y promoción al terminar para no dejar parquets corruptos.
- TSFEL se calcula por vuelta y puede usar solo features seleccionadas cuando existe `selected_tsfel_features.json`.
- El entrenamiento no carga el dataset final completo.
- CV, train y test pueden limitar filas seleccionando vueltas completas.
- El split y la CV evitan entrenar contra vueltas cronológicamente posteriores a su test o validación.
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
- La severidad (`normal`, `warning`, `high`) es una categoría visual derivada de cuantiles.
- SHAP explica contribuciones al output del modelo, no causalidad física.
- `shap_local.parquet` solo cubre las top anomalías configuradas, no todas las muestras.
- El resultado depende del modelo y del subconjunto de vueltas usado para entrenar.
- La validación se agrupa por vuelta (`LapUID`) con `GroupKFold`: ninguna vuelta se reparte entre train y validación, pero los pliegues no respetan el orden temporal entre vueltas (a diferencia del hold-out train/test, que sí es cronológico con test = última temporada). Sigue siendo una validación offline sobre datos históricos, no una simulación completa de producción en directo.
- La inspección visual depende de encontrar una vuelta de referencia razonable.
- El umbral de anomalía es global: se calcula como cuantil 0.99 sobre los residuos de train sin diferenciar contexto. En zonas de baja velocidad el error absoluto es naturalmente menor, así que el threshold único sobre-flaggea anomalías en secciones complejas (curvas, frenadas) e infra-flaggealas en secciones simples (rectas largas).

## Siguientes pasos

1. Comparar rendimiento por circuito, piloto y temporada.
2. Añadir una validación externa por año o GP completo.
3. Revisar estabilidad de Optuna con más trials cuando el dataset final esté cerrado.
4. Calibrar `anomaly.threshold_quantile` con casos inspeccionados.
5. Añadir etiquetas débiles de anomalía si se define una regla defendible.
