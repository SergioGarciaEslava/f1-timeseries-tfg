# Refactor de la fase de entrenamiento — diseño

**Fecha:** 2026-05-01
**Alcance:** estructural. Trocear `src/train/train_baseline.py` (717 líneas, todo junto) en módulos cohesivos. Sin cambios de lógica de entrenamiento, sin cambios en `src/config/`.

---

## 1. Motivación

`src/train/train_baseline.py` mezcla seis responsabilidades distintas en un único fichero: carga y split por vuelta, preprocesado, fábrica de modelos, cross-validation, búsqueda con Optuna, orquestación y disparo de detección de anomalías. Esto:

- Dificulta razonar sobre el flujo: para entender qué hace `ejecutar_entrenamiento` hay que saltar entre 700 líneas.
- Hace que `detect_anomalies.py` importe funciones marcadas como privadas (`_normalizar_tabla`, `CATEGORICAL_COLUMNS`) desde el orquestador, generando acoplamiento indebido.
- Bloquea tests aislados: no se pueden testear `normalizar_tabla`, `construir_modelo_por_nombre` o el espacio de búsqueda de hiperparámetros sin levantar todo el pipeline.

El usuario ha pedido **solo refactor estructural**. La configuración (`src/config/config.py`) **no se toca** en este spec — se evaluó splittearla y se descartó por el coste de tocar 182 referencias en 11 ficheros sin ganancia clara.

El spec también documenta, en una sección de follow-ups, problemas de RAM y tiempo identificados durante el análisis del código actual, **sin implementarlos aquí**.

---

## 2. Arquitectura

### 2.1 Antes

```
src/train/
  train_baseline.py        (717 líneas, todo mezclado)
  optimize_hyperparams.py  (38 líneas, solo espacio_busqueda)
  detect_anomalies.py      (importa de train_baseline)
  evaluate_models.py
  inspect_anomalies.py
```

### 2.2 Después

```
src/config/                ← INTACTO
src/train/
  data_loading.py          ~150 líneas
  preprocessing.py         ~90 líneas
  models.py                ~90 líneas
  cross_validation.py      ~70 líneas
  hyperparameter_search.py ~80 líneas (absorbe optimize_hyperparams.py)
  train_baseline.py        ~140 líneas (orquestador delgado)
  detect_anomalies.py      (3 imports reapuntados)
  evaluate_models.py       (sin cambio)
  inspect_anomalies.py     (sin cambio)
```

### 2.3 Decisiones tomadas

- **`optimize_hyperparams.py` desaparece.** Su única función `espacio_busqueda` se mueve a `hyperparameter_search.py` porque es su único consumidor. Reduce un fichero suelto.
- **`_ejecutar_deteccion_anomalias` se queda en `train_baseline.py`.** Es glue de orquestación entre training y `detect_anomalies`, no una fase reusable.
- **Constantes de paths a artifacts** (`METRICS_CSV_FILE`, `PREDICTIONS_FILE`, `SPLIT_INFO_FILE`, `CV_RESULTS_FILE`) viven en `train_baseline.py` porque son outputs del pipeline. **Constantes de inputs** (`FINAL_DATASET_FILE`, `SELECTED_TSFEL_FILE`, `TSFEL_RANKING_FILE`) se mueven a `data_loading.py` porque es quien las lee.
- **Constantes de columnas:**
  - `CATEGORICAL_COLUMNS`, `DROP_COLUMNS`, `PREDICTION_INFO_COLUMNS` → `preprocessing.py`.
  - `DEFAULT_MODEL_NAMES` → `models.py`.
  - `OPTUNA_PARAMS_FILE`, `OPTUNA_TRIALS_FILE` → `hyperparameter_search.py`.
- **API pública del config intacta.** Todos los `config.train.*`, `config.tsfel.*`, `config.paths.*` siguen funcionando idéntico.

---

## 3. Detalle por módulo

### 3.1 `src/train/data_loading.py`

**Constantes**
- `FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"`
- `SELECTED_TSFEL_FILE = config.paths.feature_selection_dir / "selected_tsfel_features.json"`
- `TSFEL_RANKING_FILE = config.paths.feature_selection_dir / "tsfel_feature_ranking.csv"`

**Funciones (sin cambios de lógica)**
- `obtener_filtros_dataset(lap_ids)` — filtros parquet.
- `cargar_metadatos_division(lap_ids)` — solo `LapUID`, `Year`, target.
- `cargar_nombres_tsfel_clasificados()` — lee ranking/selected json.
- `obtener_columnas_entrenamiento()` — recorta TSFEL al top-N.
- `cargar_tabla_division(lap_ids, columns)` — lee parquet + llama a `preprocessing.normalizar_tabla`.
- `dividir_por_vuelta()` — train/test split por LapUID.
- `muestrear_vueltas_por_ano(...)` — sampling estratificado por año.
- `guardar_informacion_division(...)` — escribe `train_test_laps.json`.

### 3.2 `src/train/preprocessing.py`

**Constantes**
- `CATEGORICAL_COLUMNS = ["GP", "Driver", "Team", "Compound", "FreshTyre"]`
- `DROP_COLUMNS = ["Time", "SessionTime", "Date"]`
- `PREDICTION_INFO_COLUMNS = ["LapUID", "Year", "GP", "Driver", "LapNumber", "SampleInLap"]`

**Funciones**
- `normalizar_tabla(df)` — antes `_normalizar_tabla`, ahora pública porque la consume `data_loading` y `detect_anomalies`.
- `codificar_categoricas(train, test)` — antes `_codificar_categoricas`, ahora pública por consistencia.
- `preparar_variables(train_data, test_data)` — split features/target/info.

### 3.3 `src/train/models.py`

**Constantes**
- `DEFAULT_MODEL_NAMES = ["LinearRegression", "DecisionTree", "RandomForest", "HistGradientBoostingRegressor", "XGBoost", "LightGBM"]`

**Funciones**
- `construir_modelo_por_nombre(name, params, train_rows)`.
- `calcular_metricas(y_true, y_pred)`.
- `cargar_modelo(model_name)`.
- `predecir_features_modelo(model, features)`.

### 3.4 `src/train/cross_validation.py`

**Funciones**
- `validar_con_group_kfold(train_metadata, training_columns)` — usa `data_loading.cargar_tabla_division`, `data_loading.muestrear_vueltas_por_ano`, `preprocessing.preparar_variables`, `models.construir_modelo_por_nombre`, `models.calcular_metricas`.

### 3.5 `src/train/hyperparameter_search.py`

**Constantes**
- `OPTUNA_PARAMS_FILE = config.paths.artifacts_dir / "optuna_best_params.json"`
- `OPTUNA_TRIALS_FILE = config.paths.artifacts_dir / "optuna_trials.csv"`

**Funciones**
- `espacio_busqueda(trial, name)` — movida desde `optimize_hyperparams.py`.
- `ejecutar_optuna(x_all, y_all, groups)` — antes `_ejecutar_optuna`, ahora pública.

### 3.6 `src/train/train_baseline.py` (orquestador)

**Constantes**
- `METRICS_CSV_FILE`, `METRICS_JSON_FILE`, `PREDICTIONS_FILE`, `SPLIT_INFO_FILE`, `CV_RESULTS_FILE`.

**Funciones**
- `ejecutar_entrenamiento()` — orquestación.
- `_ejecutar_deteccion_anomalias(...)` — glue con `detect_anomalies`.

### 3.7 Cambios externos al orquestador

**`src/train/detect_anomalies.py:16-19`** — única edición fuera de `train_baseline.py`:
```python
# antes
from src.train.train_baseline import (
    CATEGORICAL_COLUMNS,
    _normalizar_tabla,
    predecir_features_modelo,
)
# después
from src.train.preprocessing import CATEGORICAL_COLUMNS, normalizar_tabla
from src.train.models import predecir_features_modelo
```

**`main.py:29`** — sin cambio. `ejecutar_entrenamiento` sigue importándose desde `train_baseline`.

**`evaluate_models.py`, `inspect_anomalies.py`** — sin cambio.

---

## 4. Diagnóstico de RAM y tiempo (informativo, NO se implementa en este spec)

Documentación del análisis hecho durante el diseño para que quede registro defendible y guíe specs futuros. **Ninguna de estas optimizaciones forma parte del refactor.**

### 4.1 Estado de la máquina

- 16 GB RAM, ~8 GB libres, swap 3.7 GB.
- `base_dataset.parquet`: 9.28 M filas × 56 columnas (3.2 GB en disco).
- `final_dataset.parquet`: 9.28 M filas × 111 columnas (5.1 GB en disco).
- Descomprimido en RAM con dtypes por defecto (float64 + object): pico estimado 12-18 GB para `final_dataset` cargado entero.

### 4.2 Hot-spot crítico — `feature_selection.py:223`

```python
base_data = pd.read_parquet(BASE_DATASET_FILE)  # sin columns ni filters
```

Carga las 9.28 M filas × 56 columnas en RAM (pico estimado **6-10 GB descomprimido**). Tu máquina tiene 8 GB libres → OOM antes de que TSFEL arranque. **Es la causa real de que TSFEL no se pueda ejecutar.**

Las 7 columnas que realmente necesita `feature_selection`: `LapUID`, `SampleInLap`, target, y las 5 señales TSFEL (`Speed`, `Throttle`, `RPM`, `Acceleration`, `AngleChange`).

**Mitigación de una línea:**
```python
base_data = pd.read_parquet(
    BASE_DATASET_FILE,
    columns=["LapUID", "SampleInLap", config.train.target_column, *config.tsfel.input_columns],
)
```

Reduce el pico de ~10 GB a ~700 MB.

### 4.3 Hot-spot crítico — `build_final_dataset.py:122-129`

```python
sample = pd.read_parquet(FINAL_DATASET_FILE).head(1)        # carga 5.1 GB
final_columns = sample.columns.tolist()
base_sample = pd.read_parquet(BASE_DATASET_FILE).head(1)    # carga 3.2 GB
base_columns = base_sample.columns.tolist()
```

Cargas los dos parquets enteros (8 GB descomprimido) **solo para leer los nombres de columnas**. Mitigación: `pq.ParquetFile(...).schema.names` (instantáneo, RAM ≈ 0).

### 4.4 Hot-spot de tiempo — `features.py:251`

```python
tsfel.time_series_features_extractor(..., n_jobs=None)
```

`n_jobs=None` arranca un `ProcessPoolExecutor` con todos los cores, **una vez por vuelta** (~132K vueltas en phase 4). Para ventanas de 5 muestras × 5 señales, el overhead de fork/spawn supera el coste real de las features. Mitigación: `n_jobs=1`. Si se quiere paralelizar de verdad, hacerlo a nivel de vuelta, no de ventana.

### 4.5 NaN y constantes en TSFEL — comportamiento esperado, no bug

Los filtros de `limpiar_matriz_variables` (NaN ratio > 20% y `nunique == 1`) descartan columnas porque TSFEL **legítimamente** las produce así. Razones:

1. **Ventanas con señal constante:** `AngleChange` ≈ 0 en rectas largas → varianza = 0 → `skewness`/`kurtosis` = NaN.
2. **Cancelación catastrófica** en momentos estadísticos sobre ventanas casi-constantes (TSFEL ya suprime el warning).
3. **Features siempre cero para señales no negativas** (todas tus señales lo son): `negative_turning_points`, `area_below_zero`, etc.
4. **Features redundantes en ventanas de 5 muestras:** `ecdf_percentile_count_X` con X=20%/40%/60%/80% puede saturar.

No es un síntoma de bug. Es la razón por la que existen los filtros.

### 4.6 Hot-spots de tiempo en `train_baseline.py`

Estimación con config actual (`train_max_rows=30K`, `cv_max_rows=10K`, `n_trials=5`, `cv_n_splits=5`, `n_jobs=1`):

| Fase | Tiempo estimado |
|---|---|
| CV (5 folds × 6 modelos) | 4-6 min |
| Optuna (4 × 5 trials × 5 folds) | 8-15 min |
| Final train (6 modelos sobre 30K) | 3-5 min |
| Anomaly scoring (9.28 M filas) | 5-10 min |
| **Total** | **20-35 min** |

**Cuellos identificados:**
1. **`random_forest_n_jobs=1`** + XGBoost `n_jobs=1` + LightGBM `n_jobs=1`. Todos los modelos paralelizables se ejecutan en un solo core. Speedup esperado con `n_jobs=-1`: 4-8x.
2. **`random_forest_n_estimators=250` con `max_depth=18`**: rendimiento marginal decreciente más allá de 100-150 árboles para tu volumen de datos.
3. **Optuna multiplicativo:** `n_trials × cv_n_splits × len(optuna.models)` = 5 × 5 × 4 = 100 fits.
4. **Anomaly scoring** sobre 9.28 M filas con RF de 250 árboles.

### 4.7 Reproducibilidad — estado actual y gaps

**Lo que ya está bien (verificado en código):**
- `random_state=42` propagado a `train_test_split`, todos los regresores, `TPESampler`.
- `GroupKFold` sin shuffle → determinista.
- `muestrear_vueltas_por_ano` usa seed reproducible.
- `pd.get_dummies` con unión de categorías estable.

**Gaps a cerrar para defensa rigurosa:**
- **LightGBM con `n_jobs > 1` no es determinista** sin `deterministic=True` y `force_col_wise=True`.
- **`numpy.random.seed` global no fijado.** Recomendable: `np.random.seed(config.train.random_state)` y `random.seed(...)` al inicio de `ejecutar_entrenamiento`.
- **Logging de reproducibilidad:** guardar en `train_test_laps.json` un campo `reproducibility_info` con `git_sha`, `flow_version` y versiones de scikit-learn, xgboost, lightgbm.

### 4.8 Estratificación del sampling — análisis honesto

`muestrear_vueltas_por_ano` **solo estratifica por `Year`**. No garantiza que cada `GP` o cada `Driver` aparezca en la muestra. Con 30K filas (≈0.4% del dataset) puede perder GPs o pilotos enteros por azar. Con 500K filas (≈7%) la cobertura empírica será muy alta de facto, pero no es una garantía formal.

Para defensa académica conviene reportar cobertura empírica tras el sampling.

---

## 5. Follow-ups recomendados (specs separados)

Por orden de impacto, no se implementan en este refactor:

1. **Crear spec separado para los fixes de RAM y tiempo del pipeline de datos.** Siguiente paso inmediato tras cerrar este refactor. Debe cubrir, como mínimo:
   - §4.2 — `feature_selection.py:223` carga `base_dataset.parquet` entero (causa real del OOM al ejecutar TSFEL).
   - §4.3 — `build_final_dataset.py:122-129` lee los dos parquets enteros solo para obtener nombres de columnas.
   - §4.4 — `features.py:251` usa `tsfel.n_jobs=None` arrancando un pool de procesos por cada vuelta.

   El spec debe medir el pico de RAM antes y después de cada fix (con `psutil` o `tracemalloc`) para que las mejoras sean defendibles, no solo intuitivas. Es un spec pequeño (3 cambios de 1-2 líneas cada uno + telemetría), pero **es el bloqueante real** para que el usuario pueda volver a ejecutar la fase de selección de features en su máquina.

2. **Fix RAM `feature_selection.py:223`** — añadir `columns=` al `read_parquet`. Una línea. Desbloquea TSFEL en máquinas con ~8 GB libres. (Cubierto por #1.)
3. **Fix RAM `build_final_dataset.py:122-129`** — usar `pq.ParquetFile(...).schema.names`. Dos líneas. (Cubierto por #1.)
4. **TSFEL `n_jobs=1` en `features.py`** — una línea. Acelera phase 4 ~3-5x. (Cubierto por #1.)
5. **Activar `n_jobs=-1` en RF, XGBoost, LightGBM.** Ajustar `random_forest_n_jobs` en `TrainConfig` y `n_jobs` en los constructores de XGB/LGBM en `models.py` post-refactor.
6. **Subir `tsfel.max_features` de 30 a 60-80.** Los gradient boosters (HistGB, XGB, LightGBM) aprovechan matrices anchas; RF aguanta sin problema con `max_features='sqrt'`. Cambio de una línea en `TsfelConfig`.
7. **Tabla de palancas para budget 1-2h con prioridad en calidad y reproducibilidad:**

| Param | Actual | Sugerido (1-2h) |
|---|---|---|
| `random_forest_n_jobs` | `1` | `-1` |
| `random_forest_n_estimators` | `250` | `300` |
| `random_forest_max_depth` | `18` | `20` |
| `cv_n_splits` | `5` | `5` |
| `optuna.n_trials` | `5` | `20` |
| `optuna.timeout_per_model` | `600` | `900` |
| `train_max_rows` | `30_000` | `500_000` |
| `cv_max_rows` | `10_000` | `100_000` |
| `test_max_rows` | `10_000` | `100_000` |
| `random_forest_max_samples` | `30_000` | `100_000` |

Tiempo estimado con palancas aplicadas: 87-128 min ≈ 1.5-2.1h.

8. **Reproducibilidad estricta:**
   - `LGBMRegressor(deterministic=True, force_col_wise=True)`.
   - `np.random.seed` y `random.seed` al inicio de `ejecutar_entrenamiento`.
   - Campo `reproducibility_info` en `train_test_laps.json` con `git_sha` + versiones.

9. **Reporte de cobertura empírica del sampling** — script post-sampling que cuente cuántos GPs únicos, pilotos únicos, años únicos hay en `sampled_train_laps`. Si la cobertura cae, evaluar estratificación `Year × GP`.

---

## 6. Riesgos del refactor y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Imports rotos en `detect_anomalies.py` | Reapuntar 3 imports a `preprocessing` y `models` |
| Cambio de visibilidad (`_normalizar_tabla` → `normalizar_tabla` etc.) | Documentado: dejan de fingir privacidad porque ya tenían consumidor externo |
| `optimize_hyperparams.py` desaparece | Verificado: solo tenía un consumidor (`train_baseline`) con import lazy |
| Constantes duplicadas tras el split | Tras el refactor: `grep` de cada constante para confirmar fichero único |
| Ciclo de imports | `preprocessing.py` y `models.py` quedan como módulos hoja; `data_loading.py`, `cross_validation.py` y `hyperparameter_search.py` solo dependen hacia abajo |

---

## 7. Verificación

No existen tests para `train_baseline.py`. La verificación es manual por igualdad de artefactos.

### 7.1 Smoke test extremo a extremo

1. **Antes del refactor:** con la config actual y solo `run_train_phase = True` (las demás fases en `False`), ejecutar `uv run python main.py`. Esto reusa el `final_dataset.parquet` ya existente. Guardar artefactos como ground truth:
   - `data/artifacts/model_results.csv`
   - `data/artifacts/model_results.json`
   - `data/artifacts/test_predictions.parquet`
   - `data/artifacts/train_test_laps.json`
   - `data/artifacts/cv_results.csv`
   - `data/artifacts/optuna_best_params.json`

2. **Tras cada paso de extracción de módulo** (orden sugerido: `data_loading` → `preprocessing` → `models` → `cross_validation` → `hyperparameter_search` → orquestador):
   - Correr el mismo `main.py`.
   - Comparar artefactos con la ground truth: `model_results.csv` y `train_test_laps.json` byte-idénticos; `optuna_best_params.json` idéntico (TPESampler con seed); `test_predictions.parquet` con `pd.testing.assert_frame_equal(rtol=0)`.

3. **Smoke import:**
   ```bash
   uv run python -c "from src.train.train_baseline import ejecutar_entrenamiento"
   uv run python -c "from src.train.detect_anomalies import calcular_umbral, puntuar_dataset_completo"
   ```

4. **Formato y suite existente:**
   ```bash
   uv run black src/train/
   uv run python -m unittest
   ```

### 7.2 Criterios de "refactor completo"

- ✅ `main.py` corre con la misma config y produce artefactos idénticos.
- ✅ `detect_anomalies.py` corre sin errores tras reapuntar imports.
- ✅ Líneas por módulo dentro del rango: `data_loading` ~150, `preprocessing` ~90, `models` ~90, `cross_validation` ~70, `hyperparameter_search` ~80, `train_baseline` ~140.
- ✅ Ninguna constante duplicada en dos ficheros.
- ✅ `uv run black` no encuentra cambios pendientes.
- ✅ No se ha movido lógica de cleanup/sampling/training/anomalías; solo redistribución física.

---

## 8. Lo que este spec NO hace

Para que quede explícito y no se filtre scope:

- ❌ NO toca `src/config/config.py`.
- ❌ NO arregla el OOM de `feature_selection.py` (documentado en §4.2).
- ❌ NO arregla la lectura completa de parquets en `build_final_dataset.py` (§4.3).
- ❌ NO cambia `tsfel.n_jobs`, `random_forest_n_jobs`, ni ningún parámetro de modelo.
- ❌ NO sube `tsfel.max_features`.
- ❌ NO añade `deterministic=True` a LightGBM.
- ❌ NO cambia el sampling (sigue estratificando solo por `Year`).
- ❌ NO añade reporte de cobertura.
- ❌ NO añade tests unitarios.

Todos esos cambios son legítimos pero corresponden a specs separados, listados en §5.
