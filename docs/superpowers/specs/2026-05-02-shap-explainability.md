# SHAP Explainability - Spec

## Contexto

El TFG exige una capa de explicabilidad. La detección de anomalías ya funciona y, tras la spec de enriquecimiento de artefactos, los scores tendrán dirección y severidad. Falta justificar **qué variables empuja el modelo** para predecir `y_delta_d_1s` y **qué explica una anomalía concreta**.

Esta spec añade una fase de explicabilidad offline basada en SHAP, separada del entrenamiento y separada del dashboard. Genera artefactos persistidos. No se ejecuta SHAP en tiempo de UI.

Prerrequisito: spec `2026-05-02-model-contract-persistence.md`. Sin `feature_columns.json` y sin `reconstruir_matriz_features`, esta spec no se puede ejecutar de forma fiable.

## Alcance

Dos usos complementarios:

1. **SHAP global**: importancia media `mean(|shap|)` por feature sobre una muestra de train. Valida el feature engineering (Speed, Throttle, derivadas físicas, TSFEL) y se muestra en el dashboard como evidencia metodológica.
2. **SHAP local**: explicación por muestra para las top anomalías ya seleccionadas en `top_anomalous_samples.parquet`. Conecta detección con explicación en el panel derecho del dashboard.

Modelo explicado: el `best_model_name` declarado en `model_metadata.json`, **que siempre será de árbol** (`RandomForest`, `HistGradientBoostingRegressor`, `XGBoost`, `LightGBM`, `DecisionTree`).

Explainer: `shap.TreeExplainer`. Es exacto y rápido para árboles, no requiere `KernelExplainer` ni background grande.

## Cambios concretos

### 1. Nueva fase del pipeline

Módulo nuevo:

```text
src/train/explain_model.py
```

Función pública:

```python
def ejecutar_explicabilidad() -> None:
    ...
```

Responsabilidades, en orden:

1. cargar `feature_columns.json` y `model_metadata.json`;
2. cargar el modelo y el scaler;
3. cargar un background de train con `obtener_columnas_entrenamiento` + `cargar_tabla_division` muestreando `config.explainability.background_samples` filas;
4. reconstruir matriz de background con `reconstruir_matriz_features` y aplicar scaler;
5. construir el explainer: `shap.TreeExplainer(model)` (sin background para árboles, salvo que el modelo lo requiera);
6. **SHAP global**: tomar una muestra adicional de train (`config.explainability.global_sample_size`, default 1000), reconstruir matriz, calcular `shap_values`, agregar `mean(|shap|)` y `mean(shap)` por feature, persistir `shap_global.parquet`;
7. **SHAP local**: cargar `top_anomalous_samples.parquet`, limitar a `config.explainability.top_samples`, recuperar las filas crudas correspondientes desde `final_dataset.parquet` por `(LapUID, SampleInLap)`, reconstruir matriz, aplicar scaler, calcular `shap_values`, recortar a `config.explainability.max_features_per_sample` por muestra, persistir `shap_local.parquet`;
8. escribir `shap_summary.json` con metadatos.

Lo que **no hace**:

- entrenar modelos;
- recalcular anomalías;
- modificar artefactos de spec 1 o spec 2;
- cargar `final_dataset.parquet` completo (filtra siempre por `LapUID` o por una lista de `RowIndex` puntuales);
- depender de Streamlit.

### 2. Config

`src/config/config.py`:

```python
@dataclass
class ExplainabilityConfig:
    top_samples: int = 30
    max_features_per_sample: int = 8
    background_samples: int = 200
    global_sample_size: int = 1000
    random_state: int = 42

@dataclass
class PipelineConfig:
    ...
    run_explainability: bool = False
```

Instancia:

```python
explainability = ExplainabilityConfig()
```

`config.pipeline.run_explainability` se chequea en `main.py` y dispara `ejecutar_explicabilidad()` después de `detect_anomalies` y antes (o después, da igual, son independientes) de `inspect_anomalies`. El proyecto no usa variables de entorno para flags: la activación se hace editando `config.pipeline.run_explainability = True` en `src/config/config.py`, igual que el resto de fases (`run_train_phase`, `run_anomaly_detection`, etc.).

Default `False`: SHAP no se ejecuta por defecto. Es una fase pesada y opcional.

### 3. Artefactos nuevos

#### `shap_local.parquet`

Ruta:

```text
data/artifacts/explainability/shap_local.parquet
```

Granularidad: una fila por (muestra explicada, feature seleccionada).

Columnas:

| Columna | Tipo | Descripción |
|---|---|---|
| `LapUID` | string | Vuelta. |
| `Year` | int | Temporada. |
| `GP` | string | Gran Premio. |
| `Driver` | string | Piloto. |
| `LapNumber` | int | Vuelta. |
| `SampleInLap` | int | Muestra. |
| `feature` | string | Nombre de feature post-OHE. |
| `feature_value` | float | Valor **post-scaler** de la feature en la muestra. Es el valor que vio el modelo y al que se asocia el `shap_value`. |
| `raw_feature_value` | float | Valor **pre-scaler** (escala original) cuando es invertible. Para columnas OHE coincide con `feature_value`. Es el valor que se debe mostrar en el dashboard. |
| `shap_value` | float | Contribución firmada de la feature al output. |
| `abs_shap_value` | float | Magnitud, para ordenar. |
| `rank` | int | Orden local (1 = más influyente). |
| `model` | string | Modelo explicado. |

Top `max_features_per_sample` features por muestra, ordenadas por `abs_shap_value`.

Nota técnica: SHAP recibe la matriz post-scaler (que es lo que el modelo ve), por eso `feature_value` queda en escala estandarizada. Para no perder interpretabilidad en defensa, se añade `raw_feature_value` reconstruido invirtiendo el scaler antes de la llamada a SHAP. El dashboard muestra `raw_feature_value`; `feature_value` queda como dato técnico de trazabilidad.

#### `shap_global.parquet`

Ruta:

```text
data/artifacts/explainability/shap_global.parquet
```

Granularidad: una fila por feature.

Columnas:

| Columna | Tipo | Descripción |
|---|---|---|
| `feature` | string | Feature post-OHE. |
| `mean_abs_shap` | float | Importancia media. |
| `mean_shap` | float | Dirección media. |
| `rank` | int | Orden global (1 = más influyente). |
| `model` | string | Modelo explicado. |
| `sample_size` | int | Filas usadas para calcular. |

#### `shap_summary.json`

Ruta:

```text
data/artifacts/explainability/shap_summary.json
```

Estructura:

```json
{
  "status": "ok",
  "model_name": "XGBoost",
  "explainer": "TreeExplainer",
  "samples_explained": 30,
  "max_features_per_sample": 8,
  "background_samples": 200,
  "global_sample_size": 1000,
  "selection_source": "top_anomalous_samples",
  "created_at": "2026-05-02T00:00:00",
  "notes": "SHAP computed only for top anomaly samples and a global train sample, not for the full dataset."
}
```

`status` puede ser `ok` o `skipped`. En `skipped` se rellena `notes` con el motivo.

### 4. Selección de filas crudas para SHAP local

Hoy `top_anomalous_samples.parquet` ya contiene `LapUID`, `SampleInLap`, `RowIndex`. La carga de `final_dataset.parquet` se hace con filtro pyarrow por `LapUID` (lista única) y luego un join interno con `(LapUID, SampleInLap)` para quedarse con las filas exactas. Patrón ya usado en `inspect_anomalies.py`, no se inventa nada nuevo.

### 5. Texto explicativo

No se genera dentro de esta fase. La generación de la explicación textual breve para el dashboard ("dominado por Speed, Throttle y Brake") es derivada de `shap_local.parquet` y vive en `src/dashboard/`. Mantenemos esta fase **solo numérica**.

## Artefactos afectados

| Artefacto | Estado |
|---|---|
| `data/artifacts/explainability/shap_local.parquet` | nuevo |
| `data/artifacts/explainability/shap_global.parquet` | nuevo |
| `data/artifacts/explainability/shap_summary.json` | nuevo |

## Cambios en código

- `src/train/explain_model.py`: nuevo módulo.
- `src/config/config.py`: `ExplainabilityConfig`, flag `run_explainability` en `PipelineConfig`.
- `main.py`: invocación condicional de la fase.
- `tests/test_explain_model.py`: nuevo.

No se toca `train_baseline.py`, `detect_anomalies.py`, ni el resto del pipeline.

## Tests

`tests/test_explain_model.py`:

- selección de top features por muestra:
  - dado un array `shap_values` sintético (5 muestras x 10 features) y `max_features_per_sample=3`, la salida tiene 5*3 filas y `rank` correcto.
  - `abs_shap_value == abs(shap_value)`.
  - `rank` es 1 para la feature de mayor magnitud por muestra.
- formato de `shap_global.parquet`:
  - `mean_abs_shap` calculado correctamente sobre matriz sintética.
  - `rank` ordena de mayor a menor `mean_abs_shap`.

No se ejecuta SHAP real pesado en tests. Se prueba la transformación de salida con datos sintéticos. SHAP solo se invoca de verdad al lanzar el pipeline.

## Verificación manual

Activar la fase editando `src/config/config.py`:

```python
config.pipeline.run_explainability = True
```

Y ejecutar:

```bash
uv run python main.py
```

Comprobaciones:

- existen los tres artefactos en `data/artifacts/explainability/`;
- `shap_local.parquet` tiene `top_samples * max_features_per_sample` filas como máximo;
- `shap_global.parquet` tiene una fila por feature post-OHE;
- `shap_summary.json` tiene `status: "ok"` y los conteos coinciden con la config.

## Criterios de aceptación

- Existe `src/train/explain_model.py` con `ejecutar_explicabilidad()`.
- La fase se activa con un flag explícito y por defecto está apagada.
- Tras ejecutar la fase con un modelo de árbol, existen `shap_local.parquet`, `shap_global.parquet` y `shap_summary.json`.
- Si el mejor modelo no es de árbol, la fase termina limpiamente con `status: "skipped"`.
- SHAP nunca se ejecuta desde Streamlit.
- Los tests unitarios de transformación pasan con `uv run python -m unittest`.
- README documenta:
  - la fase y su flag;
  - el alcance restringido (top anomalías + muestra global);
  - la limitación de que SHAP explica el modelo, no causalidad física.

## Limitaciones que deben aparecer en la memoria

- SHAP explica contribuciones al output del modelo, no causalidad física directa.
- `shap_local` solo cubre las top `top_samples` anomalías, no el dataset completo.
- `shap_global` se calcula sobre una muestra (`global_sample_size`), no sobre todo el dataset, por coste.
- El modelo explicado es siempre el `best_model_name` por RMSE, no necesariamente el más interpretable.

## Fuera de alcance

- SHAP en UI / Streamlit.
- Explainer no-árbol (`KernelExplainer`, `LinearExplainer`).
- Explicación textual generada por LLM o reglas.
- Comparación de SHAP entre modelos.
- SHAP por sector o por curva.
- Persistir SHAP completo del dataset.
