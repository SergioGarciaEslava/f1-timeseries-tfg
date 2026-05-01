# Anomaly Detection, SHAP y Dashboard Sobrio - Spec de Diseño

## Contexto

Este proyecto es un TFG en Python para predecir dinámica temporal de telemetría de Fórmula 1 con FastF1 y series temporales a 1 Hz. El target principal sigue siendo `y_delta_d_1s`: distancia recorrida durante el siguiente segundo.

El pipeline actual ya produce:

- dataset final con telemetría, features físicas, rolling features y TSFEL;
- predicciones de modelos sobre test;
- métricas globales por modelo;
- scoring de anomalías por residual;
- resúmenes de anomalías por vuelta, piloto y GP;
- eventos de drift;
- inspección offline con plots estáticos.

Esta spec define la evolución del sistema en tres bloques:

1. mejorar los artefactos de detección de anomalías;
2. añadir explicabilidad local con SHAP;
3. crear un dashboard Streamlit/Plotly sobrio, cálido y defendible para la presentación del TFG.

No sustituye la metodología base del proyecto. La frecuencia sigue siendo 1 Hz, el split sigue siendo por `LapUID`, TSFEL sigue siendo obligatorio y la detección sigue partiendo de errores de predicción sobre `y_delta_d_1s`.

## Problema actual

La detección de anomalías ya existe, pero todavía no está preparada del todo para contar una historia clara en una defensa.

### Lo que ya funciona

`src/train/detect_anomalies.py`:

- calcula un umbral por cuantíl sobre residuos de train;
- puntúa el dataset final por lotes;
- escribe `anomaly_scores.parquet`;
- agrega resultados por vuelta, piloto y GP;
- guarda top muestras anómalas;
- ejecuta detectores de drift con `river`.

`src/train/inspect_anomalies.py`:

- selecciona vueltas anómalas;
- busca vueltas de referencia;
- carga solo vueltas necesarias;
- alinea telemetría por distancia;
- genera plots offline de comparación, delta y circuito.

### Limitaciones

1. `residual` se guarda como valor absoluto.
   - Esto sirve para score, pero no permite explicar dirección del error.
   - Para defender una anomalía hace falta saber si el modelo predijo más o menos distancia de la real.

2. La severidad no está materializada.
   - Solo existe `is_anomaly`.
   - El dashboard necesita distinguir normal, warning y high sin recalcular reglas visuales en la UI.

3. La explicación local no existe.
   - Hay `shap` instalado, pero no hay artefactos SHAP generados.
   - El dashboard no debe calcular SHAP bajo demanda.

4. El dashboard anterior diseñado en `docs/superpowers/specs/2026-04-20-frontend-dashboard-design.md` usa una estética más F1/Timing Tower.
   - La nueva dirección visual debe ser más cálida, sobria y premium.
   - El rojo F1 debe quedar reservado para anomalías, no dominar la interfaz.

5. No existe aún una interfaz Streamlit conectada a los artefactos.
   - El dashboard debe leer datos reales siempre que existan.
   - Los mocks solo se permiten para campos no disponibles todavía, dejando clara la conexión futura.

## Objetivos

### Objetivo funcional

Crear una interfaz web para explicar y visualizar un sistema de detección de anomalías en telemetría F1 mediante machine learning.

La interfaz debe permitir responder estas preguntas:

1. Qué vuelta se está analizando.
2. Dónde aparece la anomalía en el circuito.
3. Qué ocurre en la telemetría durante esa anomalía.
4. Qué modelo la ha detectado.
5. Qué métricas obtiene el modelo.
6. Qué variables explican la detección.
7. Cómo se compara el comportamiento real frente al esperado.

### Objetivo metodológico

Hacer que los artefactos sean trazables y defendibles:

- el score de anomalía debe salir de una regla explícita;
- el umbral debe calcularse sobre train;
- la severidad debe derivarse del umbral;
- SHAP debe calcularse sobre muestras concretas seleccionadas;
- el dashboard debe leer artefactos persistidos, no ejecutar entrenamiento ni scoring completo.

### Objetivo visual

Diseñar una herramienta analítica real, no una plantilla de dashboard.

La estética debe inspirarse en:

- Warp: dark mode cálido, sobrio, casi monocromático;
- Airtable: composición editorial, jerarquía clara, tarjetas bien estructuradas;
- Fórmula 1: contexto funcional, no estética agresiva.

## Fuentes de datos actuales

### Dataset final

Ruta:

```text
data/processed/final_dataset.parquet
```

Columnas relevantes ya confirmadas:

- `Time`
- `SessionTime`
- `Date`
- `Speed`
- `RPM`
- `Throttle`
- `Brake`
- `DRS`
- `nGear`
- `X`
- `Y`
- `Distance`
- `Year`
- `GP`
- `Driver`
- `Team`
- `Stint`
- `Compound`
- `TyreLife`
- `FreshTyre`
- `LapNumber`
- `LapUID`
- `SampleInLap`
- `y_delta_d_1s`
- `Acceleration`
- `AngleChange`
- rolling features
- TSFEL features

Uso previsto:

- reconstruir telemetría de una vuelta seleccionada;
- dibujar circuito real con `X`, `Y`;
- dibujar series por distancia o `SampleInLap`;
- unir telemetría con scores de anomalía;
- preparar muestras concretas para SHAP.

### Scores de anomalía

Ruta:

```text
data/artifacts/anomaly/anomaly_scores.parquet
```

Columnas actuales:

- `Year`
- `GP`
- `Driver`
- `LapUID`
- `LapNumber`
- `SampleInLap`
- `RowIndex`
- `split`
- `y_true`
- `y_hat`
- `residual`
- `anomaly_score`
- `is_anomaly`

Cambios propuestos:

- añadir `prediction_error`;
- conservar `residual` con su semántica actual si ya representa error absoluto;
- añadir `absolute_error` como alias explícito del error absoluto si se quiere evitar ambigüedad;
- añadir `severity`;
- añadir `threshold`;
- añadir `visual_warning_threshold`.

Decisión recomendada:

```text
prediction_error = y_hat - y_true
absolute_error = abs(prediction_error)
anomaly_score = absolute_error
is_anomaly = anomaly_score > threshold
```

Interpretación:

```text
prediction_error > 0 -> el modelo esperaba más distancia de la que realmente recorrió el coche.
prediction_error < 0 -> el coche recorrió más distancia de la esperada por el modelo.
```

Ejemplo:

```text
y_true = 10.8
y_hat = 29.2
prediction_error = 29.2 - 10.8 = +18.4
anomaly_score = 18.4
```

El nombre `residual` debe conservarse como está al principio para no romper código existente. La UI debe usar `prediction_error` para dirección y `anomaly_score` para severidad. Si más adelante se cambia la semántica de `residual`, hay que hacerlo en una migración explícita con README y tests.

### Resumen por vuelta

Ruta:

```text
data/artifacts/anomaly/anomaly_by_lap.parquet
```

Columnas actuales:

- `LapUID`
- `Year`
- `GP`
- `Driver`
- `LapNumber`
- `mean_anomaly_score`
- `max_anomaly_score`
- `anomaly_count`
- `sample_count`

Cambios propuestos:

- añadir `anomaly_rate`;
- añadir `max_severity`;
- añadir `dominant_severity`;
- añadir `first_anomaly_sample`;
- añadir `first_anomaly_distance` si `Distance` está disponible al agregar;
- añadir `top_sample_in_lap`;
- añadir `top_sample_distance`.

No todos son obligatorios para la primera versión. El mínimo útil para el dashboard es `anomaly_rate`, `max_severity` y `top_sample_in_lap`.

### Top muestras anómalas

Ruta:

```text
data/artifacts/anomaly/top_anomalous_samples.parquet
```

Uso previsto:

- seleccionar muestras para SHAP;
- poblar el panel "Selected anomaly";
- permitir navegación rápida entre anomalías.

### Métricas de modelos

Rutas:

```text
data/artifacts/model_results.csv
data/artifacts/model_results.json
data/artifacts/cv_results.csv
data/artifacts/evaluation/model_comparison.csv
```

Columnas confirmadas en `model_results.csv`:

- `MAE`
- `MSE`
- `RMSE`
- `R2`
- `model`

Uso previsto:

- panel de rendimiento del modelo activo;
- selector de modelo si se quiere comparar predicciones;
- texto de defensa: qué modelo se usa para detectar anomalías y por qué.

### Predicciones de test

Ruta:

```text
data/artifacts/test_predictions.parquet
```

Columnas actuales:

- `LapUID`
- `Year`
- `GP`
- `Driver`
- `LapNumber`
- `SampleInLap`
- `y_true`
- `y_pred_LinearRegression`
- `y_pred_DecisionTree`
- `y_pred_RandomForest`
- `y_pred_HistGradientBoostingRegressor`
- `y_pred_XGBoost`
- `y_pred_LightGBM`

Uso previsto:

- comparar real vs predicho en test;
- no usar como fuente principal del circuito completo, porque contiene solo test y no todas las vueltas puntuadas.

### Drift events

Ruta:

```text
data/artifacts/anomaly/drift_events.json
```

Uso previsto:

- contador global de drift;
- marcas contextuales opcionales en timeline;
- evidencia metodológica secundaria.

No debe dominar la UI. La defensa principal debe centrarse en error de predicción, telemetría y explicación local.

## Artefactos nuevos propuestos

### `anomaly_scores.parquet` enriquecido

Columnas nuevas mínimas:

- `prediction_error`
- `absolute_error`
- `severity`
- `threshold`
- `visual_warning_threshold`

Severidad propuesta:

```text
normal: anomaly_score <= visual_warning_threshold
warning: visual_warning_threshold < anomaly_score <= threshold
high: anomaly_score > threshold
```

Regla recomendada:

```text
visual_warning_threshold = threshold * 0.75
```

Esta regla es simple y fácil de explicar, pero debe documentarse como categoría visual derivada. `warning` no representa una clase real etiquetada; solo ayuda a leer el dashboard. Si se quiere más rigor después, puede sustituirse por otro cuantíl de train, por ejemplo p95.

### `thresholds.json` enriquecido

Ruta:

```text
data/artifacts/anomaly/thresholds.json
```

Campos propuestos:

```json
{
  "model_name": "XGBoost",
  "score_type": "absolute_prediction_error",
  "threshold_method": "quantile",
  "threshold_quantile": 0.99,
  "threshold": 8.0,
  "visual_warning_threshold": 6.0,
  "source_split": "train",
  "scored_samples": 400273,
  "scored_years": [2021, 2022, 2023, 2024, 2025]
}
```

### `explainability/shap_local.parquet`

Ruta:

```text
data/artifacts/explainability/shap_local.parquet
```

Granularidad:

Una fila por muestra explicada y feature.

Columnas:

- `LapUID`
- `Year`
- `GP`
- `Driver`
- `LapNumber`
- `SampleInLap`
- `feature`
- `feature_value`
- `shap_value`
- `abs_shap_value`
- `rank`
- `model`

Uso:

- panel de barras horizontales de explicabilidad;
- explicación textual local;
- selección de top features por anomalía.

### `explainability/shap_summary.json`

Ruta:

```text
data/artifacts/explainability/shap_summary.json
```

Campos:

```json
{
  "model_name": "XGBoost",
  "explainer": "TreeExplainer",
  "samples_explained": 50,
  "max_features_per_sample": 8,
  "selection_source": "top_anomalous_samples",
  "created_at": "2026-05-01T00:00:00",
  "notes": "SHAP computed only for top anomaly samples, not for the full dataset."
}
```

### `dashboard/lap_payload.parquet` opcional

No es obligatorio en la primera versión.

Si Streamlit queda lento leyendo `final_dataset.parquet`, se puede generar un artefacto ligero por vueltas inspeccionadas:

```text
data/artifacts/dashboard/lap_samples.parquet
```

Columnas:

- metadata de vuelta;
- telemetría base;
- predicción;
- score;
- severidad;
- coordenadas.

Primera recomendación: no añadir este artefacto hasta medir rendimiento. Streamlit puede leer filtros puntuales con `pyarrow` si se limita bien el conjunto de columnas.

## SHAP

### Alcance

SHAP se usará para explicar muestras anómalas concretas, no para explicar todo el dataset.

Primera versión:

- explicar las top `config.anomaly.top_n` muestras de `top_anomalous_samples.parquet`;
- guardar top 8 features por muestra;
- usar el modelo activo de anomalías, normalmente el mejor por RMSE;
- no ejecutar SHAP desde la UI.

### Modelos soportados

SHAP debe priorizar modelos de árbol:

- `RandomForest`
- `HistGradientBoostingRegressor`
- `XGBoost`
- `LightGBM`
- `DecisionTree`

`LinearRegression` no debe ser prioridad para SHAP local en el dashboard. Si el mejor modelo fuese lineal, se puede mostrar coeficientes o usar un fallback más simple, pero no debe bloquear la primera versión.

### Fase nueva propuesta

Nuevo módulo:

```text
src/train/explain_anomalies.py
```

Responsabilidades:

- cargar `top_anomalous_samples.parquet`;
- cargar columnas necesarias desde `final_dataset.parquet`;
- reconstruir las features con la misma codificación usada en entrenamiento/scoring;
- cargar modelo y scaler;
- calcular SHAP sobre una muestra pequeña;
- guardar artefactos en `data/artifacts/explainability/`.

No debe:

- entrenar modelos;
- recalcular anomalías;
- leer el dataset completo en memoria;
- depender de Streamlit.

### Punto crítico: reconstrucción de features

La parte delicada de SHAP no es llamar a la librería, sino reconstruir exactamente la matriz que vio el modelo.

Hay que preservar:

- columnas usadas en entrenamiento;
- columnas descartadas;
- orden exacto de features;
- one-hot encoding de categóricas;
- scaler aplicado;
- ranking TSFEL usado;
- modelo activo que generó las anomalías.

Sin ese contrato, SHAP puede explicar una matriz con columnas desordenadas o inconsistentes.

Artefactos recomendados:

```text
data/artifacts/models/feature_columns.json
data/artifacts/models/preprocessing_metadata.json
data/artifacts/models/model_metadata.json
```

Campos mínimos de `feature_columns.json`:

```json
{
  "model_name": "XGBoost",
  "feature_columns": ["Speed", "Throttle", "RPM"],
  "categorical_columns": ["GP", "Driver", "Team", "Compound", "FreshTyre"],
  "target_column": "y_delta_d_1s",
  "created_by": "src.train.train_baseline"
}
```

Campos mínimos de `preprocessing_metadata.json`:

```json
{
  "scaler_file": "data/artifacts/models/linear_scaler.joblib",
  "encoding": "pandas_get_dummies_aligned_to_train",
  "drop_columns": ["LapUID", "y_delta_d_1s"],
  "uses_tsfel_ranking": true
}
```

No es obligatorio migrar inmediatamente a un `model_pipeline.joblib`, pero sería la opción más robusta a medio plazo. Para la primera versión basta con persistir `feature_columns.json` y reutilizar las funciones existentes de preprocesado sin duplicar lógica.

### Config propuesta

Añadir a `src/config/config.py`:

```python
@dataclass
class ExplainabilityConfig:
    run_shap: bool = True
    model_name: str = "best"
    top_samples: int = 50
    max_features_per_sample: int = 8
    background_samples: int = 200
    random_state: int = 42
```

Instancia:

```python
explainability = ExplainabilityConfig()
```

Pipeline:

- opción A: SHAP como subfase del entrenamiento después de anomalías;
- opción B: SHAP como fase separada tras `inspect_anomalies`.

Recomendación: fase separada controlada por flag en `PipelineConfig`, por ejemplo `run_explainability_phase`. Es más claro para el TFG y evita que entrenar modelos implique calcular SHAP siempre.

### Texto explicativo generado

La primera versión puede usar una explicación determinista basada en top features:

```text
The anomaly is mainly explained by Speed, Throttle and Brake, indicating a stronger-than-expected deceleration pattern around corner entry.
```

No hace falta generar lenguaje complejo. Debe ser técnico y breve.

La explicación debe evitar afirmar causalidad fuerte. SHAP explica contribución al output del modelo, no prueba física directa.

## Dashboard

### Stack

Framework:

```text
Streamlit
```

Gráficos:

```text
Plotly
```

Estilos:

```text
CSS personalizado inyectado en Streamlit
```

Motivo:

- ya está en `pyproject.toml`;
- no introduce frontend separado;
- permite leer parquet directamente;
- suficiente para defensa de TFG;
- evita perder tiempo con build, bundlers, APIs o React.

Limitación aceptada:

- Streamlit permite una interfaz sobria, limpia y funcional, pero no da el mismo control visual fino que React.
- Para este TFG, la decisión pragmática es priorizar una herramienta defendible y conectada a datos reales.
- El dashboard no debe intentar parecer una web de marketing perfecta; debe parecer una herramienta analítica clara.

### Ruta propuesta

Entrada:

```text
app.py
```

Módulos:

```text
src/dashboard/
├── __init__.py
├── data.py
├── selectors.py
├── charts.py
├── components.py
└── styles.py
```

Responsabilidades:

- `data.py`: carga de artefactos, selección por vuelta, joins ligeros;
- `selectors.py`: selección de año, GP, piloto, vuelta y anomalía;
- `charts.py`: figuras Plotly;
- `components.py`: composición visual Streamlit;
- `styles.py`: CSS y tokens visuales.

### Principio de datos

La UI no calcula metodología pesada.

Permitido:

- filtrar artefactos;
- unir una vuelta seleccionada con sus scores;
- calcular campos de presentación simples;
- formatear valores;
- ordenar rankings.

No permitido:

- entrenar modelos;
- recalcular anomalías completas;
- calcular SHAP completo;
- modificar artefactos;
- cargar `final_dataset.parquet` completo si solo hace falta una vuelta.

## Contratos de datos de componentes

Estos contratos son la frontera entre pipeline y dashboard. Los componentes no deben conocer detalles internos de entrenamiento ni reconstruir datos por su cuenta.

### `CircuitAnomalyMap`

Entrada esperada:

| Columna | Tipo | Obligatoria | Descripción |
|---|---:|---:|---|
| `X` | float | sí | Coordenada longitudinal FastF1. |
| `Y` | float | sí | Coordenada lateral FastF1. |
| `Distance` | float | sí | Distancia acumulada dentro de vuelta. |
| `SampleInLap` | int | sí | Índice temporal a 1 Hz dentro de la vuelta. |
| `severity` | string | sí | `normal`, `warning` o `high`. |
| `anomaly_score` | float | sí | Error absoluto usado como score. |
| `prediction_error` | float | no | Error firmado `y_hat - y_true`. |
| `is_anomaly` | bool | sí | Muestra por encima de threshold. |

Salida visual:

- circuito real;
- segmentos por severidad;
- punto seleccionado;
- tooltip técnico.

### `TelemetryPanel`

Entrada esperada:

| Columna | Tipo | Obligatoria | Descripción |
|---|---:|---:|---|
| `Distance` | float | no | Eje X preferido. |
| `SampleInLap` | int | sí | Eje X fallback. |
| `Speed` | float | sí | Velocidad. |
| `Throttle` | float | sí | Acelerador. |
| `Brake` | bool/int/float | sí | Freno. |
| `RPM` | float | sí | Revoluciones. |
| `y_true` | float | sí | Distancia real siguiente segundo. |
| `y_hat` | float | sí | Distancia esperada por el modelo. |
| `prediction_error` | float | sí | Error firmado `y_hat - y_true`. |
| `anomaly_score` | float | sí | Error absoluto. |
| `severity` | string | sí | Severidad visual. |

### `SelectedAnomalyPanel`

Entrada esperada:

| Campo | Tipo | Obligatorio | Descripción |
|---|---:|---:|---|
| `LapUID` | string | sí | Vuelta seleccionada. |
| `Year` | int | sí | Temporada. |
| `GP` | string | sí | Gran Premio. |
| `Driver` | string | sí | Piloto. |
| `LapNumber` | int | sí | Número de vuelta. |
| `SampleInLap` | int | sí | Muestra seleccionada. |
| `Distance` | float | no | Distancia de la muestra. |
| `y_true` | float | sí | Valor real. |
| `y_hat` | float | sí | Valor predicho. |
| `prediction_error` | float | sí | Error firmado. |
| `anomaly_score` | float | sí | Score absoluto. |
| `threshold` | float | sí | Umbral de anomalía. |
| `visual_warning_threshold` | float | sí | Umbral visual de warning. |
| `severity` | string | sí | Severidad visual. |

### `ExplainabilityPanel`

Entrada esperada desde `shap_local.parquet`:

| Columna | Tipo | Obligatoria | Descripción |
|---|---:|---:|---|
| `LapUID` | string | sí | Vuelta explicada. |
| `SampleInLap` | int | sí | Muestra explicada. |
| `feature` | string | sí | Nombre de variable. |
| `feature_value` | float/string | sí | Valor de la variable en la muestra. |
| `shap_value` | float | sí | Contribución SHAP firmada. |
| `abs_shap_value` | float | sí | Magnitud para ordenar. |
| `rank` | int | sí | Orden local. |
| `model` | string | sí | Modelo explicado. |

### `ModelMetricsPanel`

Entrada esperada:

| Columna/campo | Fuente | Obligatorio | Descripción |
|---|---|---:|---|
| `model` | `model_results.csv` | sí | Modelo. |
| `R2` | `model_results.csv` | sí | Coeficiente de determinación. |
| `RMSE` | `model_results.csv` | sí | Error cuadrático medio raíz. |
| `MAE` | `model_results.csv` | sí | Error absoluto medio. |
| `threshold` | `thresholds.json` | sí | Umbral usado por anomalías. |
| `model_name` | `thresholds.json` | sí | Modelo usado para scoring. |

### Componentes

#### `DashboardLayout`

Responsabilidad:

- aplicar estructura global;
- reservar sidebar, header, panel central, panel derecho, telemetría inferior y timeline.

Props conceptuales:

- `selected_lap`
- `active_model`
- `analysis_status`
- `children`

#### `Header`

Contenido:

- nombre: `F1 Anomaly Intelligence`;
- temporada;
- GP;
- circuito si existe;
- piloto;
- vuelta;
- modelo activo;
- estado de análisis;
- botón discreto `Export report`;
- botón discreto `Compare lap`.

Notas:

- header bajo;
- sin hero;
- sin títulos sobredimensionados;
- nada de rojo salvo estado anómalo.

#### `Sidebar`

Opciones:

- Overview
- Replay
- Anomalies
- Telemetry
- Models
- Explainability
- Export

Primera versión:

- puede funcionar como navegación visual sin cambiar de página;
- el estado activo puede estar fijo en `Overview`.

Estilo:

- ancho compacto;
- línea fina activa;
- iconos pequeños si se usan;
- texto discreto.

#### `CircuitAnomalyMap`

Datos:

- `X`
- `Y`
- `Distance`
- `SampleInLap`
- `anomaly_score`
- `severity`
- `is_anomaly`
- punto actual opcional.

Comportamiento:

- dibujar circuito con línea fina;
- colorear segmentos warning/high;
- mostrar puntos anómalos;
- tooltip con muestra, distancia, `prediction_error`, `anomaly_score` y severidad;
- mantener aspect ratio igual.

Implementación:

- Plotly `Scattergl` o `Scatter`;
- usar segmentos por severidad si Plotly dificulta colorear línea continua;
- fondo transparente;
- ejes ocultos;
- hover template limpio.

No usar:

- imagen PNG como fuente principal;
- glow fuerte;
- circuito dibujado a mano;
- datos ficticios si hay `X`, `Y`.

Fallback:

- si faltan `X`/`Y`, mostrar mensaje sobrio y gráfico por distancia.

#### `SelectedAnomalyPanel`

Datos:

- anomalía seleccionada;
- vuelta seleccionada;
- `Distance`;
- `SampleInLap`;
- `severity`;
- `y_true`;
- `y_hat`;
- `prediction_error`;
- `anomaly_score`;
- `threshold`.

Campos:

- `Anomaly #N`;
- `Sample`;
- `Distance`;
- `Severity`;
- `Actual next-second distance`;
- `Predicted next-second distance`;
- `Prediction error`;
- `Absolute score`;
- `Threshold`.

Nota:

Si `Turn` y `Sector` no existen, no se deben inventar como dato real. Se puede mostrar `Sector estimated` si se deriva por terciles de distancia, pero debe estar etiquetado como estimado.

#### `ModelMetricsPanel`

Datos:

- `model_results.csv`;
- `thresholds.json`;
- `anomaly_summary.json`.

Campos:

- modelo activo;
- `R2`;
- `RMSE`;
- `MAE`;
- número de anomalías;
- severidad media o score medio;
- threshold.

Composición:

- editorial;
- filas y bloques con separadores finos;
- evitar tarjetas cuadradas repetidas.

#### `ExplainabilityPanel`

Datos:

- `shap_local.parquet`;
- muestra seleccionada.

Campos:

- top features locales;
- barras horizontales finas;
- signo de SHAP si se quiere distinguir dirección;
- texto explicativo breve.

Si SHAP no existe:

- mostrar estado vacío técnico:

```text
SHAP artifacts not generated yet. Run the explainability phase to inspect local feature contributions.
```

No mostrar barras mock como si fueran reales.

#### `TelemetryPanel`

Contiene:

- `Speed`;
- `Throttle`;
- `Brake`;
- `RPM`;
- `prediction_error` o `anomaly_score`;
- opcional: `y_true` vs `y_hat`.

Cada canal usa `TelemetryChart`.

#### `TelemetryChart`

Datos:

- eje X: `Distance` preferido;
- fallback: `SampleInLap`;
- línea real;
- línea esperada/referencia si existe;
- zona sombreada de anomalía;
- cursor vertical;
- marcadores de anomalía.

Para primera versión:

- real: telemetría de vuelta seleccionada;
- esperado: para `y_delta_d_1s`, usar `y_hat` frente a `y_true`;
- referencia: opcional, si se reutiliza lógica de `inspect_anomalies.py`.

No bloquear el dashboard por no tener vuelta de referencia integrada. La comparación real vs predicho ya cubre una parte importante de la defensa.

#### `ReplayTimeline`

Primera versión:

- timeline visual estático/interactivo simple;
- barra de progreso por distancia;
- segmentos por severidad;
- marcadores de anomalías;
- selector de muestra si es viable con Streamlit.

No es necesario implementar reproducción real en la primera versión si retrasa lo importante.

Versión posterior:

- play/pause con `st.session_state`;
- avance por muestra;
- sincronización con circuito y telemetría.

#### `MetricBlock`

Bloque pequeño reutilizable para:

- valores numéricos;
- etiqueta;
- delta opcional;
- color semántico controlado.

No debe parecer KPI SaaS genérico.

#### `SeverityBadge`

Estados:

- `normal`;
- `warning`;
- `high`.

Colores:

- normal: mint apagado;
- warning: amarillo sobrio;
- high: rojo sobrio.

Debe incluir texto, no solo color.

## Sistema visual

### Dirección

La UI debe sentirse como una herramienta técnica de análisis, no como una cabina de videojuego.

Palabras guía:

- sobria;
- cálida;
- precisa;
- calmada;
- editorial;
- profesional;
- premium sin ornamentación.

Regla operativa:

- si una decisión visual compite con los datos, eliminarla;
- si un color no comunica estado, quitarlo;
- si un efecto no mejora la lectura, quitarlo.

### Paleta

Tokens propuestos:

```css
:root {
  --bg: #0D0C0B;
  --surface: #151412;
  --surface-2: #1C1A17;
  --surface-3: #24211D;
  --border: rgba(250, 249, 246, 0.10);
  --border-strong: rgba(250, 249, 246, 0.18);
  --text: #FAF9F6;
  --text-muted: #AFAEAC;
  --text-dim: #868584;
  --danger: #B3261E;
  --warning: #D9A441;
  --ok: #A8D8C4;
  --explain: #8E7AB5;
  --cyan-muted: #7FBBC2;
}
```

Uso:

- `--danger`: solo anomalías high, `prediction_error` crítico o marcador seleccionado;
- `--warning`: anomalías warning;
- `--ok`: señal normal o estado correcto;
- `--explain`: SHAP/explicabilidad;
- `--cyan-muted`: uso escaso en líneas de telemetría.

Prohibido:

- neón;
- glow fuerte;
- gradientes llamativos;
- cyberpunk;
- rojo como color estructural dominante;
- azul eléctrico.

### Tipografía

Fuente:

```css
font-family: Inter, Geist, Manrope, system-ui, sans-serif;
```

Escala:

- page title: 28-32px, weight 400/500;
- panel title: 13-14px, uppercase, letter-spacing 1.2-1.4px;
- metric number: 28-40px, weight 400/500;
- body: 14-16px, weight 400;
- caption: 12px.

Notas:

- no usar bold excesivo;
- usar tabular nums para métricas;
- uppercase solo en labels, no en párrafos completos.

### Layout

Pantalla principal:

```text
┌────────────────────────────────────────────────────────────┐
│ Header fino                                                │
├──────┬───────────────────────────────────────┬─────────────┤
│ Side │ Circuit map + anomaly focus           │ Right panel │
│ bar  │                                       │             │
├──────┴───────────────────────────────────────┴─────────────┤
│ Telemetry synchronized panel                                │
├─────────────────────────────────────────────────────────────┤
│ Replay timeline                                             │
└─────────────────────────────────────────────────────────────┘
```

Recomendación de proporciones desktop:

- sidebar: 72-96px;
- header: 56-72px;
- panel central: flexible, mínimo 50%;
- panel derecho: 320-400px;
- telemetría inferior: 280-380px.

Responsive básico:

- desktop: layout completo;
- tablet: panel derecho debajo del circuito;
- mobile: vista apilada, priorizando selector, circuito, anomalía y telemetría.

No hay que optimizar móvil a fondo para defensa, pero no debe romperse ni producir scroll horizontal.

### Superficies

Usar:

- fondos planos;
- bordes finos;
- separadores internos;
- sombras casi inexistentes;
- radio 8px o menos salvo contenedores grandes.

Evitar:

- cards dentro de cards;
- glassmorphism;
- blur decorativo;
- orbes;
- fondos con ruido excesivo.

## Flujo de usuario

### Entrada

Al abrir el dashboard:

1. se cargan artefactos disponibles;
2. se selecciona por defecto la vuelta con mayor `max_anomaly_score`;
3. se selecciona la muestra más anómala de esa vuelta;
4. se muestra circuito, panel de anomalía, métricas y telemetría.

### Selección

El usuario puede filtrar:

- año;
- GP;
- piloto;
- vuelta;
- anomalía dentro de la vuelta.

La selección debe actualizar:

- circuito;
- panel derecho;
- telemetría;
- timeline;
- SHAP si hay artefactos para esa muestra.

### Estados vacíos

Si falta un artefacto:

- no fallar con traceback visible;
- mostrar mensaje sobrio;
- indicar qué fase falta ejecutar.

Ejemplos:

```text
No anomaly scores found. Run the training phase with anomaly detection enabled.
```

```text
No SHAP artifacts found. Run the explainability phase.
```

```text
No telemetry coordinates available for this lap.
```

## Datos reales vs mock

Datos reales obligatorios desde primera versión:

- modelo activo;
- métricas `R2`, `RMSE`, `MAE`;
- vuelta seleccionada;
- `y_true`;
- `y_hat`;
- `prediction_error`;
- `anomaly_score`;
- `is_anomaly`;
- telemetría `Speed`, `Throttle`, `Brake`, `RPM`;
- circuito con `X`, `Y` cuando existan;
- error/score en telemetría.

Datos mock permitidos temporalmente:

- `Turn`;
- nombre de circuito si no está disponible;
- explicación textual enriquecida si SHAP aún no existe;
- replay play/pause funcional avanzado.

Regla:

Todo dato mock debe estar aislado y ser fácil de reemplazar. No debe mezclarse dentro de funciones de carga de datos reales sin etiqueta clara.

Norma adicional:

- todo dato derivado debe estar etiquetado como `derived` o `estimated` cuando no sea una columna observada;
- todo dato simulado debe vivir en un módulo separado, por ejemplo `src/dashboard/mock_data.py`;
- los loaders reales de `src/dashboard/data.py` no deben fabricar valores simulados silenciosamente.

## Mejoras de detección de anomalías

### Error de predicción firmado

Cambio recomendado en `construir_resultados_puntuacion`:

```text
prediction_error = y_hat_score - y_score
absolute_error = abs(prediction_error)
anomaly_score = absolute_error
```

Motivo:

- permite explicar si el coche recorrió menos o más distancia de la esperada;
- ayuda a interpretar frenada, tracción, pérdida de velocidad o comportamiento inesperado;
- da sentido a textos como `Prediction error +18.4 m`.

Interpretación:

```text
prediction_error > 0 -> el modelo esperaba más distancia de la que realmente recorrió el coche.
prediction_error < 0 -> el coche recorrió más distancia de la esperada por el modelo.
```

### Severidad

Añadir función pura:

```text
clasificar_severidad(score, visual_warning_threshold, threshold) -> str
```

Reglas:

- `normal`: score <= visual_warning_threshold;
- `warning`: visual_warning_threshold < score <= threshold;
- `high`: score > threshold.

La severidad es una regla visual derivada. No es una etiqueta real de anomalía ni una clase validada contra ground truth.

Tests:

- score por debajo de warning;
- score igual a warning;
- score entre warning y threshold;
- score igual a threshold;
- score superior a threshold.

### Agregados por vuelta

Actualizar resumen por vuelta para incluir:

- `anomaly_rate`;
- `max_severity`;
- `top_sample_in_lap` si se puede calcular sin memoria excesiva.

Orden recomendado para seleccionar vuelta principal:

1. `max_severity`;
2. `max_anomaly_score`;
3. `mean_anomaly_score`;
4. `LapUID`.

### Drift

Mantener ADWIN como secundario.

No ampliar drift en esta fase salvo que haga falta para la memoria. El dashboard puede mostrar:

- número de eventos;
- detector;
- tabla pequeña opcional.

## Integración con README

Actualizar `README.md` cuando se implemente:

- nueva fase de explicabilidad;
- nuevos artefactos;
- definición de `prediction_error`;
- definición de severidad;
- comando para lanzar dashboard;
- advertencia de que SHAP se calcula solo para top anomalías;
- limitación: sin etiquetas reales de anomalía.

## Limitaciones metodológicas

Estas limitaciones deben aparecer también en la memoria o en la explicación de defensa:

- No existen etiquetas reales de anomalía en el dataset actual.
- Una anomalía significa desviación respecto al comportamiento esperado por el modelo, no prueba directa de fallo físico, incidente o error de pilotaje.
- `anomaly_score` mide magnitud de error de predicción, no gravedad deportiva real.
- La severidad `normal`/`warning`/`high` es una categoría visual derivada del score.
- SHAP explica contribuciones al output del modelo; no demuestra causalidad física directa.
- El mapping de curva o `Turn` no existe en primera versión salvo estimación etiquetada.
- Drift es evidencia secundaria sobre cambios en la distribución de scores, no el núcleo de la detección puntual.

## Testing

### Tests de anomalías

Actualizar `tests/test_detect_anomalies.py`:

- verificar `prediction_error`;
- verificar `absolute_error` si se añade como columna;
- verificar `anomaly_score`;
- verificar `severity`;
- verificar umbral warning;
- verificar columnas nuevas en salida.

### Tests de SHAP

Nuevo test recomendado:

```text
tests/test_explain_anomalies.py
```

Objetivo:

- probar selección de top features a partir de una matriz SHAP pequeña;
- probar formato largo del parquet;
- probar que se limita a `max_features_per_sample`.

No hace falta ejecutar SHAP real pesado en tests unitarios. Se puede probar la transformación de salida con datos sintéticos.

### Tests de dashboard

No bloquear con tests end-to-end.

Primera verificación suficiente:

- import de módulos `src.dashboard.*`;
- funciones de carga devuelven DataFrames esperados con artefactos mínimos temporales;
- charts se crean sin excepción con DataFrames pequeños.

### Verificación manual

Comandos:

```bash
uv run python -m unittest
uv run streamlit run app.py
```

Para la defensa, capturas mínimas:

- pantalla principal;
- circuito con anomalía;
- telemetría con zona anómala;
- panel SHAP;
- métricas del modelo.

## Riesgos

### Riesgo 1: rendimiento leyendo `final_dataset.parquet`

Mitigación:

- cargar solo columnas necesarias;
- filtrar por `LapUID`;
- cachear con `st.cache_data`;
- si sigue lento, crear artefacto ligero `dashboard/lap_samples.parquet`.

### Riesgo 2: SHAP lento

Mitigación:

- calcular solo top N muestras;
- limitar background;
- persistir resultado;
- no calcular en Streamlit.

### Riesgo 3: interpretación excesiva

Mitigación:

- explicar SHAP como contribución al modelo;
- explicar anomalía como discrepancia respecto al modelo, no como fallo físico probado;
- mantener sección de limitaciones.

### Riesgo 4: estética demasiado decorativa

Mitigación:

- paleta cálida casi monocromática;
- rojo solo funcional;
- sin glow;
- sin imágenes decorativas;
- gráficos reales con datos reales.

### Riesgo 5: scope demasiado grande

Mitigación:

- implementar en issues independientes;
- aceptar timeline visual simple en primera versión;
- dejar comparación con vuelta de referencia como mejora si retrasa lo principal.

## Plan incremental por issues

La spec no debe ejecutarse como una única tarea. Hay que partirla en issues pequeños para evitar cambios demasiado amplios.

### Issue 1 - Enriquecer artefactos de anomalías

Objetivo:

```text
Añadir prediction_error, absolute_error/anomaly_score, severity y thresholds enriquecidos.
```

Cambios previstos:

- actualizar `src/train/detect_anomalies.py`;
- añadir `prediction_error = y_hat - y_true`;
- conservar `residual` con semántica actual;
- añadir `visual_warning_threshold`;
- añadir `severity`;
- enriquecer `thresholds.json`;
- actualizar tests de anomalías;
- actualizar README.

Criterio de aceptación:

```text
anomaly_scores.parquet contiene prediction_error, anomaly_score, threshold, visual_warning_threshold y severity.
```

### Issue 2 - Generar SHAP offline

Objetivo:

```text
Crear src/train/explain_anomalies.py y guardar shap_local.parquet + shap_summary.json.
```

Cambios previstos:

- persistir o reutilizar contrato de columnas de modelo;
- cargar top anomalías;
- reconstruir features con el mismo preprocesado;
- calcular SHAP solo para top muestras;
- guardar artefactos de explicabilidad;
- añadir tests unitarios de transformación/formato;
- actualizar README.

Criterio de aceptación:

```text
SHAP se calcula solo para top anomalías, se persiste como artefacto y no se ejecuta desde Streamlit.
```

### Issue 3 - Dashboard base Streamlit/Plotly

Objetivo:

```text
Crear app.py + src/dashboard/* leyendo artefactos reales.
```

Cambios previstos:

- loaders de artefactos;
- selector de vuelta/anomalía;
- circuito Plotly con `X`, `Y`;
- panel de anomalía;
- panel de métricas;
- telemetría por distancia;
- estados vacíos;
- estructura CSS mínima.

Criterio de aceptación:

```text
El dashboard lee artefactos reales y muestra circuito, anomalía seleccionada, métricas y telemetría.
```

### Issue 4 - Pulido visual y documentación

Objetivo:

```text
Cerrar estética warm dark, documentación y evidencia de defensa.
```

Cambios previstos:

- CSS sobrio final;
- responsive básico;
- limpieza de componentes;
- capturas;
- README;
- revisión de estados vacíos;
- verificación manual con Streamlit.

Criterio de aceptación:

```text
La interfaz es cálida, elegante, sin neón, conectada a datos reales y defendible en el TFG.
```

## Alcance por versiones

### Versión 1 - Base defendible

Incluye:

- `prediction_error` firmado;
- severidad;
- artefactos de anomalía enriquecidos;
- SHAP para top anomalías;
- dashboard con circuito, panel derecho, métricas y telemetría;
- CSS sobrio;
- README actualizado;
- tests unitarios de lógica nueva.

No incluye:

- replay animado completo;
- comparación avanzada con vuelta de referencia dentro del dashboard;
- turn mapping real;
- export PDF real.

### Versión 2 - Defensa pulida

Incluye:

- timeline interactivo más usable;
- selección de anomalía desde circuito;
- comparación con vuelta de referencia usando lógica de `inspect_anomalies.py`;
- estado visual de drift;
- botón de exportación simple a HTML/captura si es viable.

### Versión 3 - Extra no prioritario

Incluye:

- mapping real de curvas por circuito;
- explicación narrativa por sector;
- reporte descargable;
- multipágina real;
- métricas avanzadas de calibración.

## Arquitectura recomendada

```text
main.py
  -> extracción
  -> dataset base
  -> selección TSFEL
  -> dataset final
  -> entrenamiento
       -> predicciones
       -> métricas
       -> anomalías
  -> evaluación offline
  -> explicabilidad SHAP
  -> inspección offline

app.py
  -> src/dashboard/data.py
  -> src/dashboard/charts.py
  -> src/dashboard/components.py
  -> src/dashboard/styles.py
```

El dashboard queda fuera del pipeline. Se lanza manualmente y lee artefactos ya generados.

## Decisiones recomendadas

1. Usar Streamlit, no React.
   - Menos infraestructura.
   - Más rápido para defensa.
   - Ya está en dependencias.

2. Calcular SHAP offline.
   - Evita lentitud en UI.
   - Produce artefactos reproducibles.
   - Es más fácil de documentar.

3. Añadir `prediction_error`.
   - Es imprescindible para explicar anomalías con dirección.

4. Mantener `anomaly_score` como absoluto.
   - Es simple y compatible con el umbral actual.

5. No inventar `Turn`.
   - Si se muestra, debe ser mock o estimado.
   - Mejor primera versión: mostrar distancia y sample.

6. Rediseñar sobre estética warm dark.
   - La spec anterior debe considerarse superada para esta parte visual.

## Criterios de aceptación

La tarea se considera correcta cuando:

- existe una fase o módulo de explicabilidad que genera SHAP para top anomalías;
- los scores incluyen `prediction_error`;
- las anomalías tienen severidad explícita;
- el dashboard lee artefactos reales;
- el circuito usa coordenadas reales `X`, `Y`;
- la telemetría se dibuja con gráficos Plotly reales;
- el panel derecho muestra anomalía, modelo y explicación;
- `R2`, `RMSE` y `MAE` se muestran desde artefactos reales;
- SHAP se muestra si los artefactos existen;
- si faltan artefactos, la UI muestra estados vacíos claros;
- la estética es cálida, sobria y sin neón;
- no se usan datos mock como si fueran reales;
- el README documenta los nuevos artefactos y comandos;
- `uv run python -m unittest` pasa.

## Preguntas abiertas

1. ¿El dashboard debe mostrar una sola vuelta por defecto o una tabla/ranking inicial antes de entrar al detalle?

Recomendación: mostrar directamente la vuelta más anómala. Es mejor para defensa.

2. ¿Conviene integrar comparación con vuelta de referencia en la primera versión?

Recomendación: no como requisito inicial. Ya existe offline en `inspect_anomalies.py`, pero integrarlo bien en Streamlit puede ampliar mucho el alcance.

3. ¿Se debe permitir elegir modelo activo para anomalías?

Recomendación: mostrar el modelo usado para generar el artefacto. Comparar modelos puede ir en panel secundario, pero no recalcular anomalías por modelo en UI.

4. ¿Se debe cambiar semántica de la columna `residual`?

Recomendación: añadir `prediction_error` y conservar `residual` como está al principio. Es menos arriesgado y evita romper código existente.

## Siguiente paso

Convertir esta spec en un plan de implementación incremental:

1. anomalías enriquecidas;
2. SHAP offline;
3. dashboard base;
4. pulido visual y documentación.
