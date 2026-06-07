# Dashboard Base - Spec

## Contexto

Las specs anteriores enriquecen los artefactos de anomalías, persisten el contrato del modelo y generan SHAP offline. Falta una capa de visualización que lea esos artefactos y permita defender el TFG: ver qué vuelta se está analizando, dónde aparece la anomalía en el circuito, qué dice la telemetría, qué métricas tiene el modelo y qué variables explican la detección.

Esta spec define el dashboard **base**: estructura mínima funcional, datos reales, sin pulido visual. La estética warm dark, el responsive y los estados decorativos quedan para la spec siguiente.

Stack:

- Streamlit (ya en `pyproject.toml`).
- Plotly (ya en `pyproject.toml`).
- CSS mínimo inyectado en Streamlit, sin sistema de diseño completo todavía.

El dashboard se ejecuta fuera del pipeline:

```bash
uv run streamlit run app.py
```

## Alcance

Incluye:

- selección de año, GP, piloto, vuelta y anomalía;
- circuito con coordenadas reales `X`, `Y` y markers superpuestos coloreados por severidad (línea base monocroma + puntos warning/high encima); los segmentos coloreados de la línea quedan para V2;
- panel de anomalía seleccionada con valores reales;
- panel de métricas del modelo activo;
- panel de explicabilidad SHAP local (si el artefacto existe);
- telemetría sincronizada (`Speed`, `Throttle`, `Brake`, `RPM`, `prediction_error`);
- estados vacíos sobrios cuando faltan artefactos.

No incluye (queda para spec siguiente o V2):

- replay timeline interactivo;
- comparación con vuelta de referencia;
- estética warm dark final;
- export de informe;
- responsive avanzado;
- multipágina real.

## Estructura de código

```text
app.py
src/dashboard/
├── __init__.py
├── data.py
├── selectors.py
├── charts.py
├── components.py
└── styles.py
```

Responsabilidades:

- `app.py`: entrypoint Streamlit. Configura página, monta layout, no contiene lógica de datos.
- `data.py`: loaders cacheados con `st.cache_data` para artefactos. Funciones puras.
- `selectors.py`: widgets de filtros y propagación del estado seleccionado.
- `charts.py`: figuras Plotly puras, reciben DataFrame y devuelven `Figure`.
- `components.py`: composición Streamlit de los paneles, consumen `charts` y `data`.
- `styles.py`: tokens y CSS mínimo (la versión sobria final entra en spec 5).

Regla: `data.py` no importa Streamlit dentro de funciones puras de transformación. Solo el wrapper de cache puede.

## Loaders en `data.py`

| Función | Devuelve | Fuente |
|---|---|---|
| `cargar_anomaly_scores()` | `pd.DataFrame` | `data/artifacts/anomaly/anomaly_scores.parquet` |
| `cargar_anomaly_by_lap()` | `pd.DataFrame` | `data/artifacts/anomaly/anomaly_by_lap.parquet` |
| `cargar_top_anomalous_samples()` | `pd.DataFrame` | `data/artifacts/anomaly/top_anomalous_samples.parquet` |
| `cargar_thresholds()` | `dict` | `data/artifacts/anomaly/thresholds.json` |
| `cargar_model_metrics()` | `pd.DataFrame` | `data/artifacts/model_results.csv` |
| `cargar_model_metadata()` | `dict` | `data/artifacts/models/model_metadata.json` |
| `cargar_shap_local(lap_uid, sample_in_lap)` | `pd.DataFrame` | `data/artifacts/explainability/shap_local.parquet` filtrado |
| `cargar_shap_global()` | `pd.DataFrame` | `data/artifacts/explainability/shap_global.parquet` |
| `cargar_shap_summary()` | `dict` | `data/artifacts/explainability/shap_summary.json` |
| `cargar_telemetria_vuelta(lap_uid)` | `pd.DataFrame` | `data/processed/final_dataset.parquet` filtrado por `LapUID` con pyarrow |

Reglas de carga:

- Todas devuelven un valor vacío y semánticamente válido (`DataFrame` vacío con columnas conocidas, `None`, o `{}`) si el artefacto no existe. No lanzan excepción.
- `cargar_telemetria_vuelta` usa `pyarrow.dataset` con `filter=pc.field("LapUID") == lap_uid` y selecciona solo las columnas necesarias para circuito y telemetría. **Nunca** lee el parquet completo.
- Cache con `st.cache_data` (TTL infinito; los artefactos no cambian durante la sesión).

Función adicional:

- `unir_telemetria_con_scores(telemetria, scores)` → join por `LapUID` + `SampleInLap` para que la telemetría lleve `prediction_error`, `anomaly_score` y `severity` por fila.

## Selección por defecto

Al abrir el dashboard:

1. cargar `anomaly_by_lap.parquet`;
2. ordenar por `max_severity` (`high` > `warning` > `normal`), luego por `max_anomaly_score` desc;
3. tomar la primera vuelta como `LapUID` por defecto;
4. dentro de esa vuelta, tomar la fila con `anomaly_score` máximo como muestra seleccionada (`top_sample_in_lap` ya viene en el resumen).

Esta selección se sobrescribe en cuanto el usuario interactúa con los selectores.

## Selectores en `selectors.py`

Sidebar con filtros encadenados:

- `Year` (multiselección o single, lo más simple primero: single).
- `GP` (filtrado por año).
- `Driver` (filtrado por GP).
- `LapUID` o `LapNumber` (filtrado por driver).
- `Anomaly index` (selector de muestra dentro de la vuelta, basado en orden por `anomaly_score` desc).

Estado en `st.session_state`. Cualquier selección invalida la siguiente y reasigna a la mejor opción disponible.

Para la primera versión es aceptable que el selector de anomalía sea un `selectbox` con etiquetas tipo `#1 - sample 320 - score 18.4`.

## Paneles (componentes)

Cada panel consume los contratos de datos definidos en la spec original y usa los artefactos enriquecidos por las specs 1-3.

### `Header`

Muestra: año, GP, piloto, vuelta, modelo activo (`best_model_name` de `model_metadata.json`).

Sin botones funcionales en V1 (export, compare). Queda placeholder textual.

### `CircuitAnomalyMap`

Inputs: `cargar_telemetria_vuelta(lap_uid)` unido con scores.

Render Plotly:

- traza base con `Scattergl` modo `lines` usando `X`, `Y`, color tenue.
- traza por severidad `warning`: `Scatter` modo `markers` filtrando `severity == "warning"`.
- traza por severidad `high`: `Scatter` modo `markers` filtrando `severity == "high"`.
- punto seleccionado: marker grande con borde.
- `aspect_mode = "data"`, ejes ocultos, hover con `SampleInLap`, `Distance`, `prediction_error`, `anomaly_score`, `severity`.

Fallback: si la vuelta no tiene `X`/`Y` no nulos, mostrar mensaje sobrio y el gráfico de telemetría sigue funcionando.

### `SelectedAnomalyPanel`

Inputs: una fila de `anomaly_scores.parquet` filtrada por `(LapUID, SampleInLap)`, más `thresholds.json`.

Campos mostrados:

- `Anomaly #N` dentro de la vuelta (calculado por orden de score).
- `Sample`, `Distance` (si existe).
- `Severity` con badge.
- `Actual next-second distance` (`y_true`).
- `Predicted next-second distance` (`y_hat`).
- `Prediction error` (firmado, con signo visible).
- `Absolute score`.
- `Threshold` y `Visual warning threshold`.

No inventar `Turn` ni `Sector`. Si se quiere mostrar sector, etiquetarlo `Sector estimated` por terciles de distancia. Para V1 se omite.

### `ModelMetricsPanel`

Inputs: `cargar_model_metrics()` y `cargar_thresholds()`.

Muestra:

- `best_model_name`;
- `RMSE`, `MAE`, `R2` del modelo activo;
- `threshold` y `warning threshold` con sus cuantiles;
- conteo total de anomalías y `anomaly_rate` global (calculado al vuelo desde `anomaly_scores`).

Tabla pequeña con todos los modelos para contexto, ordenada por RMSE.

### `ExplainabilityPanel`

Inputs: `cargar_shap_local(lap_uid, sample_in_lap)` y `cargar_shap_summary()`.

Casos:

- `shap_summary == {}` o no existe: estado vacío con mensaje
  ```text
  No SHAP artifacts found. Run the explainability phase to inspect local feature contributions.
  ```
- `shap_summary["status"] == "skipped"`: mensaje con el motivo (`The active model is not tree-based; SHAP was skipped.`).
- `shap_local` para esa muestra está vacío: mensaje
  ```text
  No SHAP values stored for this sample. Only the top anomalies are explained.
  ```
- caso normal: `Plotly` barras horizontales con `feature` en eje Y y `shap_value` en eje X. Color por signo. Etiquetas con `feature_value`.

Texto explicativo opcional generado en el panel a partir de las top 3 features:

```text
Mainly explained by Speed, Throttle and Brake.
```

### `TelemetryPanel`

Inputs: `unir_telemetria_con_scores(...)` para la vuelta seleccionada.

Subgráficos verticales sincronizados (`make_subplots` con `shared_xaxes=True`), eje X `Distance` (fallback `SampleInLap`):

- `Speed`
- `Throttle`
- `Brake`
- `RPM`
- `prediction_error` con línea horizontal en 0 y banda sombreada entre `-threshold` y `+threshold`.

Línea adicional opcional `y_true` vs `y_hat` solo en el panel de error si encaja sin saturar.

Cursor vertical en la `Distance` o `SampleInLap` de la muestra seleccionada.

## Estados vacíos

Cuando un artefacto falta, mostrar un mensaje de una línea con qué fase ejecutar. Ejemplos:

- `No anomaly scores found. Run the training phase with anomaly detection enabled.`
- `No SHAP artifacts found. Run the explainability phase.`
- `No telemetry coordinates available for this lap.`

Nunca traceback visible, nunca placeholder mock que parezca real.

## Mocks permitidos en V1

Solo lo que la spec original ya autoriza:

- circuito real (no mock).
- nombre de circuito si no se puede derivar (placeholder textual etiquetado).
- `Turn` y `Sector` quedan fuera por completo en V1.
- explicación textual mínima generada por reglas a partir de SHAP, no LLM.

Aislar cualquier mock en `src/dashboard/mock_data.py` con `# MOCK` explícito. `data.py` no fabrica valores.

## CSS / Estilos

`styles.py` en V1 contiene:

- import de `Inter` o fallback a sistema;
- corrección de paddings de Streamlit para que el layout no quede colgado al borde;
- ocultar el footer de Streamlit y la barra superior `Made with Streamlit` con CSS estándar;
- tokens de severidad como variables CSS (`--severity-high`, `--severity-warning`, `--severity-ok`).

No se aplica el sistema visual sobrio completo en V1. Eso entra en spec 5.

## Caching y rendimiento

- `cargar_anomaly_scores`, `cargar_anomaly_by_lap`, `cargar_top_anomalous_samples`, `cargar_model_metrics`, `cargar_shap_global` cacheados con `st.cache_data` sin TTL.
- `cargar_telemetria_vuelta(lap_uid)` cacheado por argumento. Lectura selectiva con pyarrow.
- Si los tiempos de carga son aceptables (<2s por vuelta), no se genera `lap_samples.parquet`. Si exceden, se genera en spec 5 como artefacto secundario.

## Tests

`tests/test_dashboard_data.py`:

- import de `src.dashboard.data` no rompe;
- cada loader devuelve un valor vacío y válido cuando el artefacto no existe (no lanza);
- `unir_telemetria_con_scores` con DataFrames sintéticos pequeños hace el join correcto en `(LapUID, SampleInLap)` y no duplica filas.

`tests/test_dashboard_charts.py`:

- `circuit_chart`, `telemetry_chart`, `shap_chart` se construyen sin excepción con DataFrames sintéticos pequeños y devuelven `plotly.graph_objects.Figure`.

No se hacen tests end-to-end de Streamlit.

## Verificación manual

```bash
uv run streamlit run app.py
```

Comprobaciones:

- el dashboard arranca sin error con artefactos disponibles;
- la vuelta seleccionada por defecto es la de mayor severidad;
- circuito, telemetría, panel de anomalía y métricas muestran datos reales;
- si se borra `shap_local.parquet`, el panel de explicabilidad cae a estado vacío sin romper el resto;
- si se borra `anomaly_scores.parquet`, el dashboard muestra el mensaje correspondiente y no arranca con datos inventados.

## Criterios de aceptación

- Existe `app.py` y `src/dashboard/` con los módulos descritos.
- El dashboard arranca con `uv run streamlit run app.py`.
- Lee artefactos reales generados por las specs 1-3.
- Selecciona por defecto la vuelta más anómala.
- El circuito se dibuja con `X`, `Y` reales.
- El panel de anomalía muestra `prediction_error` firmado y `severity`.
- Las métricas del modelo se leen de `model_results.csv` y `thresholds.json`.
- SHAP se muestra cuando existe; si no, estado vacío explícito.
- La telemetría se dibuja para la vuelta seleccionada con datos reales.
- Sin tracebacks visibles ante artefactos faltantes.
- `uv run python -m unittest` pasa.

## Fuera de alcance

- Estética warm dark final, paleta y tipografía completa (spec 5).
- Replay timeline interactivo.
- Comparación con vuelta de referencia.
- Botones `Export report` / `Compare lap`.
- Multipágina real (Sidebar puede quedar como navegación visual sin cambiar página).
- Responsive avanzado.
- Mapping real de `Turn` por circuito.
