# Notas de sesión — 2026-05-02

Resumen de la sesión de diseño en la que se partió la spec grande de anomalías + SHAP + dashboard en cinco specs pequeñas, más una de benchmark previo. Pensado para revisar antes de empezar a implementar y entender el porqué de cada decisión.

No es una transcripción. Es una guía de estudio que acompaña a las specs en `docs/superpowers/specs/`.

## Qué problema resolvíamos

La spec original `2026-05-01-anomaly-shap-dashboard-design.md` era buena pero demasiado grande para ejecutarla de una vez. Tres bloques mezclados:

1. enriquecer artefactos de detección de anomalías,
2. añadir explicabilidad con SHAP,
3. construir un dashboard Streamlit.

Decidimos partirla para reducir riesgo, hacer commits acotados y permitir parar tras cualquier paso con algo defendible en TFG.

## Las cinco specs (más una de benchmark)

| Orden | Spec | Para qué sirve |
|---|---|---|
| 1 | `anomaly-artifacts-enrichment` | Añade `prediction_error` firmado, `severity` y umbral de warning. Sin esto, el dashboard no tiene de qué hablar. |
| 2 | `model-contract-persistence` | Persiste el contrato de features que vio el modelo (`feature_columns.json`, `model_metadata.json`). Es el prerrequisito para que SHAP no explique "una matriz fantasma". |
| 3 | `shap-explainability` | Fase nueva `src/train/explain_model.py`, ejecutada offline. Genera SHAP global + local sobre top anomalías. |
| 3.5 | `dashboard-io-benchmark` | Antes de tocar el dashboard, mide cuánto tarda leer una vuelta del `final_dataset.parquet`. Si es lento, hay que precomputar un artefacto ligero. |
| 4 | `dashboard-base` | Streamlit + Plotly leyendo artefactos reales. Sin pulido visual. |
| 5 | `dashboard-polish` | Estética warm dark, README, capturas para la memoria. |

## Decisiones clave y por qué

### 1. SHAP **fuera de la UI**, calculado offline

La preocupación era razonable: ¿es realmente tan lento? La respuesta honesta:

- Para una sola muestra, `TreeExplainer` tarda ~50 ms. **Velocidad no es la razón principal.**
- El motivo real es **reproducibilidad y trazabilidad**. Un valor SHAP en parquet es un dato fijo, citable en la memoria. Calculado en runtime, depende del background que toques.
- El segundo motivo es **complejidad**: para SHAP en UI hay que cargar modelo + scaler + reconstruir la matriz post-OHE en el flujo reactivo de Streamlit. Hacerlo offline en una fase con tests es controlable; hacerlo en runtime es donde la gente se pega tiros en el pie.

### 2. SHAP **global + local**, no solo local

La spec original solo planteaba SHAP local (sobre top anomalías). Añadimos global porque:

- Cuando un tribunal pide "SHAP", normalmente espera ver un **summary plot** (importancia media por feature), no solo explicaciones locales.
- Valida que el feature engineering tiene sentido (Speed, Throttle, derivadas físicas deben dominar, no features raras).
- Cuesta una llamada extra a `TreeExplainer` sobre 1000 filas. Casi gratis si ya calculas el local.

### 3. Severidad: `normal` / `warning` / `high` por **cuantíl**, no por regla mágica

La spec grande proponía `visual_warning_threshold = threshold * 0.75`. Lo cambiamos a **p95 de train**, paralelo al p99 que ya se usa para `threshold`. Razón:

- Mantiene el mismo método (cuantíl sobre train), solo cambia el cuantíl.
- Es más defendible metodológicamente: "p95 es el umbral para considerar una predicción rara pero no anómala".
- `threshold * 0.75` es arbitrario; p95 es estadístico.

Importante: la severidad se documenta como **categoría visual derivada**, no como clase real etiquetada. No tenemos ground truth de anomalías.

### 4. Conservar `residual` como está

`residual` hoy es valor absoluto. Cambiar su semántica rompería código existente. La decisión fue:

- añadir `prediction_error` firmado (`y_hat - y_true`);
- añadir `absolute_error` (alias explícito);
- mantener `residual = absolute_error` por compatibilidad;
- documentar que el dashboard usa `prediction_error` para dirección y `anomaly_score` para magnitud.

Si en el futuro se quiere migrar `residual`, será una spec aparte con README y tests.

### 5. Persistir el contrato del modelo antes de hacer SHAP

Esta es la parte que más fácil se subestima. Para que SHAP funcione, hay que reconstruir **exactamente** la matriz que vio el modelo:

- mismas columnas pre-OHE (`training_columns`),
- mismo orden post-OHE (`encoded_feature_order`),
- mismas categorías OHE (`categorical_categories`),
- mismo scaler.

Hoy todo eso vive **solo en memoria** durante `train_baseline.ejecutar_entrenamiento`. En cuanto SHAP corra como fase aparte, ese conocimiento se pierde.

Spec 2 lo persiste como artefactos JSON. **Crucial: el test de equivalencia** (predict reconstruido vs `test_predictions.parquet` con `np.allclose`) es la garantía de que SHAP no explica una matriz distinta a la que predijo el modelo.

Detalle técnico: `codificar_categoricas` hace **unión de categorías train + test**, no solo train. Persistimos esa unión, no las categorías de train solas.

### 6. `linear_scaler.joblib` se aplica a **todos** los modelos

El nombre del fichero es engañoso. Mirando `train_baseline.py:174-176, 199`, el scaler se aplica a `x_train_sc = scaler.fit_transform(x_train)` y luego ese `x_train_sc` lo recibe **cada modelo** del bucle, incluidos los árboles. No se renombra para no romper código; se documenta en `model_metadata.json` con `scaler_applied_to: "all_models"`.

### 7. Dashboard en Streamlit, no React

Decisión pragmática:

- Streamlit ya está en `pyproject.toml`.
- No introduce frontend separado, build, bundlers ni APIs.
- Permite leer parquet directamente.
- Suficiente para defensa de TFG.

Limitación honesta: Streamlit no da el control visual fino de React. La estética warm dark + Plotly es lo más cerca que vamos a quedar de "herramienta analítica premium" sin perder semanas.

### 8. Antes del dashboard: medir I/O

La preocupación de "que no sea media hora cargar una anomalía" se responde con un benchmark, no con fe. El cuello de botella probable es leer una vuelta concreta del `final_dataset.parquet` con `pyarrow.dataset` filtrando por `LapUID`.

- Si el parquet tiene row groups que permiten poda → rápido (≤ 300 ms).
- Si no → puede ser segundos por click. Mata interactividad.

Mitigaciones ya pensadas si el benchmark sale rojo:

1. Generar `lap_samples.parquet` ligero con solo columnas del dashboard.
2. Sortear `final_dataset.parquet` por `LapUID` en `build_dataset.py`.
3. Particionar por `Year` o `Year/GP`.

La spec `dashboard-io-benchmark` mide y decide. **No se implementa el dashboard hasta tener números.**

## Cosas que se quedaron explícitamente fuera

- Replay timeline interactivo con play/pause.
- Comparación con vuelta de referencia dentro del dashboard (existe offline en `inspect_anomalies.py`).
- Mapping real de curvas (`Turn`) por circuito.
- Export PDF / informe descargable.
- Multipágina real.
- SHAP en runtime / `KernelExplainer` / `LinearExplainer`.
- Optimización pixel-perfect de móvil.
- Migración de `residual` a semántica firmada.
- Renombrado de `linear_scaler.joblib`.

Si alguna se vuelve crítica, será una spec nueva.

## Conceptos a entender antes de implementar

Lista corta para repasar mañana:

1. **Qué es `LapUID`** y por qué el split es por vuelta completa, no por fila.
2. **Cómo se calcula hoy un anomaly_score** y qué es el threshold por cuantíl.
3. **Diferencia entre `residual`, `prediction_error` y `absolute_error`** (lo introduce la spec 1).
4. **Qué hace `pd.get_dummies` con `Index.union`** en `codificar_categoricas` y por qué importa para SHAP.
5. **Qué es un `TreeExplainer` de SHAP** y por qué es exacto y rápido para árboles.
6. **Diferencia entre SHAP global y SHAP local**, y qué cuenta cada uno en la defensa.
7. **Cómo `pyarrow.dataset` aplica filtros** y por qué la organización del parquet importa.
8. **Cómo `st.cache_data` evita recargas en Streamlit** y cuándo no salva (primera carga, parámetro nuevo).

## Orden recomendado de lectura mañana

1. `anomaly-artifacts-enrichment` — la más simple. Te ancla en el vocabulario.
2. `model-contract-persistence` — la base conceptual de SHAP.
3. `shap-explainability` — ahora cobra sentido todo lo anterior.
4. `dashboard-io-benchmark` — entiendes el riesgo antes de mirar el dashboard.
5. `dashboard-base` — capa de presentación con datos reales.
6. `dashboard-polish` — pulido, README, capturas.

Tiempo estimado: 30-45 minutos de lectura comprensiva.

## Cómo seguir mañana

Cuando vuelvas, opciones:

- **Repasar conmigo spec por spec, sección por sección**, respondiendo dudas concretas. Tú marcas el ritmo.
- **Implementar tú la spec 1** (es la más pequeña y autocontenida) y que yo solo revise / sugiera, no que escriba.
- **Empezar por el benchmark de I/O** sin tocar el dashboard, para tener la decisión técnica más importante resuelta antes.

Mi recomendación: leer las specs primero, hacer el benchmark de I/O después, y luego decidir si implementas tú o delegas la spec 1. Lo importante es que **entiendas** lo que se hace, no el orden.

## Recordatorios

- Las specs viven en `docs/superpowers/specs/2026-05-02-*.md`.
- La spec original (referencia) sigue en `2026-05-01-anomaly-shap-dashboard-design.md`. No la borres; sirve para ver el panorama completo.
- Si alguna decisión cambia mañana, edita la spec correspondiente, no la borres. Es un documento vivo.
- En Claude Code, `/resume` te permite volver a esta sesión literal con todo el historial si quieres revisar la conversación palabra por palabra. Este documento es el resumen; la sesión es la fuente.
