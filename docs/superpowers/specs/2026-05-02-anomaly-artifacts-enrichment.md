# Anomaly Artifacts Enrichment - Spec

## Contexto

La detección de anomalías ya funciona en `src/train/detect_anomalies.py`: calcula umbral por cuantíl sobre residuos de train, puntúa el dataset y persiste `anomaly_scores.parquet`, `anomaly_by_lap.parquet`, `top_anomalous_samples.parquet` y `thresholds.json`.

Los artefactos actuales tienen dos limitaciones que bloquean la fase de explicabilidad y el dashboard posterior:

1. `residual` y `anomaly_score` son ambos el error absoluto. No hay forma de saber la dirección del error: si el modelo predijo más o menos distancia de la real.
2. Solo existe `is_anomaly` booleano. No hay severidad explícita (`normal` / `warning` / `high`) que el dashboard pueda leer sin recalcular reglas.

Esta spec enriquece los artefactos de anomalías con información necesaria para defender el TFG sin tocar la metodología.

## Cambios concretos

### 1. Error firmado en `construir_resultados_puntuacion`

`src/train/detect_anomalies.py:327`.

Ahora mismo:

```python
score_values = np.abs(y_score.to_numpy() - y_hat_score)
results["residual"] = score_values
results["anomaly_score"] = score_values
```

Cambio:

```python
prediction_error = y_hat_score - y_score.to_numpy()
absolute_error = np.abs(prediction_error)
results["prediction_error"] = prediction_error
results["absolute_error"] = absolute_error
results["residual"] = absolute_error  # se conserva por compatibilidad
results["anomaly_score"] = absolute_error
```

Interpretación documentada en el código y en README:

- `prediction_error > 0` → el modelo esperaba más distancia de la realmente recorrida.
- `prediction_error < 0` → el coche recorrió más distancia de la esperada.

### 2. Severidad

Función pura nueva en `src/train/detect_anomalies.py`:

```python
def clasificar_severidad(
    score: np.ndarray,
    visual_warning_threshold: float,
    threshold: float,
) -> np.ndarray:
    ...
```

Reglas:

- `normal`: `score <= visual_warning_threshold`
- `warning`: `visual_warning_threshold < score <= threshold`
- `high`: `score > threshold`

`severity` se añade como columna al DataFrame que devuelve `construir_resultados_puntuacion`.

### 3. Umbral de warning

`visual_warning_threshold` se calcula a partir del cuantíl p95 de los scores de train, en paralelo al `threshold` p99 ya existente.

Decisión: usar p95 en lugar de la regla `threshold * 0.75` mencionada en la spec grande, porque queda anclado al mismo método (cuantíl sobre train) y es defendible metodológicamente.

Cambios en `calcular_umbral` o función nueva `calcular_umbrales` que devuelva tupla `(visual_warning_threshold, threshold)`.

### 4. Columnas extra en `anomaly_scores.parquet`

Por fila, además de las actuales:

- `prediction_error: float`
- `absolute_error: float`
- `severity: str`
- `threshold: float` (constante por fila, reproducible sin leer JSON)
- `visual_warning_threshold: float` (constante por fila)

### 5. Resumen por vuelta enriquecido

`anomaly_by_lap.parquet` (`_ResumenPuntuacionAnomalias`, `src/train/detect_anomalies.py:153`).

Ya existe: `mean_anomaly_score`, `max_anomaly_score`, `anomaly_count`, `sample_count`, `anomaly_rate`.

Añadir:

- `max_severity: str` — máxima severidad observada en la vuelta (`high` > `warning` > `normal`).
- `top_sample_in_lap: int` — `SampleInLap` de la fila con mayor `anomaly_score` dentro de la vuelta.

No se añaden `dominant_severity`, `first_anomaly_sample`, `first_anomaly_distance` ni `top_sample_distance` en esta versión. Se deja para una iteración posterior si el dashboard los necesita.

### 6. `thresholds.json` enriquecido

Estructura nueva:

```json
{
  "model_name": "<modelo activo>",
  "score_type": "absolute_prediction_error",
  "threshold_method": "quantile",
  "threshold_quantile": 0.99,
  "warning_quantile": 0.95,
  "threshold": <float>,
  "visual_warning_threshold": <float>,
  "source_split": "train",
  "scored_samples": <int>,
  "scored_years": [<int>, ...]
}
```

`scored_samples` y `scored_years` se **acumulan durante el scoring incremental** (lote a lote, dentro de `puntuar_dataset_completo`), no se calculan recargando `anomaly_scores.parquet` al final. El resumen `_ResumenPuntuacionAnomalias` ya mantiene contadores; basta con extenderlo con un set de años visto y un contador total para no añadir presión de memoria.

## Artefactos afectados

| Artefacto | Estado |
|---|---|
| `data/artifacts/anomaly/anomaly_scores.parquet` | columnas nuevas |
| `data/artifacts/anomaly/anomaly_by_lap.parquet` | columnas nuevas |
| `data/artifacts/anomaly/top_anomalous_samples.parquet` | hereda columnas de scores |
| `data/artifacts/anomaly/thresholds.json` | estructura ampliada |
| `data/artifacts/anomaly/anomaly_summary.json` | sin cambios |
| `data/artifacts/anomaly/drift_events.json` | sin cambios |

`residual` se mantiene por compatibilidad. La migración semántica de `residual` queda explícitamente fuera de esta spec.

## Config

`src/config/config.py`, `AnomalyConfig`:

- añadir `warning_quantile: float = 0.95`.

No se cambian `threshold_method` ni `threshold_quantile`.

## Tests

`tests/test_detect_anomalies.py`:

- `clasificar_severidad`:
  - score por debajo de warning → `normal`
  - score igual a warning → `normal`
  - score entre warning y threshold → `warning`
  - score igual a threshold → `warning`
  - score por encima de threshold → `high`
- `construir_resultados_puntuacion`:
  - `prediction_error` conserva signo (`y_hat - y_true`).
  - `absolute_error == |prediction_error|`.
  - `anomaly_score == absolute_error`.
  - `severity` toma los tres valores esperados según un threshold de prueba.
  - columnas presentes: `prediction_error`, `absolute_error`, `severity`, `threshold`, `visual_warning_threshold`.
- agregación por vuelta:
  - `max_severity` devuelve la severidad máxima de un grupo construido a mano.
  - `top_sample_in_lap` apunta al `SampleInLap` con mayor `anomaly_score`.

Tests con DataFrames sintéticos pequeños. No hace falta ejecutar el pipeline completo.

## Criterios de aceptación

- `anomaly_scores.parquet` contiene `prediction_error`, `absolute_error`, `severity`, `threshold`, `visual_warning_threshold`.
- `anomaly_by_lap.parquet` contiene `max_severity` y `top_sample_in_lap`.
- `thresholds.json` incluye `visual_warning_threshold`, `warning_quantile` y `score_type`.
- `clasificar_severidad` está cubierta por tests unitarios deterministas.
- `uv run python -m unittest` pasa.
- README documenta:
  - definición de `prediction_error` y su interpretación de signo;
  - definición de severidad como categoría visual derivada;
  - nuevas columnas en los artefactos.

## Fuera de alcance

- Migrar la semántica de `residual` (queda como error absoluto).
- SHAP / explicabilidad.
- Dashboard.
- Comparación con vuelta de referencia.
- Cambios en detectores de drift.
