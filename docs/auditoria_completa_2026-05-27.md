# Auditoría completa del pipeline F1-TFG

Fecha: 2026-05-27

---

## 0. VERIFICACIÓN CONTRA EL CÓDIGO (2026-05-29)

Cada afirmación se revisó contra el código real. Resultado:

### Falsos positivos (NO actuar)

- **CRÍTICA — "Rotación de Procrustes transpuesta" (`inspect_anomalies.py:880-881`, `942-943`)**:
  **FALSO POSITIVO**. El código resuelve `min ‖A − B·R‖` con `M = Bᵀ·A`, `R = U·Vᵀ` y aplica
  `B·R`, que es la solución óptima correcta del problema de Procrustes ortogonal para esa
  formulación. El fix propuesto (`vt.T @ u.T = V·Uᵀ`) produce `R⁻¹`, la rotación inversa, y
  **rompería** el alineamiento que hoy funciona. Lo único defendible sería añadir corrección de
  determinante para evitar reflexiones, pero eso no es lo que afirma el hallazgo. No se toca.

- **MEDIA — "Copia innecesaria de `train_data`" (`train_baseline.py:261`)**:
  **FALSO POSITIVO por razonamiento erróneo**. El `.copy()` no existe por
  `construir_contrato_features`, sino para sobrevivir a `preparar_variables()` (línea 278), que
  muta `train_data` in-place vía `codificar_categoricas`. El contrato se construye con
  `raw_train_data` DESPUÉS de esa mutación. Quitar el `.copy()` corrompería el contrato. No se toca.

### Hallazgos metodológicos (decisión, no bug)

- **MEDIA — Split aleatorio (`data_loading.py`) y GroupKFold (`cross_validation.py`)**: no son
  errores. El proyecto usa split por `LapUID` a propósito. El split/CV temporal es una opción
  legítima a discutir y documentar para la defensa, no una corrección que aplicar a ciegas.

### Validados y corregidos (2026-05-29)

- CRÍTICA #2 (tests `anomaly_rate`), CRÍTICA #3 (TreeExplainer sin guard de tipo de modelo),
  ALTA feature selection MI/mediana sobre datos pre-split, ALTA defaults permisivos en
  `es_vuelta_limpia`, ALTA alineamiento posicional SHAP, ALTA carga O(N) del parquet SHAP.
  Confirmados en código e implementados. **El fix de feature selection cambia qué features se
  seleccionan: requiere re-ejecutar el pipeline (fase 3 en adelante) para regenerar artefactos.**

---

## 1. FUGAS DE DATOS (DATA LEAKAGE)

### ALTA — Feature selection (MI) usa datos del test set

- **Archivo**: `src/data/feature_selection.py:256-275`
- **Problema**: La fase 3 selecciona features TSFEL calculando `mutual_info_regression` sobre una muestra aleatoria de 500 vueltas del `base_dataset.parquet` completo. El split train/test ocurre después (fase 5), así que ~20% de esas 500 vueltas (~100) acabarán en el test set.
- **Impacto**: Las features seleccionadas están optimizadas usando información mutua calculada parcialmente con datos de test. Métricas de test infladas.
- **Fix**: Hacer el split train/test ANTES de la fase 3, y ejecutar la selección solo sobre vueltas de train. Reordenar pipeline: `extract → build_base → split → feature_selection(solo train) → build_final → train`.

### ALTA — Imputación con mediana global en selección de features

- **Archivo**: `src/data/feature_selection.py:138-140`
- **Problema**: `features.fillna(features.median(numeric_only=True))` calcula la mediana sobre las 500 vueltas de la muestra, que incluye vueltas del futuro test set.
- **Impacto**: La imputación afecta a qué features pasan los filtros de calidad y cómo se calcula la correlación.
- **Fix**: Calcular la mediana solo sobre vueltas de train.

### MEDIA — Split train/test aleatorio sin respeto temporal

- **Archivo**: `src/train/data_loading.py:90-95`
- **Problema**: `train_test_split(lap_ids, shuffle=True, random_state=42)` mezcla vueltas de todos los años. Vueltas de 2025 pueden quedar en train y de 2021 en test.
- **Impacto**: El modelo se entrena con datos cronológicamente posteriores a los que debe predecir. En producción esto es imposible.
- **Fix**: Split cronológico: train con años anteriores, test con años posteriores. O al menos ordenar por fecha y hacer split temporal.

### MEDIA — GroupKFold CV sin respeto temporal

- **Archivo**: `src/train/cross_validation.py:43-47`
- **Problema**: `GroupKFold(n_splits=n_splits)` asigna vueltas a folds aleatoriamente (respeta LapUID pero no cronología).
- **Impacto**: Métricas de CV optimistas porque cada fold se entrena parcialmente con datos futuros.
- **Fix**: `TimeSeriesSplit` o `GroupKFold` ordenado cronológicamente donde los folds de validación siempre sean posteriores a los de train.

### BAJA — OHE usa categorías de test para codificar train

- **Archivo**: `src/train/preprocessing.py:54`
- **Problema**: `cats = pd.Index(train_vals.unique()).union(pd.Index(test_vals.unique()))` crea categorías OHE que incluyen valores que solo existen en test.
- **Fix**: Usar solo categorías de train: `cats = pd.Index(train_vals.unique())`.

### BAJA — Interpolación bidireccional en X, Y

- **Archivo**: `src/data/extraction.py:133-139`
- **Problema**: `interpolate(limit_direction="both")` rellena NaN en X/Y usando valores futuros (backward interpolation).
- **Fix**: `limit_direction="forward"`.

### BAJA — bfill en canales discretos

- **Archivo**: `src/data/extraction.py:64-70`
- **Problema**: `_normalizar_canal_entero` aplica `.bfill()` a Brake, DRS y nGear.
- **Fix**: Eliminar `.bfill()` o sustituirlo por `.fillna(0)` tras el `ffill()`.

### Lo que está bien hecho (fugas)

- **Escalado**: `StandardScaler` se fittea en train y transforma en test (y en cada fold de CV/Optuna).
- **Target**: `y_delta_d_1s` usa `shift(-1)` y se dropean las filas sin target.
- **Split por LapUID**: `train_test_split` opera sobre LapUIDs únicos, no sobre filas.
- **Umbral de anomalías**: Se calcula sobre residuos de train.
- **Optuna**: Solo usa un subset de train.
- **Rolling windows**: `rolling()` de pandas mira hacia atrás por defecto.
- **TSFEL window alignment**: Se alinea al final de la ventana.

---

## 2. ERRORES Y BUGS

### CRÍTICA — Rotación de Procrustes transpuesta  ⚠️ FALSO POSITIVO (ver §0)

- **Archivo**: `src/train/inspect_anomalies.py:880-881` y `942`
- **Problema**: La solución estándar de Procrustes ortogonal para `min ||A - B R||` es `R = V @ U.T`. El código calcula `U @ V.T`, que es la rotación inversa. El trazado de referencia se alinea en la dirección equivocada.
- **Fix**: `rotation_matrix = vt_matrix.T @ u_matrix.T` (equivalente a `V @ U.T`).

### CRÍTICA — Tests de referencia rotos: falta columna `anomaly_rate`

- **Archivo**: `tests/test_inspect_anomalies_reference.py:14`
- **Problema**: El helper `_make_lap_scores` no incluye `anomaly_rate`, pero `buscar_vuelta_referencia` filtra por esa columna. Todos los tests de `TestReferenceLapSelection` lanzarían `KeyError`.
- **Fix**: Añadir `"anomaly_rate"` al `_make_lap_scores` con valores realistas.

### CRÍTICA — TreeExplainer falla si el mejor modelo no es tree-based

- **Archivo**: `src/train/explain_model.py:136`
- **Problema**: `shap.TreeExplainer(modelo)` falla si `_seleccionar_mejor_modelo` elige `LinearRegression`.
- **Fix**: Detectar el tipo de modelo y usar el explainer apropiado, o excluir `LinearRegression` de la selección cuando `run_explainability=True`.

### ALTA — Defaults peligrosos en `es_vuelta_limpia`

- **Archivo**: `src/data/cleaning.py:15-21`
- **Problema**: Si `IsAccurate` o `TrackStatus` faltan en los datos de FastF1, la vuelta se considera limpia por defecto.
- **Fix**: Default de `IsAccurate` a `False` y `TrackStatus` a un valor que NO sea `clean_track_status`.

### ALTA — Alineamiento posicional frágil entre SHAP y metadata

- **Archivo**: `src/train/explain_model.py:194-202`
- **Problema**: `raw_anomalias` es resultado de un `pd.merge(..., how="inner")`. Si el merge elimina filas, `raw_anomalias` tiene menos filas que `top_samples` y el índice posicional `i` apunta a filas incorrectas.
- **Fix**: Usar join por claves (`LapUID`, `SampleInLap`) en vez de acceder posicionalmente.

### ALTA — Carga O(N) del parquet SHAP completo por cada vuelta exportada

- **Archivo**: `src/export/data.py:223-230`
- **Problema**: `cargar_shap_local` carga el parquet SHAP completo en memoria por cada llamada dentro de un bucle.
- **Fix**: Cargar el parquet una vez fuera del bucle y pasar el DataFrame como parámetro.

### MEDIA — HistGradientBoosting usa `random_forest_max_depth`

- **Archivo**: `src/train/models.py:66`
- **Problema**: Copia el `max_depth` de RandomForest como default para HGBR. Copy-paste.
- **Fix**: Añadir un default independiente.

### MEDIA — Falta `from pathlib import Path` en inspect_anomalies

- **Archivo**: `src/train/inspect_anomalies.py`
- **Problema**: `Path` se usa como type hint pero nunca se importa. `from __future__ import annotations` evita el error en runtime pero herramientas de introspección fallan.
- **Fix**: Añadir `from pathlib import Path`.

### MEDIA — AngleChange no maneja wrapping de ángulos

- **Archivo**: `src/data/features.py:59`
- **Problema**: Si el coche pasa de -179° a +179° (cambio real de 2°), `diff()` da ~358°.
- **Fix**: `angle_diff = (angle.diff() + np.pi) % (2 * np.pi) - np.pi` y luego `abs()`.

### MEDIA — Copia innecesaria de train_data completo  ⚠️ FALSO POSITIVO (ver §0)

- **Archivo**: `src/train/train_baseline.py:261`
- **Problema**: `raw_train_data = train_data.copy()` copia todo el DataFrame (potencialmente 500K filas) solo para pasarlo a `construir_contrato_features`, que no lo modifica.
- **Fix**: Pasar `train_data` directamente sin `.copy()`.

### BAJA — Otros

- `src/export/export_react.py:115`: Lectura frágil de `cv_results.csv` con header multinivel.
- `src/data/features.py:247-248`: Parámetros `step` y `overlap` redundantes en TSFEL.
- `src/train/preprocessing.py:40`: `fillna(0)` global puede enmascarar NaN en columnas inesperadas.
- `tests/test_explain_model.py`: Tests replican la lógica en vez de testear la función real.
- `src/export/export_react.py:99`: `clean_dataframe_for_json` no maneja `inf`.

---

## 3. MEJORAS DE ARQUITECTURA

### Top 10 priorizadas

| # | Mejora | Esfuerzo | Impacto | Prioridad |
|---|--------|----------|---------|-----------|
| 1 | Refactorizar `inspect_anomalies.py` (1347 líneas) en 4 módulos | BAJO | ALTO | 9/10 |
| 2 | Centralizar constantes de paths en `src/paths.py` | BAJO | ALTO | 8/10 |
| 3 | Reemplazar `print()` con `logging` estructurado | MEDIO | ALTO | 8/10 |
| 4 | Validación explícita de prerequisitos entre fases | BAJO | MEDIO | 7/10 |
| 5 | Extraer anomaly detection de `train_baseline.py` a `detect_anomalies.py` | BAJO | MEDIO | 7/10 |
| 6 | Unificar lógica de limpieza (`normalizar_tabla` vs `normalizar_tipos_y_valores_faltantes`) | MEDIO | MEDIO | 6/10 |
| 7 | Módulo de contratos/schemas para validación temprana de artefactos | MEDIO | MEDIO | 6/10 |
| 8 | Inyección de dependencias: funciones aceptan config como parámetro | ALTO | MEDIO | 5/10 |
| 9 | Limpiar dependencias innecesarias (`openpyxl`, `statsmodels`, `tqdm`) | BAJO | BAJO | 4/10 |
| 10 | Simplificar docstrings verbose | BAJO | BAJO | 3/10 |

### Detalle de las 3 más importantes

#### 1. Refactorizar `inspect_anomalies.py`

Archivo de 1347 líneas con responsabilidades mezcladas. Separar en:
- `inspect_anomalies.py` (orchestración, ~300 líneas)
- `inspect_plots.py` (plotting, ~500 líneas)
- `inspect_reference_matching.py` (búsqueda de referencia, ~300 líneas)
- `inspect_alignment.py` (alineamiento de trazas, ~200 líneas)

#### 2. Centralizar constantes de paths

`BASE_DATASET_FILE`, `FINAL_DATASET_FILE`, etc. están duplicadas en 4+ archivos. Crear `src/paths.py` como single source of truth.

#### 3. Reemplazar `print()` con `logging`

200+ llamadas a `print()` sin timestamps ni niveles. Crear `src/logging_config.py` con formato `%(asctime)s | %(levelname)-7s | %(name)s | %(message)s`.

### Fortalezas del proyecto

- Arquitectura basada en artefactos (parquet + JSON) es sólida y trazable
- Dataclasses para configuración usados correctamente
- Separación clara de fases del pipeline
- Writer por bloques con promoción de archivo temporal es un patrón robusto
- Type hints y docstrings presentes

---

## RESUMEN EJECUTIVO

### Por severidad total

| Severidad | Fugas | Bugs | Total |
|-----------|-------|------|-------|
| CRÍTICA | 0 | 3 | 3 |
| ALTA | 2 | 3 | 5 |
| MEDIA | 2 | 4 | 6 |
| BAJA | 3 | 5 | 8 |
| **Total** | **7** | **15** | **22** |

### Recomendación de orden de actuación

1. **Inmediato (CRÍTICA)**: Fix Procrustes, tests de referencia, TreeExplainer fallback
2. **Antes de resultados finales (ALTA)**: Feature selection sin test data, defaults de limpieza, alineamiento SHAP
3. **Para defender el TFG (MEDIA)**: Split temporal, CV temporal, AngleChange wrapping
4. **Cuando haya tiempo (arquitectura)**: Refactorizar inspect_anomalies, centralizar paths, logging
