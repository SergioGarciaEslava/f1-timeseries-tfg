# Auditoría de arquitectura — 2026-06-07

Análisis exhaustivo del codebase en busca de oportunidades de simplificación, código muerto, duplicaciones, módulos shallow, visibilidad inconsistente y complejidad innecesaria.

Cada hallazgo incluye archivo, línea exacta y recomendación concreta.

## Estado de revisión

Documento revisado contra el código actual el 2026-06-07. La mayor parte de los hallazgos sigue siendo válida, pero se han corregido falsos positivos y se han rebajado algunas recomendaciones que podían empeorar la mantenibilidad.

Notas importantes:

- Este documento no sigue literalmente la salida esperada por la skill externa `improve-codebase-architecture`, que pedía un informe HTML temporal con candidatos visuales. Aquí se mantiene el formato Markdown porque encaja mejor con la documentación del TFG.
- La revisión es estática. No se han ejecutado tests ni fases completas del pipeline para validar los cambios propuestos.
- Las acciones de limpieza se deben aplicar en PRs pequeños. En especial, no borrar `docs/diagramas/`: el directorio no está vacío.

---

## Índice

- [A. Código muerto](#a-código-muerto)
  - [A.1 Funciones que nadie llama](#a1-funciones-que-nadie-llama)
  - [A.2 Parámetros de config sin uso](#a2-parámetros-de-config-sin-uso)
  - [A.3 Datos de retorno sin consumidor](#a3-datos-de-retorno-sin-consumidor)
  - [A.4 Scripts temporales en la raíz](#a4-scripts-temporales-en-la-raíz)
  - [A.5 Archivos que no pertenecen al repo](#a5-archivos-que-no-pertenecen-al-repo)
  - [A.6 Documentación obsoleta](#a6-documentación-obsoleta)
  - [A.7 Reglas de `.gitignore` que ocultan documentación y lockfile](#a7-reglas-de-gitignore-que-ocultan-documentación-y-lockfile)
- [B. Código duplicado](#b-código-duplicado)
  - [B.1 Patrón StandardScaler + fit + predict + métricas (3 copias)](#b1-patrón-standardscaler--fit--predict--métricas-3-copias)
  - [B.2 tsfel.get_features_by_domain("statistical") (3 sitios)](#b2-tsfelget_features_by_domainstatistical-3-sitios)
  - [B.3 FINAL_DATASET_FILE (3 definiciones)](#b3-final_dataset_file-3-definiciones)
  - [B.4 METRICS_CSV_FILE y PREDICTIONS_FILE (2 definiciones)](#b4-metrics_csv_file-y-predictions_file-2-definiciones)
  - [B.5 GC_INTERVAL_LAPS = 200 (2 definiciones)](#b5-gc_interval_laps--200-2-definiciones)
  - [B.6 Algoritmo Procrustes 2D duplicado dentro del mismo archivo](#b6-algoritmo-procrustes-2d-duplicado-dentro-del-mismo-archivo)
  - [B.7 Carga de telemetría pyarrow por LapUID (2 implementaciones)](#b7-carga-de-telemetría-pyarrow-por-lapuid-2-implementaciones)
  - [B.8 Normalización de anomaly scores duplicada](#b8-normalización-de-anomaly-scores-duplicada)
  - [B.9 try/except por vuelta + print "descartada" (3 sitios)](#b9-tryexcept-por-vuelta--print-descartada-3-sitios)
  - [B.10 Lógica de columnas a excluir duplicada](#b10-lógica-de-columnas-a-excluir-duplicada)
  - [B.11 Relleno numérico duplicado en cleaning.py](#b11-relleno-numérico-duplicado-en-cleaningpy)
- [C. Módulos shallow (sobre-descompuestos)](#c-módulos-shallow-sobre-descompuestos)
  - [C.1 cross_validation.py — 73 líneas, 1 función pública](#c1-cross_validationpy--73-líneas-1-función-pública)
  - [C.2 _summary.py — 47 líneas, módulo glue trivial](#c2-_summarypy--47-líneas-módulo-glue-trivial)
  - [C.3 Funciones triviales en extraction.py](#c3-funciones-triviales-en-extractionpy)
  - [C.4 Funciones triviales en features.py](#c4-funciones-triviales-en-featurespy)
  - [C.5 Funciones triviales en data_loading.py](#c5-funciones-triviales-en-data_loadingpy)
  - [C.6 Funciones triviales en detect_anomalies.py](#c6-funciones-triviales-en-detect_anomaliespy)
- [D. Visibilidad inconsistente](#d-visibilidad-inconsistente)
  - [D.1 Prefijo _ en clases/funciones que son API pública de facto](#d1-prefijo-_-en-clasesfunciones-que-son-api-pública-de-facto)
  - [D.2 inspect_anomalies.py — 28 funciones públicas, 0 privadas](#d2-inspect_anomaliespy--28-funciones-públicas-0-privadas)
  - [D.3 Funciones públicas que solo se usan internamente](#d3-funciones-públicas-que-solo-se-usan-internamente)
  - [D.4 Acceso a funciones privadas cross-module](#d4-acceso-a-funciones-privadas-cross-module)
- [E. Complejidad y rendimiento](#e-complejidad-y-rendimiento)
  - [E.1 inspect_anomalies.py — 1347 líneas](#e1-inspect_anomaliespy--1347-líneas)
  - [E.2 ejecutar_export_react — 240 líneas monolíticas](#e2-ejecutar_export_react--240-líneas-monolíticas)
  - [E.3 ejecutar_entrenamiento — 175 líneas monolíticas](#e3-ejecutar_entrenamiento--175-líneas-monolíticas)
  - [E.4 predecir_features_modelo carga el scaler del disco en cada llamada](#e4-predecir_features_modelo-carga-el-scaler-del-disco-en-cada-llamada)
  - [E.5 config.py — 250 líneas de rosters estáticos](#e5-configpy--250-líneas-de-rosters-estáticos)
  - [E.6 _obtener_background_train devuelve datos que nadie usa](#e6-_obtener_background_train-devuelve-datos-que-nadie-usa)
  - [E.7 train_data.copy() innecesario](#e7-train_datacopy-innecesario)
- [F. Acoplamiento problemático](#f-acoplamiento-problemático)
  - [F.1 Dependencia invertida: data/ importa de train/](#f1-dependencia-invertida-data-importa-de-train)
  - [F.2 Acceso a privados cross-module](#f2-acceso-a-privados-cross-module)
- [G. Inconsistencias de diseño](#g-inconsistencias-de-diseño)
  - [G.1 Acceso a config: dos convenciones en el mismo módulo](#g1-acceso-a-config-dos-convenciones-en-el-mismo-módulo)
  - [G.2 __init__.py ausentes](#g2-__init__py-ausentes)
- [H. Tests insuficientes](#h-tests-insuficientes)
  - [H.1 Cobertura directa insuficiente](#h1-cobertura-directa-insuficiente)
  - [H.2 Tests que replican lógica en vez de testear la función real](#h2-tests-que-replican-lógica-en-vez-de-testear-la-función-real)
  - [H.3 Tests que dependen de artefactos en disco](#h3-tests-que-dependen-de-artefactos-en-disco)
- [I. Resumen priorizado](#i-resumen-priorizado)

---

## A. Código muerto

### A.1 Funciones que nadie llama

Funciones definidas pero nunca invocadas desde ningún punto del codebase (ni internamente ni desde tests). Se pueden eliminar sin riesgo.

| Función | Archivo | Línea | Notas |
|---|---|---|---|
| `muestrear_vueltas` | `src/data/feature_selection.py` | 34 | Ni se usa internamente ni se importa. Filtra un DataFrame a vueltas seleccionadas, pero `ejecutar_seleccion_tsfel` usa `seleccionar_laps_muestra` + filtrado directo. |
| `_a_valor_json` | `src/train/detect_anomalies.py` | 65 | Helper de serialización JSON. No se usa en ningún sitio del propio módulo ni fuera. |
| `construir_fila_referencia_faltante` | `src/train/inspect_anomalies.py` | 251 | Construía un dict de referencia sintética cuando no había vuelta de referencia. Ya no se invoca tras la refactorización de la cascada de ámbitos. |
| `cargar_telemetria_vuelta` | `src/export/data.py` | 246 | Carga telemetría por LapUID vía pyarrow. `export_react.py` usa su propia función `get_telemetry_for_react` (línea 28) en su lugar. |
| `cargar_shap_local` | `src/export/data.py` | 240 | Carga + filtra SHAP para una muestra. El flujo real usa `cargar_shap_local_completo` + `filtrar_shap_local` en bucle. |
| `cargar_top_anomalous_samples` | `src/export/data.py` | 196 | Lee `top_anomalous_samples.parquet`. Ningún módulo la invoca. |

**Recomendación:** eliminar las 6 funciones en una limpieza pequeña. Antes de borrar `cargar_telemetria_vuelta`, decidir si conviene reutilizarla para resolver la duplicación de B.7; si se reutiliza, deja de ser código muerto.

### A.2 Parámetros de config sin uso

| Parámetro | Archivo | Línea | Notas |
|---|---|---|---|
| `config.anomaly.model_name` | `src/config/config.py` | 390 | Declarado como `model_name: str = "best"`. Nunca se lee en ningún módulo del proyecto. El modelo activo se resuelve desde `model_metadata.json`, no desde config. |

**Recomendación:** eliminar el campo `model_name` de `AnomalyConfig`.

### A.3 Datos de retorno sin consumidor

| Función | Archivo | Línea | Problema |
|---|---|---|---|
| `_obtener_background_train` | `src/train/explain_model.py` | 84-121 | Devuelve `tuple[pd.DataFrame, pd.DataFrame]` (`raw_train`, `raw_train_sample`). El caller en línea 149 recibe ambos pero solo usa `raw_train_sample`. `raw_train` es una carga completa del dataset que se descarta silenciosamente. |

**Recomendación:** devolver solo `raw_train_sample`. Eliminar la carga innecesaria de `raw_train` completo.

### A.4 Scripts temporales en la raíz

8 archivos `.py` en la raíz del proyecto que son scripts de depuración one-shot. No siguen convenciones de test, no tienen aserciones, leen artefactos concretos de `data/` e imprimen resultados.

| Archivo | Líneas | Qué hace |
|---|---|---|
| `fix_inspect.py` | 29 | Parchea `inspect_anomalies.py` con string replace. One-shot. |
| `fix_inspect_2.py` | 11 | Segundo parche sobre el mismo archivo. One-shot. |
| `test_inspect.py` | 5 | Cuenta filas en `inspected_anomalies_summary.csv`. |
| `test_json.py` | 12 | Verifica `reference_telemetry` en JSONs exportados. |
| `test_json2.py` | 14 | Variante del anterior con metadata. |
| `test_overlap.py` | 26 | Prueba alineación de vueltas anómalas vs referencia. |
| `test_plot_data.py` | 28 | Prueba datos de plot de inspección. Casi idéntico a `test_overlap.py` (16 líneas compartidas). |
| `test_samples.py` | 5 | Cuenta filas en `anomaly_scores.parquet` para un LapUID. |

**Recomendación:** eliminar los 8 archivos. Los `fix_` cumplieron su función. Los `test_` o se convierten en tests reales en `tests/` o se borran.

### A.5 Archivos que no pertenecen al repo

| Archivo | Tamaño | En `.gitignore` | Problema |
|---|---|---|---|
| `repomix-output.xml` | ~5 MB | **No** | Dump de contexto para LLMs. Si se hace `git add .`, se sube al repo. |
| `TFG.zip` | ~81 MB | **No** | Backup/entregable comprimido. Mismo riesgo. |

**Recomendación:** añadir ambos a `.gitignore`. Borrar `repomix-output.xml` del árbol de trabajo si no se necesita.

### A.6 Documentación obsoleta

Documentos que referencian `src/dashboard/` (Streamlit), que fue eliminado tras la migración a React:

| Archivo | Estado |
|---|---|
| `docs/auditoria_dashboard.md` | **Obsoleto.** Auditoría del dashboard Streamlit. `src/dashboard/` ya no existe. |
| `docs/2026-05-03-plan-mejoras-dashboard.md` | **Obsoleto.** Plan de mejoras UX/UI para Streamlit (`app.py`, `selectors.py`). |
| `docs/2026-05-03-plan-mejoras-charts.md` | **Obsoleto.** Plan para refactorizar charts de Plotly en `src/dashboard/charts.py`. |
| `docs/auditoria_ml_dashboard.md` | **Parcialmente obsoleto.** Tareas de ADWIN/drift obsoletas. Tareas metodológicas (bloque T) pueden seguir vigentes. |
| `docs/react_dashboard_data_export.md` | **Desactualizado.** Describe el CLI antiguo (`python -m src.dashboard.export_react_data`), no la fase integrada en `main.py`. |
| `docs/memoria_tfg.log` | **Basura.** Log de compilación LaTeX. No pertenece a `docs/`. |
| `docs/diagramas/` | **Vigente.** El directorio contiene `.d2`, `.drawio`, `.png`, generadores y README. No debe borrarse. |

Otros documentos parcialmente desactualizados:

| Archivo | Problema |
|---|---|
| `docs/conceptos_a_dominar.md` | Sección 1.2 menciona `bfill` en canales discretos, que fue eliminado por las correcciones de leakage (2026-05-30). Debería decir solo `ffill + fillna(0)`. |
| `docs/2026-05-06-auditoria-bugs-proyecto.md` | Sección 7 afirma que `inspect_anomalies.py` está "sin tests", pero ya existe `test_inspect_anomalies_reference.py` con 8 tests. Sección 5.5 menciona código muerto en `charts.py` (ya eliminado). |
| `docs/2026-05-05-readme-cambio-seleccion-modelo-post-optuna.md` | Secciones 1 y 2 ya implementadas. Absorbido por `2026-05-09-plan-cambios-pendientes.md`. |

**Recomendación:**
- Borrar: `memoria_tfg.log`.
- Mantener: `docs/diagramas/`.
- Mover a `docs/historico/` o archivar: los 3 documentos de Streamlit obsoletos.
- Actualizar inline: `conceptos_a_dominar.md` (quitar `bfill`), `2026-05-06-auditoria-bugs-proyecto.md` (corregir cobertura de tests).

### A.7 Reglas de `.gitignore` que ocultan documentación y lockfile

`.gitignore` ignora rutas que el proyecto sí usa como parte de su trazabilidad:

| Patrón | Archivo | Problema |
|---|---|---|
| `docs/` | `.gitignore` | Oculta auditorías, planes, diagramas y specs. Esta auditoría aparece como ignorada por Git. Choca con la regla del proyecto de guardar auditorías y planes en `docs/`. |
| `uv.lock` | `.gitignore` | Reduce reproducibilidad del entorno. En un TFG con entrega próxima, bloquear dependencias suele ser más defendible que resolver versiones en cada máquina. |

**Recomendación:** quitar `docs/` de `.gitignore`. Para `uv.lock`, decidir explícitamente: si el proyecto se entrega como aplicación/pipeline reproducible, versionarlo; si se trata como librería genérica, documentar por qué se ignora. En este TFG, la opción más defendible es versionarlo.

---

## B. Código duplicado

### B.1 Patrón StandardScaler + fit + predict + métricas (3 copias)

El mismo bloque de 6-8 líneas aparece en 3 módulos distintos:

**Copia 1 — `src/train/cross_validation.py:56-63`:**
```python
scaler = StandardScaler(copy=False)
x_ft_sc = scaler.fit_transform(x_ft)
x_fv_sc = scaler.transform(x_fv)
# ...
model = construir_modelo_por_nombre(name, params, n_rows)
model.fit(x_ft_sc, y_ft)
y_pred = model.predict(x_fv_sc)
metrics = calcular_metricas(y_fv, y_pred)
```

**Copia 2 — `src/train/hyperparameter_search.py:75-80`:**
```python
scaler = StandardScaler(copy=False)
x_tr = scaler.fit_transform(x_tr_df)
x_vl = scaler.transform(x_vl_df)
# ...
model.fit(x_tr, y_tr)
rmses.append(calcular_metricas(y_vl, model.predict(x_vl))["RMSE"])
```

**Copia 3 — `src/train/train_baseline.py:306-323`:**
```python
scaler = StandardScaler(copy=False)
x_train_sc = scaler.fit_transform(x_train)
x_test_sc = scaler.transform(x_test)
# ...
model.fit(x_train_sc, y_train)
y_pred = model.predict(x_test_sc)
```

**Recomendación:** extraer primero un helper pequeño para el patrón `fit scaler -> fit model -> predict -> metrics`, sin fusionar módulos todavía. Ubicación sugerida: `src/train/models.py` si se quiere mantener simple, o `src/train/training.py` si se prefiere separar construcción de modelos y ejecución de entrenamiento.

### B.2 `tsfel.get_features_by_domain("statistical")` (3 sitios)

| Sitio | Archivo | Línea |
|---|---|---|
| 1 | `src/data/features.py` | (dentro de `extraer_variables_tsfel_por_vuelta`, vía `tsfel` config) |
| 2 | `src/data/build_final_dataset.py` | 179 (en `_procesar_paralelo`) |
| 3 | `src/data/build_final_dataset.py` | 304 (en `_procesar_secuencial`) |

Además, `feature_selection.py` también llama a `tsfel.get_features_by_domain("statistical")` en `construir_matriz_tsfel`.

**Recomendación:** cachear el resultado de `tsfel.get_features_by_domain("statistical")` en una constante a nivel de módulo o en una función con `functools.lru_cache`. El resultado es siempre el mismo objeto de configuración.

### B.3 `FINAL_DATASET_FILE` (3 definiciones)

| Archivo | Línea | Valor |
|---|---|---|
| `src/train/data_loading.py` | 14 | `config.paths.processed_data_dir / "final_dataset.parquet"` |
| `src/train/detect_anomalies.py` | 20 | `config.paths.processed_data_dir / "final_dataset.parquet"` |
| `src/train/inspect_anomalies.py` | 16 | `config.paths.processed_data_dir / "final_dataset.parquet"` |

**Recomendación:** definir una sola vez en `src/train/data_loading.py` (que es el módulo de carga de datos) e importar desde ahí. O centralizar todas las constantes de paths de artefactos en un módulo `src/train/paths.py`.

### B.4 `METRICS_CSV_FILE` y `PREDICTIONS_FILE` (2 definiciones)

| Constante | Archivo 1 | Línea | Archivo 2 | Línea |
|---|---|---|---|---|
| `METRICS_CSV_FILE` | `src/train/train_baseline.py` | 38 | `src/train/evaluate_models.py` | 12 |
| `PREDICTIONS_FILE` | `src/train/train_baseline.py` | 40 | `src/train/evaluate_models.py` | 13 |

**Recomendación:** misma solución que B.3 — centralizar en un único módulo de paths.

### B.5 `GC_INTERVAL_LAPS = 200` (2 definiciones)

| Archivo | Línea |
|---|---|
| `src/data/build_base_dataset.py` | 23 |
| `src/data/build_final_dataset.py` | 30 |

**Recomendación:** extraer a `src/data/constants.py` o a `config.pipeline`. El valor `200` es un heurístico sin justificación documentada en ninguno de los dos sitios.

### B.6 Algoritmo Procrustes 2D duplicado dentro del mismo archivo

En `src/train/inspect_anomalies.py`, dos funciones implementan el mismo algoritmo de transformación de similitud 2D (centrar, normalizar, SVD, rotar, escalar):

- **`alinear_trazado_referencia`** — línea 845 (~50 líneas). Opera sobre un DataFrame.
- **`transformar_traza_referencia`** — línea 917 (~30 líneas). Opera sobre arrays numpy.

El núcleo matemático es idéntico:
1. Centrar puntos (restar media).
2. Calcular norma.
3. Normalizar.
4. SVD de `reference.T @ anomaly`.
5. Aplicar rotación `U @ Vt`.
6. Escalar.

**Recomendación:** extraer el núcleo matemático a una función privada `_procrustes_align(reference_points, target_points) -> tuple[R, scale, translation]` y que ambas funciones la invoquen.

### B.7 Carga de telemetría pyarrow por LapUID (2 implementaciones)

| Función | Archivo | Línea | Columnas |
|---|---|---|---|
| `get_telemetry_for_react` | `src/export/export_react.py` | 28 | Incluye `nGear` y `DRS` |
| `cargar_telemetria_vuelta` | `src/export/data.py` | 246 | No incluye `nGear` ni `DRS` |

Ambas usan `pyarrow.dataset` + filtro por `LapUID`. La diferencia principal es la lista de columnas y el manejo de errores.

**Recomendación:** unificar en una sola función `cargar_telemetria_vuelta(lap_uid, columns=None)` en `data.py` con la lista de columnas como parámetro. Eliminar `get_telemetry_for_react` y `cargar_telemetria_vuelta` (muerta).

### B.8 Normalización de anomaly scores duplicada

`src/export/data.py:89` define `normalizar_anomaly_scores(scores, thresholds)` que hace backfill de columnas (`prediction_error`, `absolute_error`, `anomaly_score`, `severity`).

Pero `src/export/export_react.py:192-201` rehace esta lógica inline:

```python
# líneas 193-198: resuelve prediction_error desde signed_residual o y_hat - y_true
# líneas 200-201: si no existe anomaly_score, lo calcula como prediction_error.abs()
```

**Recomendación:** confiar en que `cargar_anomaly_scores()` (que ya invoca `normalizar_anomaly_scores`) devuelve el DataFrame normalizado. Eliminar las líneas 192-201 de `export_react.py`.

### B.9 try/except por vuelta + print "descartada" (3 sitios)

El patrón de envolver el procesamiento de cada vuelta en un try/except e imprimir un mensaje de descarte aparece en:

| Archivo | Función | Contexto |
|---|---|---|
| `src/data/build_base_dataset.py` | `procesar_archivo_raw` (línea 49) | try/except por vuelta dentro de un bucle |
| `src/data/build_final_dataset.py` | `_procesar_secuencial` (línea ~317) | try/except por vuelta |
| `src/data/build_final_dataset.py` | `_procesar_chunk` (línea ~360) | try/except por vuelta en worker paralelo |

**Recomendación:** evitar un decorador. Extraer, si merece la pena, un helper simple `_procesar_vuelta_seguro(fn, lap_data, lap_uid, contexto)` que devuelva `None` cuando una vuelta se descarta. Un decorador aquí añade magia y no mejora la defensa del TFG.

### B.10 Lógica de columnas a excluir duplicada

En `src/train/preprocessing.py`, dos funciones construyen la misma lista de columnas a excluir:

- **`preparar_variables`** (línea 72): `drop_cols = ["LapUID", config.train.target_column]`
- **`construir_contrato_features`** (línea 93): `drop_cols = ["LapUID", config.train.target_column]`

Si la lógica de columnas a excluir cambia, hay que tocar ambos sitios.

**Recomendación:** extraer a una constante `_DROP_COLUMNS` o una función `_columnas_a_excluir()` que ambas invoquen.

### B.11 Relleno numérico duplicado en `cleaning.py`

En `src/data/cleaning.py`, `normalizar_tipos_y_valores_faltantes` aplica dos veces seguidas el mismo `fillna(0)` sobre las columnas numéricas:

```python
normalized_data[numeric_columns] = normalized_data[numeric_columns].fillna(0)
normalized_data[numeric_columns] = normalized_data[numeric_columns].fillna(0)
```

**Recomendación:** borrar la segunda línea. Es una limpieza de riesgo bajo, pero conviene cubrir `normalizar_tipos_y_valores_faltantes` con tests antes de tocar más lógica de imputación.

---

## C. Módulos shallow (sobre-descompuestos)

Un módulo es **shallow** cuando su interfaz pública es casi tan compleja como su implementación. El "deletion test" ayuda a detectarlos: si eliminas el módulo, ¿la complejidad desaparece o simplemente se mueve a los callers?

### C.1 `cross_validation.py` — 73 líneas, 1 función pública

**Archivo:** `src/train/cross_validation.py`
**Función pública:** `validar_con_folds_temporales(train_metadata, training_columns) -> pd.DataFrame`

Este módulo tiene una sola función pública y 73 líneas. Su lógica es:
1. Construir folds temporales.
2. Para cada fold, para cada modelo: escalar, entrenar, predecir, calcular métricas.
3. Devolver DataFrame de resultados.

El patrón de escalar + entrenar + predecir + métricas es idéntico al de `train_baseline.py` y `hyperparameter_search.py` (ver B.1). Solo `train_baseline.py` importa esta función.

**Deletion test:** si se elimina, la lógica de CV se mueve a `train_baseline.py` (que ya orquesta CV como subfase). La complejidad no desaparece, se concentra donde pertenece.

**Recomendación corregida:** no fusionar todavía. `train_baseline.py` ya tiene 370 líneas y demasiadas responsabilidades. Primero extraer el helper común de entrenamiento descrito en B.1; después reevaluar si `cross_validation.py` sigue siendo superficial. Si se fusiona ahora, el proyecto gana menos archivos pero pierde legibilidad.

### C.2 `_summary.py` — 47 líneas, módulo glue trivial

**Archivo:** `src/data/_summary.py`
**Funciones:** `construir_meta` (línea 14), `escribir_resumen` (línea 33)

`construir_meta` es un dict literal con un bucle de 3 líneas. `escribir_resumen` es un `json.dump` con 4 líneas de lógica. `construir_meta` solo se usa internamente dentro de `escribir_resumen`.

**Recomendación:** hacer `construir_meta` privada (`_construir_meta`). El módulo es pequeño pero correcto como punto de consolidación de metadatos. No merece fusión.

### C.3 Funciones triviales en `extraction.py`

| Función | Línea | Qué hace | Candidata a inline |
|---|---|---|---|
| `_construir_regla_remuestreo` | 35 | `f"{int(1000 / sample_rate_hz)}ms"` — una división y un f-string | Sí. Además se llama en cada vuelta (línea 111) pero el resultado es siempre el mismo. |
| `construir_metadatos_vuelta` | 149 | Dict literal con 8 claves | Sí. Podría ser parte de `extraer_telemetria_piloto`. |
| `anadir_metadatos_vuelta` | 178 | Bucle de asignación de columnas + un `range()` | Sí. Podría fusionarse con `construir_metadatos_vuelta`. |

Las 3 son funciones públicas (excepto `_construir_regla_remuestreo`) que solo se usan dentro de `extraer_telemetria_piloto` (línea 212+).

**Recomendación corregida:** cachear `_construir_regla_remuestreo` fuera del bucle de vueltas. Para `construir_metadatos_vuelta` y `anadir_metadatos_vuelta`, priorizar renombrarlas a privadas si nadie las importa. Inlinearlas no es urgente: separan pasos fáciles de explicar en la fase de extracción.

### C.4 Funciones triviales en `features.py`

| Función | Línea | Qué hace | Candidata a inline |
|---|---|---|---|
| `obtener_columnas_entrada_tsfel` | 107 | List comprehension de 2 líneas | Sí |
| `preparar_tabla_entrada_tsfel` | 121 | Copia columnas, sustituye infinitos, fuerza numérico y rellena con `ffill + fillna(0.0)` | No. Es una normalización pequeña pero relevante antes de TSFEL. |
| `filtrar_columnas_tsfel_seleccionadas` | 139 | `if None: return` + filter de 4 líneas | Sí |

Las 3 solo se usan dentro de `extraer_variables_tsfel_por_vuelta` (línea 222+).

**Recomendación corregida:** hacer privadas (`_obtener_columnas_entrada_tsfel`, `_preparar_tabla_entrada_tsfel`, `_filtrar_columnas_tsfel_seleccionadas`) y dejarlas separadas. En TSFEL conviene mantener pasos con nombre porque ayudan a defender entrada, limpieza y filtrado de features.

### C.5 Funciones triviales en `data_loading.py`

| Función | Línea | Qué hace | Candidata a inline |
|---|---|---|---|
| `obtener_filtros_dataset` | 24 | Wrapper de 3 líneas: construye `[("LapUID", "in", lap_ids)]` | Sí. Se usa en 3 sitios dentro del propio módulo. |
| `dividir_por_vuelta` | 93 | Wrapper de 8 líneas: carga metadatos y delega en `split_lap_ids` | Parcial. Aporta poco sobre `split_lap_ids` directamente. |

**Recomendación:** inline de `obtener_filtros_dataset` en sus 3 callers. Evaluar si `dividir_por_vuelta` aporta valor real sobre `split_lap_ids`.

### C.6 Funciones triviales en `detect_anomalies.py`

| Función | Línea | Qué hace |
|---|---|---|
| `_guardar_json` | 78 | Wrapper de `json.dump` con 2 parámetros fijos. 3 líneas. |
| `calcular_umbral` | 343 | Solo se usa desde `calcular_umbrales` (línea 328). Separación artificial. |
| `normalizar_schema_resultados_puntuacion` | 273 | Aplica dtypes de salida para que todos los lotes Parquet compartan schema. No es código muerto. |
| `SCORED_SPLIT_NAME` | 32 | Constante `"scored"` para un único valor fijo. |

**Recomendación corregida:** fusionar `calcular_umbral` dentro de `calcular_umbrales` solo si se quiere reducir superficie pública. Mantener `normalizar_schema_resultados_puntuacion`: documenta una restricción real de escritura incremental en Parquet. `SCORED_SPLIT_NAME` puede quedarse si el split `"scored"` forma parte del contrato de artefactos.

---

## D. Visibilidad inconsistente

### D.1 Prefijo `_` en clases/funciones que son API pública de facto

| Nombre | Archivo | Línea | Quién la importa |
|---|---|---|---|
| `_EscritorParquetPorBloques` | `src/data/parquet_io.py` | 17 | `build_base_dataset.py`, `build_final_dataset.py`, `detect_anomalies.py` |
| `_iterar_vueltas_desde_parquet` | `src/data/parquet_io.py` | 144 | `build_final_dataset.py` |

El prefijo `_` sugiere "interno al módulo" pero ambos se importan activamente desde otros módulos.

**Recomendación:** renombrar a `EscritorParquetPorBloques` e `iterar_vueltas_desde_parquet` (sin prefijo). Actualizar los 4 import sites.

### D.2 `inspect_anomalies.py` — 28 funciones públicas, 0 privadas

**Archivo:** `src/train/inspect_anomalies.py` (1347 líneas)

De las 28+ funciones definidas, al menos 15 son helpers internos que no se importan fuera del módulo (excepto en scripts ad-hoc `test_overlap.py` y `test_plot_data.py` en la raíz, que deberían eliminarse según A.4):

| Función | Línea | Solo uso interno |
|---|---|---|
| `valor_disponible` | 378 | Sí — wrapper de `not pd.isna(value)` |
| `calcular_coincidencia` | 383 | Sí |
| `calcular_diferencia_absoluta` | 390 | Sí |
| `formatear_valor_score` | 399 | Sí |
| `enriquecer_candidatos_referencia` | ~420 | Sí |
| `ordenar_candidatos_referencia` | ~450 | Sí |
| `construir_score_matching` | ~480 | Sí |
| `buscar_mejor_candidato_en_ambito` | ~500 | Sí |
| `buscar_vuelta_referencia_trazado` | ~520 | Sí |
| `obtener_columnas_telemetria_disponibles` | 92 | Sí |
| `obtener_columnas_metadata_disponibles` | ~100 | Sí |
| `cargar_metadata_vueltas_requerida` | ~110 | Sí |
| `cargar_telemetria_requerida` | ~130 | Sí |
| `construir_tabla_metadata_vueltas` | ~150 | Sí |
| `construir_tabla_puntuacion_vueltas` | ~193 | Sí |

**Recomendación:** añadir prefijo `_` a helpers internos en una rama dedicada, pero sin romper tests formales. `ejecutar_inspeccion_anomalias` debe ser pública. `inspeccionar_una_vuelta` conviene mantenerla pública mientras los tests la usen como punto de entrada estable.

### D.3 Funciones públicas que solo se usan internamente

Funciones sin prefijo `_` que solo se invocan dentro de su propio módulo y nadie importa desde fuera:

| Función | Archivo | Línea | Uso real |
|---|---|---|---|
| `construir_datos_base_vuelta` | `src/data/build_base_dataset.py` | 26 | Solo desde `procesar_archivo_raw` (línea 63) |
| `procesar_archivo_raw` | `src/data/build_base_dataset.py` | 49 | Solo desde `construir_dataset_base` (línea 102) |
| `cargar_variables_tsfel_seleccionadas` | `src/data/build_final_dataset.py` | 34 | Solo desde `construir_dataset_final` (línea 88) |
| `construir_datos_finales_vuelta` | `src/data/build_final_dataset.py` | 52 | Solo desde `_procesar_secuencial` y `_procesar_chunk` (+ mocks en test) |
| `obtener_vueltas_limpias_por_piloto` | `src/data/extraction.py` | (definida) | Solo desde `extraer_telemetria_piloto` |
| `extraer_telemetria_vuelta` | `src/data/extraction.py` | (definida) | Solo desde `extraer_telemetria_piloto` |
| `construir_metadatos_vuelta` | `src/data/extraction.py` | 149 | Solo desde `extraer_telemetria_piloto` |
| `anadir_metadatos_vuelta` | `src/data/extraction.py` | 178 | Solo desde `extraer_telemetria_piloto` |
| `extraer_telemetria_piloto` | `src/data/extraction.py` | (definida) | Solo desde `ejecutar_extraccion` |
| `normalizar_serie_binaria` | `src/data/cleaning.py` | 61 | Solo desde `normalizar_tipos_y_valores_faltantes` |
| `construir_meta` | `src/data/_summary.py` | 14 | Solo desde `escribir_resumen` |

**Recomendación:** añadir prefijo `_` a las que no sean puntos naturales de test. Para funciones como `construir_datos_finales_vuelta`, mantenerlas públicas puede estar justificado si los tests unitarios las usan para verificar una transformación aislada.

### D.4 Acceso a funciones privadas cross-module

| Caller | Archivo | Línea | Función accedida | Módulo |
|---|---|---|---|---|
| `ejecutar_entrenamiento` | `src/train/train_baseline.py` | 121 | `_da._guardar_json(...)` | `detect_anomalies.py:78` |

Acceder a una función con prefijo `_` desde otro módulo viola la convención de visibilidad de Python.

**Recomendación:** o bien hacer `_guardar_json` pública (renombrar a `guardar_json`), o bien mover la lógica de serialización JSON a `src/utils.py` como función compartida.

---

## E. Complejidad y rendimiento

### E.1 `inspect_anomalies.py` — 1347 líneas

**Archivo:** `src/train/inspect_anomalies.py`

Es el módulo más grande del proyecto con diferencia. Tiene 28+ funciones públicas y 0 privadas. Contiene:

- Lógica de carga de datos (5 funciones).
- Lógica de búsqueda de vuelta de referencia con 3 ámbitos (5+ funciones).
- Lógica de matching y scoring de candidatos (5+ funciones).
- Lógica de alineación de telemetría por interpolación en distancia (3 funciones).
- Algoritmo Procrustes 2D duplicado (2 funciones, ver B.6).
- Lógica de generación de plots (3 funciones).
- Lógica de trazado X/Y (4 funciones).
- Orquestación final (`inspeccionar_una_vuelta`: 150 líneas, 7 parámetros; `ejecutar_inspeccion_anomalias`).

**Recomendación:** descomponer solo después de fijar tests de regresión. División sugerida:
- `_reference_search.py` — búsqueda de vuelta de referencia (ámbitos, matching, scoring).
- `_alignment.py` — alineación de telemetría por distancia y Procrustes.
- `_plots.py` — generación de figuras (principal, delta, trazado).
- El módulo principal retiene la orquestación.

### E.2 `ejecutar_export_react` — 240 líneas monolíticas

**Archivo:** `src/export/export_react.py`, líneas 151-392.

Una sola función que hace: validación de prerrequisitos, carga de datos, resolución de `prediction_error`, selección de top N, generación de index, generación de `global_state`, bucle por vuelta con telemetría + SHAP + referencia, y resumen final.

**Recomendación:** extraer sub-funciones:
- `_validar_prerrequisitos()`
- `_construir_global_state(scores, laps, metrics, ...)`
- `_exportar_vuelta(lap_uid, scores, shap_local, ...)`
- El orquestador queda en ~40 líneas.

### E.3 `ejecutar_entrenamiento` — 175 líneas monolíticas

**Archivo:** `src/train/train_baseline.py`, líneas 194-367.

Una sola función que orquesta: split, muestreo, CV, Optuna, training, persistencia, y detección de anomalías.

**Recomendación:** extraer sub-funciones:
- `_preparar_split()` — split + muestreo + guardado de train_test_laps.
- `_ejecutar_cv_y_optuna(train_metadata, training_columns)` — CV + Optuna.
- `_entrenar_modelos_finales(...)` — entrenamiento de todos los modelos.
- El orquestador queda en ~30 líneas.

Nota: ya existen `_seleccionar_mejor_modelo` y `_ejecutar_deteccion_anomalias` como sub-funciones. Falta descomponer el cuerpo principal.

### E.4 `predecir_features_modelo` carga el scaler del disco en cada llamada

**Archivo:** `src/train/models.py`, líneas 107-112.

```python
def predecir_features_modelo(model, features: pd.DataFrame) -> np.ndarray:
    scaler_path = config.paths.models_dir / "linear_scaler.joblib"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)  # <-- lee disco en cada llamada con scaler
        model_input = scaler.transform(features)
    else:
        model_input = features
    return model.predict(model_input)
```

`detect_anomalies.puntuar_dataset_completo` llama esta función una vez por lote. Con `ANOMALY_SCORE_BATCH_ROWS` filas por lote y un dataset grande, esto significa N lecturas de `linear_scaler.joblib`.

**Recomendación:** añadir parámetro opcional `scaler=None`. Si no se pasa, cargarlo (comportamiento actual). El caller por lotes lo carga una vez y lo pasa en cada iteración.

### E.5 `config.py` — 250 líneas de rosters estáticos

**Archivo:** `src/config/config.py`

| Diccionario | Líneas | Contenido |
|---|---|---|
| `FULL_GPS_BY_YEAR` | 48-173 | ~125 líneas: 5 años × ~22 GPs |
| `TEST_GPS_BY_YEAR` | 176-182 | 6 líneas: 3 GPs por año |
| `FULL_DRIVERS_BY_YEAR` | 184-302 | ~118 líneas: 5 años × ~20 pilotos |

Estos 3 diccionarios ocupan ~250 de las 425 líneas del archivo (59%). Son datos estáticos que no cambian durante la ejecución.

**Recomendación:** mover a `src/config/rosters.py`. `config.py` quedaría en ~175 líneas centrado en la estructura de configuración.

### E.6 `_obtener_background_train` devuelve datos que nadie usa

**Archivo:** `src/train/explain_model.py`, líneas 84-121.

La función carga `raw_train` completo (línea 110) y `raw_train_sample` (línea 117-119). Devuelve ambos en una tupla (línea 121). El caller (línea 149) recibe ambos pero solo usa `raw_train_sample`.

**Recomendación:** devolver solo `raw_train_sample`. Eliminar la carga y retorno de `raw_train`.

### E.7 `train_data.copy()` innecesario

**Archivo:** `src/train/train_baseline.py`, línea 275.

```python
raw_train_data = train_data.copy()
```

Copia completa del DataFrame de entrenamiento para pasárselo a `construir_contrato_features`. El contrato no usa solo nombres de columnas: también extrae categorías de variables categóricas. Aun así, `preparar_variables` no debería mutar `train_data` original, así que se puede evitar la copia si se confirma con test.

**Recomendación corregida:** eliminar `raw_train_data = train_data.copy()` solo con un test que compare el contrato antes/después. La sustitución segura sería pasar `train_data` directamente a `construir_contrato_features(train_data, x_train)` después de `preparar_variables`.

---

## F. Acoplamiento problemático

### F.1 Dependencia invertida: `data/` importa de `train/`

**Archivo:** `src/data/feature_selection.py`, línea 15.

```python
from src.train.data_loading import split_lap_ids
```

El flujo del pipeline es `data → train` (las fases de datos producen artefactos que las fases de entrenamiento consumen). Esta importación invierte la dirección: un módulo de `data/` depende de `train/`.

**Recomendación:** mover `split_lap_ids` a un módulo compartido (por ejemplo `src/utils.py` o un nuevo `src/data/splitting.py`) que no dependa de `train/`. La función solo necesita metadatos de vueltas y un ratio de split, no tiene dependencia real con el entrenamiento.

### F.2 Acceso a privados cross-module

Ya documentado en D.4. `train_baseline.py:121` accede a `_da._guardar_json(...)`.

---

## G. Inconsistencias de diseño

### G.1 Acceso a config: dos convenciones en el mismo módulo

**Archivo:** `src/data/features.py`

Las funciones de target, físicas y rolling reciben parámetros de config explícitamente:

```python
def anadir_columna_objetivo(lap_data, sample_rate_hz, target_seconds):  # línea 19
def anadir_variables_fisicas(lap_data, sample_rate_hz):
def anadir_variables_ventana_movil(lap_data, sample_rate_hz, window_seconds):
```

Las funciones TSFEL leen `config` directamente:

```python
def extraer_variables_tsfel_por_vuelta(lap_data, selected_features, feature_config):  # línea ~222
    # lee config.signal.sample_rate_hz internamente
```

**Recomendación corregida:** no mover todo a lectura directa de `config`. Para funciones pequeñas y testeables (`anadir_columna_objetivo`, `anadir_variables_fisicas`, `anadir_variables_ventana_movil`), los parámetros explícitos son mejores. Para TSFEL, aceptar `feature_config` explícito ya ayuda a testear y a evitar recalcular configuración. La mejora real sería documentar la convención: transformaciones puras reciben parámetros; orquestadores leen `config`.

### G.2 `__init__.py` ausentes

| Paquete | Tiene `__init__.py` |
|---|---|
| `src/` | Sí (1 línea, docstring) |
| `src/data/` | **No** |
| `src/train/` | **No** |
| `src/export/` | Sí (1 línea, docstring) |
| `src/config/` | **No** |

Los paquetes sin `__init__.py` funcionan como namespace packages (PEP 420). Esto es funcional pero impide definir una API pública explícita del subpaquete y puede causar problemas si alguien añade un `__init__.py` vacío accidentalmente.

**Recomendación:** añadir `__init__.py` vacío (o con docstring) en `src/data/`, `src/train/` y `src/config/`.

---

## H. Tests insuficientes

### H.1 Cobertura directa insuficiente

Esta tabla no significa que ningún test importe esos módulos. Significa que no hay tests directos suficientes sobre las funciones clave o que la cobertura actual no protege los riesgos principales.

| Módulo | Importancia | Funciones clave sin cubrir |
|---|---|---|
| `src/data/cleaning.py` | **Alta** | `es_vuelta_limpia`, `normalizar_tipos_y_valores_faltantes`, `unir_meteorologia_en_vuelta` |
| `src/data/features.py` | **Alta** | `anadir_columna_objetivo`, `anadir_variables_ventana_movil`, AngleChange wrapping |
| `src/train/cross_validation.py` | **Alta** | `validar_con_folds_temporales` |
| `src/train/hyperparameter_search.py` | **Alta** | `espacio_busqueda`, `ejecutar_optuna` |
| `src/train/models.py` | **Media** | `construir_modelo_por_nombre`, `predecir_features_modelo` |
| `src/train/evaluate_models.py` | **Media** | `crear_grafico_metricas`, `crear_grafico_dispersion` |
| `src/export/export_react.py` | **Media** | `ejecutar_export_react`, `construir_tabla_seleccion_frontend` |
| `src/data/build_base_dataset.py` | **Media** | `construir_dataset_base` |
| `src/data/parquet_io.py` | **Baja** | `_EscritorParquetPorBloques`, `_iterar_vueltas_desde_parquet` |
| `src/data/_summary.py` | **Baja** | `escribir_resumen` |
| `src/utils.py` | **Baja** | `construir_identificador_vuelta`, `crear_nombre_seguro` |

### H.2 Tests que replican lógica en vez de testear la función real

**Archivo:** `tests/test_explain_model.py`

Este test replica la lógica de procesamiento SHAP dentro del propio test (líneas 56-113) en vez de invocar la función real de `explain_model.py`. Si la implementación real cambia, el test sigue pasando porque valida su propia copia de la lógica.

**Recomendación:** reescribir el test para que invoque la función real con datos mock, o eliminarlo si no es posible testear la función real de forma aislada.

### H.3 Tests que dependen de artefactos en disco

**Archivo:** `tests/test_model_contract.py`

Es un test de integración que depende de artefactos en disco (`model_metadata.json`, `feature_columns.json`, `test_predictions.parquet`, `final_dataset.parquet`). Si los artefactos no existen, se salta con `skipTest`.

En un entorno limpio (CI, clone fresco) no verifica nada.

**Recomendación:** generar artefactos mínimos en el `setUp` del test, o convertirlo en un test que use datos sintéticos.

---

## I. Resumen priorizado

Orden de ejecución recomendado, de menor a mayor riesgo:

### Fase 1 — Limpieza (riesgo nulo, impacto inmediato)

| # | Acción | Archivos afectados |
|---|---|---|
| 1 | Quitar `docs/` de `.gitignore` para que auditorías, planes y diagramas no queden ocultos | `.gitignore` |
| 2 | Decidir y documentar si `uv.lock` se versiona; recomendación: versionarlo | `.gitignore`, `uv.lock` |
| 3 | Añadir a `.gitignore`: `repomix-output.xml`, `TFG.zip`, `fix_*.py`, `test_*.py` (root) | `.gitignore` |
| 4 | Borrar scripts temporales: `fix_inspect.py`, `fix_inspect_2.py`, `test_*.py` (root, 6 archivos) | 8 archivos eliminados |
| 5 | Borrar `docs/memoria_tfg.log` si existe | `docs/memoria_tfg.log` |
| 6 | Eliminar `config.anomaly.model_name` | `src/config/config.py:390` |
| 7 | Eliminar funciones muertas de A.1, salvo que `cargar_telemetria_vuelta` se reutilice para B.7 | 4 archivos modificados |
| 8 | Borrar la segunda llamada duplicada a `fillna(0)` en `cleaning.py` | `src/data/cleaning.py` |
| 9 | Archivar docs obsoletos de Streamlit (A.6) | 3-4 archivos movidos |

### Fase 2 — Visibilidad y convenciones (riesgo bajo)

| # | Acción | Archivos afectados |
|---|---|---|
| 10 | Renombrar `_EscritorParquetPorBloques` → `EscritorParquetPorBloques` | 4 archivos |
| 11 | Renombrar `_iterar_vueltas_desde_parquet` → `iterar_vueltas_desde_parquet` | 2 archivos |
| 12 | Hacer privadas solo las funciones internas que no sean puntos de test | varios archivos |
| 13 | Añadir `__init__.py` en `src/data/`, `src/train/`, `src/config/` | 3 archivos nuevos |

### Fase 3 — Desduplicación (riesgo medio)

| # | Acción | Archivos afectados |
|---|---|---|
| 14 | Centralizar constantes de paths (`FINAL_DATASET_FILE`, `METRICS_CSV_FILE`, etc.) | 5 archivos |
| 15 | Extraer `GC_INTERVAL_LAPS` a constante compartida | 2 archivos |
| 16 | Unificar `tsfel.get_features_by_domain` en un solo punto | 3 archivos |
| 17 | Extraer helper pequeño para scaler + fit + predict + métricas (B.1) | 3 archivos |
| 18 | Unificar carga de telemetría pyarrow (B.7) | 2 archivos |
| 19 | Eliminar normalización duplicada en `export_react.py` (B.8) | 1 archivo |
| 20 | Unificar Procrustes 2D (B.6) | 1 archivo |
| 21 | Extraer lógica de columnas a excluir (B.10) | 1 archivo |

### Fase 4 — Simplificación estructural (riesgo medio-alto)

| # | Acción | Archivos afectados |
|---|---|---|
| 22 | Cachear regla de remuestreo fuera del bucle en `extraction.py` | 1 archivo |
| 23 | Renombrar helpers TSFEL internos a privados, sin inline agresivo | 1 archivo |
| 24 | Mover rosters a `src/config/rosters.py` (E.5) | 2 archivos |
| 25 | Resolver dependencia invertida `data → train` (F.1) | 2 archivos |
| 26 | Resolver acceso a `_guardar_json` cross-module (F.2) | 2 archivos |
| 27 | Documentar convención: transformaciones reciben parámetros; orquestadores leen `config` | `README.md` o doc técnico |
| 28 | Reevaluar `cross_validation.py` después de extraer el helper de B.1 | `src/train/cross_validation.py` |

### Fase 5 — Descomposición de módulos grandes (riesgo alto)

| # | Acción | Archivos afectados |
|---|---|---|
| 29 | Descomponer `inspect_anomalies.py` en sub-módulos con tests de regresión previos (E.1) | 1 → 4 archivos |
| 30 | Descomponer `ejecutar_export_react` en sub-funciones (E.2) | 1 archivo |
| 31 | Descomponer `ejecutar_entrenamiento` en sub-funciones (E.3) | 1 archivo |
| 32 | Optimizar `predecir_features_modelo` con scaler como parámetro (E.4) | 2 archivos |
| 33 | Eliminar `raw_train` innecesario en `explain_model.py` (E.6) | 1 archivo |
| 34 | Eliminar `train_data.copy()` solo con test de contrato previo (E.7) | 1 archivo |

### Fase 6 — Tests y documentación (continuo)

| # | Acción | Archivos afectados |
|---|---|---|
| 35 | Añadir tests para `cleaning.py` y `features.py` | `tests/` |
| 36 | Reescribir `test_explain_model.py` para testear la función real | `tests/test_explain_model.py` |
| 37 | Hacer `test_model_contract.py` independiente de artefactos | `tests/test_model_contract.py` |
| 38 | Actualizar `conceptos_a_dominar.md` (quitar `bfill`) | `docs/conceptos_a_dominar.md` |
| 39 | Actualizar `2026-05-06-auditoria-bugs-proyecto.md` (cobertura tests) | `docs/2026-05-06-auditoria-bugs-proyecto.md` |

---

**Estimación:** las fases 1-2 se pueden completar en una sesión si se separa la higiene de `.gitignore` de los borrados. Las fases 3-4 requieren tests para verificar que no se rompe nada. La fase 5 es la más delicada y conviene hacerla módulo a módulo con verificación intermedia.
