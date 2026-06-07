# Auditoria de bugs del proyecto -- 2026-05-06

Auditoria sistematica de todos los modulos del proyecto. Clasificacion por severidad: **critica** (rompe el pipeline o genera datos incorrectos en silencio), **alta** (comportamiento inesperado detectable), **media** (codigo fragil pero funcional), **baja** (code smell, mantenibilidad).

---

## 1. RESUMEN

| Severidad | Count | Modulos afectados |
|-----------|-------|-------------------|
| Critica    | 2     | config, charts  |
| Alta       | 1     | detect_anomalies |
| Media      | 5     | train_baseline, detect_anomalies, models, explain_model, inspect_anomalies |
| Baja       | 6     | cleaning, features, build_final_dataset, data_loading, config, charts |

---

## 2. BUGS CRITICOS

### 2.1. `config.py:17-28` -- `PathConfig.__post_init__` pierde atributos en serializacion

**Archivo:** `src/config/config.py`

`PathConfig` declara solo un campo dataclass (`project_root`). El resto (`cache_dir`, `data_dir`, `raw_data_dir`, `interim_data_dir`, `processed_data_dir`, `artifacts_dir`, `feature_selection_dir`, `models_dir`, `evaluation_dir`, `anomaly_dir`, `explainability_dir`) se asignan en `__post_init__` como atributos de instancia normales, **no** como campos del dataclass.

`src/data/_summary.py:19` usa `asdict(instance)` sobre `config.paths` para generar el snapshot de config en cada JSON de resumen de fase. **`dataclasses.asdict()` solo incluye campos declarados con `field()`**, por lo que los paths de directorios NO aparecen en ningun resumen.

**Impacto:** Los JSON de resumen (extraction_summary.json, base_dataset_summary.json, etc.) no contienen los paths de entrada/salida de la fase. Esto hace que los resumenes no sean trazables (no se sabe de donde se leyo/escribio cada artefacto).

**Reproduccion:**
```python
from dataclasses import asdict
from src.config import config
d = asdict(config.paths)
# d solo contiene: {"project_root": "/home/...", "cache_dir": ..., ...}
# En realidad d SOLO contiene {"project_root": "/..."} porque cache_dir etc.
# no son campos dataclass.
```

**Correccion sugerida:** Declarar todos los atributos como campos del dataclass con `field(init=False)` y asignarlos en `__post_init__`:
```python
@dataclass
class PathConfig:
    project_root: Path = field(default_factory=lambda: Path(...).resolve().parents[2])
    cache_dir: Path = field(init=False)
    data_dir: Path = field(init=False)
    ...
    def __post_init__(self):
        self.cache_dir = self.project_root / "cache"
        ...
```

### 2.2. `charts.py:50` -- `_obtener_intervalos_anomalias` trata NaN como anomalia

**Archivo:** `src/dashboard/charts.py`

```python
for _, row in df.iterrows():
    if row.get("is_anomaly") and not in_anomaly:     # linea 50
        start = float(row[x_col])
        in_anomaly = True
    elif not row.get("is_anomaly") and in_anomaly...   # linea 53
```

`row.get("is_anomaly")` devuelve el valor de la celda. Si la columna `is_anomaly` no existe en el DataFrame, `.get()` devuelve `None` (falsy). Si existe pero contiene `NaN` o `pd.NA`:
- `bool(np.nan)` evalua a `True` (porque `NaN` es un float no-cero)
- `bool(pd.NA)` lanza `TypeError`

**Impacto:** Si un DataFrame de telemetria contiene `NaN` en la columna `is_anomaly`, las muestras con NaN se tratarian como anomalas, generando intervalos de sombreado incorrectos en el dashboard.

**Condiciones de activacion:** Solo si `is_anomaly` existe en el DataFrame pero tiene valores nulos. Actualmente el parquet de anomaly_scores no deberia tener NaN en `is_anomaly` porque el dtype es `boolean` (nullable) y se fuerza a `False` al crear los resultados. Riesgo bajo en practica, pero codigo fragil.

**Correccion sugerida:** Convertir explicitamente a booleano seguro:
```python
is_anomaly_flag = bool(row.get("is_anomaly", False))
```

---

## 3. BUGS ALTOS

### 3.1. `detect_anomalies.py:290` -- Columna `residual` almacena error absoluto (sin signo)

**Archivo:** `src/train/detect_anomalies.py`

```python
results["prediction_error"] = prediction_error     # signado: y_hat - y_true
results["absolute_error"] = absolute_error         # abs(prediction_error)
results["residual"] = absolute_error               # MISMO valor que absolute_error
results["anomaly_score"] = absolute_error          # mismo que absolute_error
```

La columna `residual` es identica a `absolute_error`. En estadistica/ML, "residual" es tipicamente el error signado (`y_hat - y_true`), no su valor absoluto. Tener `prediction_error`, `absolute_error` y `residual` con dos columnas identicas (`absolute_error == residual`) es redundante y confuso.

**Impacto:** No funcional (el pipeline funciona), pero el dashboard podria mostrar "residual" esperando valores con signo. Si se usa en SHAP o en visualizaciones futuras, el signo se pierde.

**Correccion sugerida:** O bien eliminar `residual` del schema (se puede calcular desde `prediction_error` con `.abs()`), o bien almacenar `prediction_error` como `residual` y eliminar la columna duplicada.

---

## 4. BUGS MEDIOS

### 4.1. `train_baseline.py:210-213` -- Asercion fragil comparando subsets CV

**Archivo:** `src/train/train_baseline.py`

```python
if cv_subset_laps is not None:
    assert sorted(cv_laps) == sorted(cv_subset_laps), (
        "El subset de CV usado por Optuna difiere del de la validacion CV..."
    )
```

Ambas llamadas a `muestrear_vueltas_por_ano` usan `cv_max_rows` y `random_state` identicos. Si el dataset o el orden de los años cambia, esta asercion puede fallar innecesariamente. En modo "PRUEBA" con pocos datos, podria fallar si el muestreo por año devuelve conjuntos diferentes por variaciones minimas de pandas.

**Correccion sugerida:** Usar un unico muestreo compartido en lugar de dos llamadas independientes.

### 4.2. `models.py:107-116` -- Scaler cargado en cada lote de puntuacion

**Archivo:** `src/train/models.py`

`predecir_features_modelo()` carga el scaler (`linear_scaler.joblib`) desde disco en **cada llamada**. Durante la deteccion de anomalias (`detect_anomalies.py:387`), esta funcion se llama una vez por lote (cada `50_000` filas). Para un dataset de >1M de filas, el scaler se carga >20 veces innecesariamente.

**Impacto:** Ineficiencia de IO (carga repetida de ~KB desde disco). No rompe nada funcional.

**Correccion sugerida:** Pasar el scaler como parametro a `predecir_features_modelo` o cargarlo una vez en el caller.

### 4.3. `explain_model.py:90,96` -- Dataset de train cargado pero no usado

**Archivo:** `src/train/explain_model.py`

```python
raw_train, raw_train_sample = _obtener_background_train(contrato)
```

`_obtener_background_train` carga `raw_train` (muchas vueltas, objetivo de `filas_objetivo * 2` filas) para luego descartarlo. Solo se usa `raw_train_sample` (submuestra para SHAP global). `raw_train` ocupa RAM innecesariamente durante toda la fase de explicabilidad.

**Correccion sugerida:** `_obtener_background_train` deberia devolver solo `raw_train_sample`, o el caller deberia hacer `del raw_train` inmediatamente.

### 4.4. `inspect_anomalies.py:408-438` -- `enriquecer_candidatos_referencia` asume columnas de metadata presentes

**Archivo:** `src/train/inspect_anomalies.py`

```python
enriched["same_compound"] = enriched["Compound"].apply(...)
enriched["same_fresh_tyre"] = enriched["FreshTyre"].apply(...)
enriched["same_stint"] = enriched["Stint"].apply(...)
```

Si `lap_scores` no tiene las columnas `Compound`, `FreshTyre`, `Stint`, `TyreLife` porque `construir_tabla_metadata_vueltas` no las pudo cargar del parquet, estas lineas lanzan `KeyError`.

**Impacto:** La fase 8 (inspect_anomalies) fallaria si el dataset final no contiene las columnas de metadata de vuelta. Esto ocurre si los datos raw no incluyeron esos campos (p.ej., datos extraidos con version antigua de FastF1).

**Correccion sugerida:** Verificar existencia de columnas antes del apply con un guard clause por columna.

### 4.5. `detect_anomalies.py:416-420` -- Contadores de `_ResumenPuntuacionAnomalias` se sobreescriben al final

**Archivo:** `src/train/detect_anomalies.py`

```python
# Contabilidad incremental durante puntuar_dataset_completo
summary.actualizar(score_results)  # por cada lote

# Luego en agregar_resumenes_desde_parquet se recalcula desde el parquet final
summary.total_samples = total
summary.total_anomalies = anomalies
summary.scored_years = set(years)
```

Los contadores incrementales del objeto `summary` se descartan y se reemplazan por los valores autoritativos del parquet. Esto es intencional (ver comentario), pero la existencia de dos fuentes de verdad para el mismo dato es confusa y propensa a divergencia.

---

## 5. BUGS BAJOS (Code smells / mantenibilidad)

### 5.1. `cleaning.py:75-101` y `features.py:75-76` -- Listas de senales duplicadas

Las listas `continuous_signals` y `discrete_signals` estan definidas en `cleaning.py` (`normalizar_tipos_y_valores_faltantes`) y en `features.py` (`anadir_variables_ventana_movil`). Si se aniade un nuevo canal de telemetria, hay que actualizar dos sitios.

**Correccion sugerida:** Centralizar en `config.py` o en un enum compartido.

### 5.2. `features.py:256-258` -- Calculo de indice TSFEL confuso

La variable `aligned_index` se construye con un slice complejo y no tiene comentario explicando la relacion con los parametros TSFEL (`window_size`, `step_size`).

### 5.3. `build_final_dataset.py:211-213` -- Pool de workers se llena con break

```python
for chunk_id, chunk, chunk_data in chunk_iter:
    future, metadata = submit_chunk(...)
    futures[future] = metadata
    if len(futures) >= parallel_workers:
        break
```

El patron es correcto pero no obvio. El bucle `for` llena el pool inicial, luego `while futures` procesa completions y rellena. Un comment explicando el patron "fill-then-refill" ayudaria.

### 5.4. `data_loading.py:220-223` -- Dedup redundante al final del muestreo

```python
selected_laps.append(str(row["LapUID"]))
...
return sorted(set(selected_laps)), selected_rows
```

El `set()` al final es redundante porque un mismo `LapUID` no deberia aparecer en dos años distintos (incluye el año en su identificador). La proteccion es correcta pero innecesaria.

### 5.5. `charts.py:21-38` -- Funciones de interpolacion de color no usadas

`_interpolar_color` y `_color_por_error` estan definidas pero **ninguna** funcion del modulo las llama. Son codigo muerto. El mapa del circuito (`crear_mapa_circuito`) usa `colorscale="YlOrRd"` de plotly en lugar de estas funciones.

**Correccion sugerida:** Eliminar o usar en los graficos que corresponda.

### 5.6. `config.py` -- `years` en `ExtractConfig` usa lista mutable por defecto

El valor por defecto de `years` es `field(default_factory=lambda: [2021, 2022, 2023, 2024, 2025])`. Aunque usa `default_factory` (correcto para dataclasses), si alguien modifica `config.extract.years.append(2026)`, la lista se modifica globalmente porque es compartida entre todas las instancias (aunque en este proyecto solo hay una instancia, el singleton). Nunca deberia pasar, pero usar una tupla seria mas seguro.

---

## 6. HALLAZGOS NO CRITICOS ADICIONALES

### 6.1. `config.py:307` -- `session_type: str = "R"` para sesiones de carrera

FastF1 usa "R" para race. Pero en algunos GP (especialmente con sprint), la sesion principal es "R" y la sprint es "S". Si `session_type` se cambia a "Q" o "FP2", los metadatos de neumatico/compuesto pueden diferir. Documentado en README. No es un bug.

### 6.2. `models.py:58` -- `max_samples` usa `min(max_s, train_rows)` para limitar bootstrap

```python
max_samples=(min(max_s, train_rows) if max_s and train_rows else None)
```

Si `train_rows` es 0 (modelo entrenado sin filas), `max_samples` se convierte en `min(None, 0)` -> `0`, lo que causaria un error en RandomForest. Pero `train_rows = 0` nunca deberia ocurrir porque se valida antes.

### 6.3. `preprocessing.py:34` -- `fillna("")` en `LapUID`

```python
df[col] = df[col].fillna("" if col == "LapUID" else "Unknown")
```

LapUID con valor vacio ("") es valido sintacticamente pero semanticamente incorrecto. Deberia ser `"Unknown"` como el resto de categoricas, o lanzar un warning.

### 6.4. `train_baseline.py:285` -- Nombre del scaler guardado

El archivo se llama `linear_scaler.joblib` pero contiene un `StandardScaler` usado para todos los modelos, no solo regresion lineal. Nombre confuso.

---

## 7. COBERTURA DE TESTS

Los tests existentes cubren bien:
- `detect_anomalies`: schema, severidad, agregaciones, flujo completo de contrato, resumenes
- `data_loading`: carga de features TSFEL
- `preprocessing`: construccion y reconstruccion de contrato
- `train_baseline`: deteccion guardada
- `dashboard`: charts, data loaders

Areas **no cubiertas** por tests:
- `cleaning.py`: `normalizar_serie_binaria`, `normalizar_tipos_y_valores_faltantes`
- `features.py`: funciones TSFEL completas (cobertura parcial via integracion)
- `build_final_dataset.py`: solo cubre chunk iteration (no la parte paralela)
- `explain_model.py`: solo cubre el formato SHAP, no el flujo completo
- `evaluate_models.py`: sin tests
- `hyperparameter_search.py`: sin tests
- `inspect_anomalies.py`: tiene cobertura parcial en `tests/test_inspect_anomalies_reference.py`; faltan tests de plots, carga incremental y casos sin referencia.

---

## 8. PRIORIDADES DE CORRECCION

1. **Critico #1** (`PathConfig` / `asdict`): fix rapido (3 lineas), impacto en trazabilidad de todo el pipeline.
2. **Alto #1** (`residual` duplicado): simplifica el schema, quita confusion.
3. **Medio #5** (`inspect_anomalies` guard clauses): evita crash en fase 8 con datos viejos.
4. **Bajo #5** (codigo muerto en charts): eliminar para limpiar.

---

*Auditoria generada el 2026-05-06. Alcance: todos los modulos Python del proyecto (`src/`, `main.py`, `app.py`, `tests/`). No se audito el frontend React (`frontend/`).*
