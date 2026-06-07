# Mejoras simples de RAM y tiempo del pipeline de datos — diseño

**Fecha:** 2026-05-01
**Alcance:** cambios pequeños para reducir lecturas innecesarias de parquet y overhead de TSFEL. No cambia frecuencia, target, split, modelos ni metodología.

---

## 1. Motivación

Algunas fases del pipeline cargan parquets completos cuando solo necesitan una parte pequeña: columnas concretas, vueltas muestreadas o nombres de columnas. Con `base_dataset.parquet` y `final_dataset.parquet` grandes, eso aumenta RAM y tiempo sin aportar información nueva.

La prioridad es corregir esos puntos con cambios directos y fáciles de defender, sin rediseñar el pipeline.

---

## 2. Cambios propuestos

### 2.1 `src/data/feature_selection.py`

**Problema:** la fase de selección lee `base_dataset.parquet` completo en `ejecutar_seleccion_tsfel`, aunque después solo muestrea algunas vueltas y solo necesita `LapUID`, `SampleInLap`, target y señales TSFEL.

**Cambio simple:**

1. Leer solo `LapUID` para decidir qué vueltas entran en la muestra.
2. Volver a leer el parquet con `filters=` para esas vueltas y `columns=` para las columnas necesarias.

```python
lap_ids = pd.read_parquet(BASE_DATASET_FILE, columns=["LapUID"])[
    "LapUID"
].drop_duplicates()

if len(lap_ids) <= config.tsfel.selection_max_laps:
    selected_laps = lap_ids
else:
    selected_laps = lap_ids.sample(
        config.tsfel.selection_max_laps,
        random_state=config.train.random_state,
    )

sample_data = pd.read_parquet(
    BASE_DATASET_FILE,
    columns=[
        "LapUID",
        "SampleInLap",
        config.train.target_column,
        *config.tsfel.input_columns,
    ],
    filters=[("LapUID", "in", selected_laps.astype(str).tolist())],
)
```

**Razón:** reduce columnas y filas antes de construir la matriz TSFEL. Es más efectivo que leer todo y muestrear después.

**Cuidado:** mantener el mismo `random_state` para que la muestra sea reproducible.

### 2.2 `src/data/build_base_dataset.py`

**Problema:** al final de la fase base se usa `pd.read_parquet(BASE_DATASET_FILE).head(1)` solo para obtener nombres de columnas.

**Cambio:**

```python
columns_seen = pq.ParquetFile(BASE_DATASET_FILE).schema.names
```

**Razón:** los nombres de columnas están en el schema del parquet. No hace falta cargar filas.

### 2.3 `src/data/build_final_dataset.py`

**Problema:** al final de la fase final se usa `pd.read_parquet(...).head(1)` para obtener nombres de columnas de `final_dataset.parquet` y `base_dataset.parquet`.

**Cambio:**

```python
final_columns = pq.ParquetFile(FINAL_DATASET_FILE).schema.names
base_columns = pq.ParquetFile(BASE_DATASET_FILE).schema.names
```

**Razón:** evita cargar parquets grandes solo para calcular `n_columns` y `n_tsfel_columns` del resumen.

### 2.4 `src/data/features.py`

**Problema:** `tsfel.time_series_features_extractor(..., n_jobs=None)` crea un pool de procesos por vuelta. Con ventanas pequeñas, el overhead domina el coste útil.

**Cambio:**

```python
tsfel.time_series_features_extractor(..., n_jobs=1)
```

**Razón:** este proyecto llama TSFEL vuelta a vuelta. Para ventanas pequeñas, crear procesos repetidamente puede costar más que calcular las features.

---

## 3. Verificación propuesta

1. Suite actual:

```bash
uv run python -m unittest
```

2. Verificación manual opcional con fase concreta activada:

```bash
uv run python main.py
```

Usar solo la fase que se quiera comprobar en `src/config.py`. No afirmar que se regeneraron artefactos si no se ejecuta.

3. Si se quiere medir RAM sin complicar el código:

```bash
/usr/bin/time -v uv run python main.py
```

Mirar `Maximum resident set size`. Esto es opcional, no bloqueante para implementar el cambio.

---

## 4. Fuera de alcance

- No cambia `tsfel.max_features`.
- No cambia `train_max_rows`, `cv_max_rows` ni `test_max_rows`.
- No cambia `random_forest_n_jobs`, XGBoost ni LightGBM.
- No añade nuevas métricas de cobertura.
- No cambia selección greedy ni filtros de columnas TSFEL.

---

## 5. Riesgos

| Riesgo | Mitigación |
|---|---|
| Falta alguna columna en `feature_selection.py` | Usar exactamente `LapUID`, `SampleInLap`, target y `config.tsfel.input_columns` |
| `filters=` con muchos `LapUID` no reduce tanto como esperamos | Aun así se reducen columnas; si no basta, se deja para otro spec |
| `pq` no está importado en `build_base_dataset.py` o `build_final_dataset.py` | Añadir `import pyarrow.parquet as pq` |
| `n_jobs=1` no mejora en una máquina concreta | El cambio sigue reduciendo overhead y procesos; si se mide peor, se revierte solo esa línea |
