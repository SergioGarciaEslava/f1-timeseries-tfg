# Dashboard I/O Benchmark - Spec

## Contexto

El dashboard descrito en `2026-05-02-dashboard-base.md` lee artefactos generados por el pipeline. La interactividad real depende sobre todo de una operación crítica: **cargar la telemetría de una vuelta concreta desde `final_dataset.parquet` filtrando por `LapUID`**.

`final_dataset.parquet` tiene millones de filas y cientos de columnas (telemetría base + features físicas + rolling + TSFEL). El plan del dashboard es leerlo con `pyarrow.dataset` aplicando un filtro por `LapUID` y proyectando solo las columnas necesarias.

Esa lectura puede ser:

- **rápida** (≲ 200 ms) si el parquet está organizado de forma que pyarrow pueda saltarse row groups enteros (sorted/partitioned por `LapUID` o por `Year`/`GP`);
- **lenta** (varios segundos por vuelta) si el parquet no tiene ninguna estructura que ayude a la poda y pyarrow tiene que escanear casi todo el fichero por columna.

El segundo caso mata la sensación de interactividad incluso con `st.cache_data`, porque el primer click sobre una vuelta nueva se nota.

Esta spec define un benchmark mínimo que mide los tiempos reales y permite decidir, **antes de escribir el dashboard**, si hace falta una mitigación adicional (artefacto `lap_samples.parquet`, sort del parquet final, particionado).

No implementa el dashboard ni cambia el pipeline.

## Objetivo

Responder con números a tres preguntas:

1. ¿Cuánto tarda cargar los artefactos de anomalías que el dashboard lee al arrancar?
2. ¿Cuánto tarda leer una vuelta cualquiera desde `final_dataset.parquet` con filtro pyarrow y proyección mínima de columnas?
3. ¿La estructura interna de `final_dataset.parquet` (número de row groups, tamaño, ordenación implícita) permite saltarse bloques al filtrar por `LapUID`?

Con esas respuestas se decide:

- spec 4 tal cual (lectura on-demand de `final_dataset.parquet`); o
- añadir artefacto ligero `lap_samples.parquet` (la mitigación opcional ya prevista en la spec original); o
- modificar `src/build_dataset.py` para sortear o particionar el parquet final.

## Alcance

Incluye:

- script de benchmark independiente, sin Streamlit ni Plotly;
- mediciones reproducibles con `time.perf_counter`;
- inspección de metadatos del parquet con `pyarrow.parquet.ParquetFile`;
- impresión de un resumen en consola y persistencia opcional en JSON para comparar tras cambios.

No incluye:

- ninguna línea del dashboard;
- cambios en el pipeline o en los artefactos existentes;
- pruebas con Streamlit ni con `st.cache_data`.

## Cambios concretos

### 1. Script nuevo

Ruta:

```text
scripts/benchmark_dashboard_io.py
```

Estructura aproximada (sin escribirlo aún):

- carga `anomaly_by_lap.parquet` y elige 5 `LapUID` representativos:
  - el de mayor `max_anomaly_score`;
  - uno aleatorio del primer cuartil de severidad;
  - uno aleatorio del centro;
  - uno aleatorio del último cuartil;
  - uno del año más antiguo y uno del año más reciente, si es posible;
- mide tiempos de:
  - leer `anomaly_scores.parquet` con todas sus columnas;
  - leer `anomaly_scores.parquet` solo con las columnas que el dashboard usa;
  - leer `anomaly_by_lap.parquet`;
  - leer `top_anomalous_samples.parquet`;
  - leer `model_results.csv`, `thresholds.json`, `model_metadata.json` (si existe);
  - leer `shap_local.parquet` filtrando por una muestra concreta (si existe);
- por cada `LapUID` de la muestra:
  - leer telemetría desde `final_dataset.parquet` con `pyarrow.dataset` + filtro `LapUID == X` + columnas mínimas (`X`, `Y`, `Distance`, `SampleInLap`, `Speed`, `Throttle`, `Brake`, `RPM`);
  - registrar tiempo en frío y en caliente (segunda lectura inmediata para ver el efecto del page cache del SO);
- inspecciona metadatos:
  - `pq.ParquetFile(path).num_row_groups`;
  - `metadata.row_group(i).column(j).statistics` para `LapUID`: si hay `min`/`max` por row group, pyarrow puede podar;
  - tamaño total del fichero y tamaño medio por row group;
- imprime resumen y guarda opcionalmente en `data/artifacts/benchmarks/dashboard_io.json`.

### 2. Sin dependencias nuevas

Solo `pyarrow`, `pandas` y `time`, todo ya instalado.

### 3. Comando

```bash
uv run python scripts/benchmark_dashboard_io.py
```

Imprime una tabla en stdout. No requiere argumentos en V1.

## Métricas a recoger

Por cada operación, una fila con:

- `operation` (str): qué se midió.
- `cold_seconds` (float): tiempo de la primera lectura.
- `warm_seconds` (float): tiempo de la segunda lectura inmediata, si aplica.
- `rows_read` (int): número de filas devueltas, para verificar que el filtro funcionó.
- `bytes_read` (int, opcional): si pyarrow lo expone, útil para ver si está leyendo poco o mucho.

## Criterios de decisión

Tras ejecutar el benchmark:

- **Verde** (spec 4 tal cual): cargar una vuelta nueva tarda ≤ 300 ms en frío.
- **Amarillo** (cache + selección por defecto agresiva): 300 ms - 1 s en frío. Aceptable si la primera carga es lenta pero las siguientes son instantáneas con cache.
- **Rojo** (mitigación obligatoria): > 1 s en frío y/o > 300 ms en caliente. Implica añadir `lap_samples.parquet` o reorganizar `final_dataset.parquet`.

Estos umbrales son orientativos, no absolutos. La defensa del TFG no se pierde por una latencia de 800 ms; sí se nota si cada click tarda 5 s.

## Tests

No se añaden tests unitarios. El script es un benchmark, no código de producción. Su único criterio de aceptación es que se ejecute sin error y produzca números legibles.

## Criterios de aceptación

- Existe `scripts/benchmark_dashboard_io.py`.
- Se ejecuta con `uv run python scripts/benchmark_dashboard_io.py` sin errores.
- Imprime tiempos para cada operación listada y un veredicto `verde`/`amarillo`/`rojo` según los umbrales.
- Inspecciona y muestra el número de row groups y si `LapUID` tiene estadísticas que permitan poda.
- (Opcional) persiste resultados en `data/artifacts/benchmarks/dashboard_io.json` para comparar tras cambios futuros.

## Fuera de alcance

- Implementar el dashboard.
- Implementar `lap_samples.parquet`.
- Modificar `build_dataset.py` para sortear o particionar.
- Benchmark de SHAP en runtime (esta spec lo descarta por defecto).
- Comparar pyarrow vs polars vs duckdb.

## Decisiones que este benchmark debe permitir tomar

1. Si la spec 4 (`dashboard-base`) se puede implementar tal cual o si necesita un paso previo.
2. Si conviene añadir una spec nueva `dashboard-lap-samples-artifact` para precomputar el artefacto ligero, en caso de veredicto rojo.
3. Si conviene tocar `build_dataset.py` para sortear por `LapUID` antes de la promoción del parquet temporal (cambio pequeño, gran impacto en lecturas filtradas).
