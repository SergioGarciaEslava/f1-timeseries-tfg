# README del refactor de `src/data/`

Este documento resume los cambios aplicados en el plan `2026-04-29-data-refactor.md` y la finalidad de cada paso.

## Objetivo general

Separar `src/data/` por responsabilidades claras, consolidar la configuración en dataclasses y añadir trazabilidad a los artefactos generados sin cambiar la metodología principal del proyecto:

- frecuencia fija a 1 Hz;
- target `y_delta_d_1s`;
- unidad de análisis: muestra temporal dentro de vuelta;
- vueltas limpias;
- TSFEL obligatorio;
- split posterior por `LapUID`.

## Task 0: Alineación TSFEL/target por posición

Se corrigió la alineación entre matriz TSFEL y target.

Antes había riesgo con patrones como:

```python
y = lap_data.loc[tsfel_data.index, config.train.target_column]
```

Ese acceso usa etiquetas del índice pandas. Si el índice tenía etiquetas repetidas tras concatenar vueltas, `.loc` podía devolver más filas de las esperadas o desalinear `X` e `y`.

Ahora cada vuelta se ordena por `SampleInLap`, se resetea índice y se alinea por posición con `.iloc`.

Finalidad: que cada fila de TSFEL corresponda a la misma muestra temporal que su `y_delta_d_1s`.

## Task 1: Consolidación de `src/config.py`

Se eliminaron constantes planas como `config.SAMPLE_RATE_HZ`, `config.RUN_MODE`, `config.RAW_DATA_DIR` o `config.TARGET_COLUMN`.

Ahora la configuración se accede por secciones:

- `config.paths.*`
- `config.pipeline.*`
- `config.extract.*`
- `config.signal.*`
- `config.tsfel.*`
- `config.train.*`
- `config.anomaly.*`

También se añadió:

```python
FLOW_VERSION = "1.0.0"
```

Finalidad: evitar `AttributeError`, hacer la configuración más legible y dejar una versión metodológica trazable para los artefactos.

## Task 2: `src/data/parquet_io.py`

Se movió la infraestructura parquet a un módulo propio:

- `_EscritorParquetPorBloques`
- `_iterar_vueltas_desde_parquet`
- `_combinar_partes_vuelta`

Finalidad: separar I/O incremental de la lógica de construcción de datasets. `build_base.py` y `build_final.py` usan esta infraestructura sin conocer detalles de `pyarrow`.

## Task 3: `src/data/cleaning.py`

Se agruparon funciones de limpieza:

- `unir_meteorologia_en_vuelta`
- `normalizar_serie_binaria`
- `normalizar_tipos_y_valores_faltantes`

Finalidad: separar normalización y merge meteorológico de las features y de la orquestación de datasets.

## Task 4: `src/data/features.py`

Se movieron a un único módulo las funciones que añaden columnas a una vuelta:

- target `y_delta_d_1s`;
- variables físicas (`Acceleration`, `AngleChange`);
- rolling features;
- extracción TSFEL;
- helpers de filtrado TSFEL.

Finalidad: que todo lo que construye variables predictoras esté en un sitio.

## Task 5: `src/data/laps.py`

Se movió `es_vuelta_limpia` a `laps.py` y `TELEMETRY_COLUMNS` a `extraction.py`.

Después se eliminó `data_pipeline.py`.

Finalidad: quitar el módulo genérico `data_pipeline.py`, que mezclaba responsabilidades.

## Task 6: Runners por fase

Se renombraron y separaron los runners:

| Antes | Ahora |
|---|---|
| `extract_data.py` | `extraction.py` |
| `feature_selection_tsfel.py` | `feature_selection.py` |
| `build_dataset.py` | `build_base.py` + `build_final.py` |

`main.py` ahora importa:

- `src.data.extraction.ejecutar_extraccion`
- `src.data.build_base.construir_dataset_base`
- `src.data.feature_selection.ejecutar_seleccion_tsfel`
- `src.data.build_final.construir_dataset_final`

Finalidad: que cada fase del pipeline tenga un punto de entrada claro y pequeño.

## Task 7: Trazabilidad y JSONs de resumen

Se añadió `src/data/_summary.py` para escribir JSONs con bloque `meta`.

Cada `meta` incluye:

- `flow_version`;
- `generated_at`;
- `phase`;
- snapshot parcial de config.

Artefactos nuevos o reforzados:

- `data/artifacts/extraction_summary.json`
- `data/artifacts/base_dataset_summary.json`
- `data/artifacts/feature_selection/feature_selection_summary.json`
- `data/artifacts/final_dataset_summary.json`

Finalidad: que cada artefacto pueda vincularse a la configuración y versión metodológica que lo generó.

## Task 8: Docstrings y formato

Se aplicó `black` sobre `src/data/` y se redujo parte del ruido documental en funciones movidas.

Finalidad: mantener código más fácil de leer sin cambiar comportamiento.

## Task 9: README principal

Se actualizó `README.md` con:

- estructura actual de `src/data/`;
- responsabilidades por fichero;
- explicación de `FLOW_VERSION`.

Finalidad: que la documentación pública del proyecto coincida con la estructura real del pipeline.

## Verificación realizada

Se ejecutaron verificaciones ligeras:

```bash
uv run black src/data main.py
uv run python -m py_compile src/data/*.py main.py src/config.py src/train/train_baseline.py
uv run python -c "from src.data._summary import construir_meta; print(construir_meta('check', ['signal'])['flow_version'])"
```

También se ejecutó una verificación funcional sintética en `/tmp/f1-data-refactor-check`:

- se creó un raw parquet mínimo;
- se ejecutó `construir_dataset_base`;
- se ejecutó `ejecutar_seleccion_tsfel`;
- se ejecutó `construir_dataset_final`;
- se comprobaron JSONs con `meta.flow_version = 1.0.0`.

No se ejecutó extracción FastF1 real ni pipeline completo sobre `data/`, porque los artefactos reales son grandes y la extracción depende de red/cache.

## Estructura final esperada

```text
src/data/
  _summary.py
  build_base.py
  build_final.py
  cleaning.py
  extraction.py
  feature_selection.py
  features.py
  laps.py
  parquet_io.py
```
