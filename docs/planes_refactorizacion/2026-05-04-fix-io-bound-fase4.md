# Fix: fase 4 I/O-bound (CPU <1%)

## Diagnostico

### Causa raiz

`_procesar_chunk()` (`src/data/build_final_dataset.py:271`) abre el parquet base de 3.2 GB
**en cada uno de los ~200 chunks**:

```python
lap_data = pd.read_parquet(base_file, filters=[("LapUID", "in", lap_uids)])
```

El parquet base tiene un row group por vuelta (104K row groups de ~30 KB cada uno).
PyArrow debe escanear 104K metadatos en cada apertura. Multiplicado por 200 chunks =
~20 millones de lecturas de metadatos en disco.

Mientras tanto, TSFEL tarda **milisegundos** por vuelta (30 features sobre 60-120 muestras).
El 95% del tiempo es espera de disco con los workers bloqueados en `pread64`.

### Por que no escala con mas workers

Los 2 workers leen el mismo archivo del mismo disco fisico =>
contienden por el cabezal => no hay ganancia con mas paralelismo.

---

## Solucion propuesta: cargar el dataset base en memoria una sola vez

### Cambios en `src/data/build_final_dataset.py`

1. **Cargar el parquet base completo en `construir_dataset_final()`** tras obtener `all_lap_uids`,
   filtrando solo las columnas necesarias (`BASE_COLUMNS`) mas `LapUID` y `SampleInLap`:

   ```python
   base_df = pd.read_parquet(BASE_DATASET_FILE, columns=BASE_COLUMNS)
   ```

   Coste en RAM: ~3-4 GB para 9.3M filas con ~15 columnas. Asumible en cualquier maquina moderna.

2. **Pasar el DataFrame a `_procesar_paralelo()`** en lugar de delegar la lectura a cada worker.

3. **Modificar `_procesar_paralelo()`** para que filtre en memoria y pase al worker solo
   las filas del chunk (~45K filas = ~15 MB por chunk). El coste de serializar 15 MB al worker
   es <100 ms frente a los segundos que tarda el `read_parquet` actual.

4. **En `_procesar_chunk()`**: eliminar `pd.read_parquet(base_file, ...)` y recibir el subset ya filtrado.

### Pseudocodigo del cambio

```python
# construir_dataset_final()
base_df = pd.read_parquet(BASE_DATASET_FILE, columns=BASE_COLUMNS)
# ...
processed_laps = _procesar_paralelo(
    chunks=chunks,
    temp_dir=temp_dir,
    selected_features=selected_features,
    total_laps=total_laps,
    parallel_workers=parallel_workers,
    base_df=base_df,           # NUEVO
)

# _procesar_paralelo()
for i, chunk in enumerate(chunks):
    chunk_df = base_df[base_df["LapUID"].isin(chunk)]    # < 1 ms en memoria
    future = executor.submit(
        _procesar_chunk,
        lap_uids=chunk,
        lap_data=chunk_df,     # en lugar de base_file + filters
        output_file=str(output_file),
        selected_features=selected_features,
        tsfel_config=tsfel_config,
    )

# _procesar_chunk()
# ELIMINAR: lap_data = pd.read_parquet(base_file, filters=[...])
# RECIBIR: lap_data como parametro
```

---

## Alternativa (mejor a largo plazo)

Reparticionar el parquet base al escribirlo en fase 2 con row groups de 50-100 MB
en lugar de uno por vuelta:

```python
# En src/data/build_base_dataset.py, al escribir:
df.to_parquet(
    output_file,
    row_group_size=50_000_000,  # ~50 MB por row group
)
```

Esto reduce la penalizacion de metadatos para cualquier lector futuro, no solo fase 4.
Pero requiere regenerar `base_dataset.parquet`.

---

## Verificacion

Tras el cambio, ejecutar fase 4 con `time`:

```bash
time uv run python -c "
from src.config import config
config.pipeline.run_build_final_phase = True
from src.data.build_final_dataset import construir_dataset_final
construir_dataset_final()
"
```

Esperado: CPU >50% sostenida durante toda la fase. Tiempo total al menos 3-5x menor.

Para confirmar que ya no hay cuello de disco: `iostat -x 1` durante la ejecucion.
`%iowait` debe bajar drasticamente frente a `%user`.
