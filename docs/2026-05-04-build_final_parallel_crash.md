# Crash fase 4: `ProcessPoolExecutor` + pyarrow + fork

**Fecha**: 2026-05-04
**Estado**: analizado, pendiente de fix

## Error

```
A process in the process pool was terminated abruptly while the future was running or pending.
```

209/209 chunks fallan. Fase 4 no produce dataset final.

## Causa raíz

El error es un bug de **fork + pyarrow**:

1. La fase 4 lee `base_dataset.parquet` (3.2 GB, 9.3M filas) en el proceso padre para obtener los 104,363 `LapUID` (`build_final_dataset.py:90-94`)
2. PyArrow abre el archivo mediante memory-mapping y/o cachea handles internos
3. El padre hace `fork()` de 2 workers (`ProcessPoolExecutor` usa `fork` por defecto en Linux)
4. Los workers heredan los file handles/memory-maps de pyarrow **en estado inconsistente** (el padre ya los tocó)
5. Al intentar `pd.read_parquet()` en el worker, pyarrow usa el handle heredado corrupto → crash del worker
6. El executor detecta que el worker murió y lanza `BrokenProcessPool`

**Confirmación**: se aisló con un test controlado (`/tmp/test_worker3.py` vs `test_worker4.py`):
- Si el padre **no** lee el parquet antes del fork ✔ el worker funciona
- Si el padre **sí** lee el parquet antes del fork ✘ el worker crashea

**Por qué afecta a todos los chunks**: el crash ocurre en el momento de abrir el archivo, no durante el procesamiento de datos. Cada worker muere inmediatamente al iniciar.

## Origen del bug

El commit `8f0b564` ("Parelización de la ejecución del flujo para que vaya más rápido") introdujo:
- `_procesar_paralelo()` con `ProcessPoolExecutor`
- `_procesar_chunk()` como worker
- `_concatenar_chunks()` y `_limpiar_temporales()`
- Lectura previa de todos los `LapUID` con `pd.read_parquet(BASE_DATASET_FILE, columns=["LapUID"])`

La versión anterior (commit `97c2bbc`) era secuencial y funcionaba.

El commit también cambió `WORKERS = min(6, cpu_count())` y `LAPS_PER_CHUNK = 5000`. Post-commit se redujeron manualmente a `min(2, cpu_count())` y `500` respectivamente (cambios no commiteados en el archivo actual).

## Valoración del paralelismo

- **Ganancia teórica**: 2x como máximo (2 workers), en la práctica menos por overhead de chunks temporales y concatenación
- **Coste introducido**: 4 funciones nuevas, gestión de temporales, concatenación final, y este bug
- **TSFEL ya usa `n_jobs=1`**: el cuello de botella no es I/O, es CPU. El speedup real es marginal
- **El pipeline secuencial funcionaba**: con GC cada 200 vueltas y escritura por bloques, no tenía problemas de memoria ni crashes

La relación coste/beneficio es desfavorable. El paralelismo añade complejidad para un speedup que en el mejor caso es 2x sobre una fase que en secuencial tarda ~30-60min.

## Plan de acción

### Opción elegida: paralelismo opcional con `spawn` + fix del bug

1. **Añadir flag de configuración** (`src/config/config.py`):
   - `PipelineConfig.parallel_workers: int = 0` (0 = secuencial, default seguro)
   - Documentar que valores > 1 activan el modo paralelo

2. **Corregir el bug de fork** (`src/data/build_final_dataset.py`):
   - En `_procesar_paralelo`, usar `multiprocessing.get_context('spawn')`:
     ```python
     import multiprocessing
     ctx = multiprocessing.get_context('spawn')
     with ProcessPoolExecutor(max_workers=parallel_workers, mp_context=ctx) as executor:
     ```
   - Con `spawn`, cada worker arranca limpio (no hereda handles corruptos)
   - Verificar que todos los argumentos son pickleables (ya confirmado: list[str], str, dict)

3. **Leer `parallel_workers` en lugar de `WORKERS`**:
   - Reemplazar la constante `WORKERS` por `config.pipeline.parallel_workers`
   - La condición `if WORKERS > 1 and total_laps > LAPS_PER_CHUNK` pasa a usar el nuevo flag

4. **Limpiar imports no usados**:
   - `pyarrow as pa` (no se usa)
   - `pyarrow.dataset as ds` (no se usa)

5. **Mejorar captura de errores en el worker**:
   - `_procesar_chunk:278-279` tiene `except Exception: pass` que silencia TODOS los errores de TSFEL por vuelta sin dejar rastro
   - Opcional: loguear el primer error por chunk para debugging

### Qué NO hacer

- No revertir el commit entero: la estructura de chunks + concatenación es reutilizable si alguien quiere paralelismo en el futuro
- No cambiar el start method global (`multiprocessing.set_start_method`): afectaría a todo el proyecto y puede romper otras fases
- No usar `fork` con workaround de cerrar handles: es frágil y depende de la implementación interna de pyarrow

### Riesgos del spawn

- Con `spawn`, el worker importa `src.data.build_final_dataset` desde cero, lo que dispara `from src.config import config`. El `PathConfig.__post_init__` usa `Path(__file__)` que en el worker apuntará correctamente a `config.py`, así que `project_root` será correcto.
- Tiempo de arranque del worker ligeramente mayor (importar pandas+tsfel desde cero ~2-3s). Con 209 chunks y 2 workers, el overhead total de spawn vs fork es ~6-9s, despreciable frente a los minutos de TSFEL.
