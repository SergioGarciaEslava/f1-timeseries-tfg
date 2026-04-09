# Plan de implementacion: refactorizacion estructural de `src/`

## Objetivo

Reorganizar `src/` para que:

- los archivos principales usen nombres en espanol,
- las utilidades queden separadas por responsabilidad,
- las funciones largas pierdan ruido estructural,
- las variables locales usen nombres mas claros en espanol,
- el comportamiento del pipeline no cambie.

## Estructura prevista

### Archivos principales renombrados

- `src/extract_data.py` -> `src/extraer_datos.py`
- `src/build_dataset.py` -> `src/construir_dataset.py`
- `src/data_pipeline.py` -> `src/pipeline_datos.py`
- `src/feature_selection_tsfel.py` -> `src/seleccion_tsfel.py`
- `src/train_baseline.py` -> `src/entrenar_modelos.py`
- `src/evaluate_models.py` -> `src/evaluar_modelos.py`
- `src/detect_anomalies.py` -> `src/detectar_anomalias.py`
- `src/inspect_anomalies.py` -> `src/inspeccionar_anomalias.py`

### Modulos utilitarios nuevos

- `src/utils_rutas.py`
- `src/utils_datos.py`
- `src/utils_parquet.py`
- `src/utils_serializacion.py`

## Archivos a tocar

- `main.py`
- `README.md`
- `src/__init__.py`
- todos los modulos de `src/` salvo `config.py`
- pruebas estructurales nuevas en `tests/`

## Tareas

### Tarea 1: Crear pruebas estructurales de refactor

1. Anadir un test AST que falle si siguen existiendo los nombres de archivo antiguos.
2. Anadir un test AST que falle si `main.py` o `src/` siguen importando los modulos principales antiguos.
3. Ejecutar esas pruebas y confirmar el fallo inicial.

### Tarea 2: Crear utilidades por responsabilidad

1. Crear `src/utils_rutas.py` y mover ahi helpers de rutas y nombres seguros.
2. Crear `src/utils_datos.py` y mover ahi normalizaciones y limpiezas tabulares reutilizables.
3. Crear `src/utils_parquet.py` y mover ahi el escritor incremental y helpers de lectura por vueltas.
4. Crear `src/utils_serializacion.py` y mover ahi serializacion JSON segura.
5. Ajustar imports y compilar.

### Tarea 3: Renombrar archivos principales

1. Renombrar los ocho modulos principales al espanol.
2. Actualizar imports cruzados dentro de `src/`.
3. Actualizar `main.py`.
4. Confirmar que ya no quedan referencias a los nombres antiguos.

### Tarea 4: Simplificar modulos grandes

1. Revisar `construir_dataset.py` y sacar a utilidades parquet, rutas y normalizacion.
2. Revisar `detectar_anomalias.py` y sacar serializacion y construccion de metadatos reutilizables.
3. Revisar `pipeline_datos.py` y `extraer_datos.py` para simplificar variables locales y nombres intermedios.
4. Revisar `entrenar_modelos.py`, `seleccion_tsfel.py`, `evaluar_modelos.py` e `inspeccionar_anomalias.py` para simplificar helpers internos obvios y nombres locales.

### Tarea 5: Actualizar documentacion

1. Actualizar la estructura del proyecto en `README.md`.
2. Actualizar el flujo del pipeline y los comandos de ejecucion.
3. Corregir referencias narrativas a nombres de archivo o modulo antiguos.

### Tarea 6: Verificacion

1. Ejecutar tests estructurales.
2. Ejecutar `python3 -m py_compile main.py src/*.py tests/*.py`.
3. Buscar referencias a archivos antiguos con `rg`.
4. Reportar cualquier limite del entorno.
