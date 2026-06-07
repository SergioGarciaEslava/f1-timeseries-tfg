# Refactor de `src/data/` y consolidación de `src/config.py`

- **Fecha:** 2026-04-29
- **Estado:** propuesta, pendiente de plan de implementación
- **Alcance:** `src/data/` y `src/config.py`
- **Fuera de alcance:** cambios de comportamiento en `src/train/`, `src/utils.py`, frontend, docs metodológicas. Sí se permiten cambios mínimos de imports o referencias a `config` cuando sean necesarios para que el refactor compile.

## 1. Motivación

`src/data/` mezcla responsabilidades en pocos ficheros grandes:

- `data_pipeline.py` (342 líneas) reúne limpieza de vueltas, merge meteorológico, target, físicas, rolling y TSFEL.
- `build_dataset.py` (470 líneas) mezcla escritor parquet por bloques, normalización de tipos y orquestación de las fases 2 y 4.
- `extract_data.py` importa desde `src.data_extraction.data_pipeline`, módulo **inexistente** — bug latente que rompería la fase 1.
- `feature_selection_tsfel.py` y `build_dataset.py` consumen TSFEL correctamente, pero la trazabilidad es muda y da la sensación de que TSFEL no se usa.
- `feature_selection_tsfel.py` alinea el target con `lap_data.loc[tsfel_data.index, ...]`. Si una vuelta llega con índices repetidos o heredados del parquet, `.loc` puede seleccionar por etiqueta y no por posición, desalineando `X` e `y`.
- `config.py` mantiene constantes planas (`SAMPLE_RATE_HZ`, `RUN_MODE`, `TARGET_SECONDS`, ...) en paralelo a dataclasses (`paths`, `train`, `tsfel`, ...). Algunas referencias planas usadas en runtime (`config.TARGET_COLUMN`, `config.RAW_DATA_DIR`) ya no existen y producirán `AttributeError` cuando se ejecute la rama afectada.

Objetivos del refactor:

1. Separar responsabilidades en módulos pequeños y nombrados por su propósito.
2. Mantener intactos los cuerpos de las funciones TSFEL (riesgo bajo, mismo output).
3. Blindar la alineación TSFEL/target por posición temporal (`SampleInLap`), no por etiquetas de índice pandas.
4. Eliminar la dualidad plana / dataclass en `config.py`.
5. Añadir trazabilidad explícita (shapes, columnas, vueltas procesadas, features eliminadas y seleccionadas).
6. Incluir `flow_version` y un snapshot de la config relevante en los JSON de resumen.
7. Mantener docstrings útiles y prosa corta orientada al "por qué".
8. No introducir abstracciones nuevas. Funciones simples, nombres explícitos.

## 2. Estructura propuesta de `src/data/`

```
src/data/
  __init__.py
  extraction.py            # Fase 1 - FastF1, telemetría, metadatos, runner
  laps.py                  # es_vuelta_limpia y helpers a nivel de vuelta
  features.py              # target + físicas + rolling + extracción TSFEL (cuerpos intactos)
  feature_selection.py     # Fase 3 - selección TSFEL (cuerpo intacto)
  cleaning.py              # normalizaciones de tipos y merge meteorológico
  parquet_io.py            # _EscritorParquetPorBloques + iter por vueltas
  build_base.py            # Fase 2 - dataset base
  build_final.py           # Fase 4 - dataset final (TSFEL aplicado)
```

`data_pipeline.py` desaparece al final (sus contenidos se reparten entre los nuevos módulos).

### 2.1 Mapeo de funciones actuales → módulos nuevos

| Función / símbolo actual | Fichero actual | Fichero nuevo |
|---|---|---|
| `ejecutar_extraccion`, `_construir_regla_remuestreo`, `_normalizar_canal_entero`, `obtener_vueltas_limpias_por_piloto`, `extraer_telemetria_vuelta`, `construir_metadatos_vuelta`, `anadir_metadatos_vuelta`, `extraer_telemetria_piloto` | `extract_data.py` | `extraction.py` |
| `TELEMETRY_COLUMNS` | `data_pipeline.py` | `extraction.py` |
| `es_vuelta_limpia` | `data_pipeline.py` | `laps.py` |
| `unir_meteorologia_en_vuelta`, `WEATHER_COLUMNS` | `data_pipeline.py` | `cleaning.py` |
| `normalizar_serie_binaria`, `normalizar_tipos_y_valores_faltantes` | `build_dataset.py` | `cleaning.py` |
| `anadir_columna_objetivo`, `anadir_variables_fisicas`, `anadir_variables_ventana_movil` | `data_pipeline.py` | `features.py` |
| `extraer_variables_tsfel_por_vuelta`, `obtener_columnas_entrada_tsfel`, `preparar_tabla_entrada_tsfel`, `filtrar_columnas_tsfel_seleccionadas`, `_filtrar_configuracion_tsfel_a_variables_seleccionadas` | `data_pipeline.py` | `features.py` (cuerpo intacto) |
| `_EscritorParquetPorBloques`, `_iterar_vueltas_desde_parquet`, `_combinar_partes_vuelta` | `build_dataset.py` | `parquet_io.py` |
| `construir_datos_base_vuelta`, `procesar_archivo_raw`, `construir_dataset_base` | `build_dataset.py` | `build_base.py` |
| `cargar_variables_tsfel_seleccionadas`, `construir_datos_finales_vuelta`, `construir_dataset_final` | `build_dataset.py` | `build_final.py` |
| Todo el contenido de `feature_selection_tsfel.py` | (igual) | `feature_selection.py` |

## 3. Consolidación de `src/config.py`

Elimina las constantes planas. Todo se accede por dataclass.

### 3.1 Dataclasses nuevos / extendidos

```python
@dataclass
class ExtractConfig:
    run_mode: str = "COMPLETO"          # "PRUEBA" | "COMPLETO"
    session_type: str = "R"
    clean_track_status: str = "1"
    years: list[int] = field(default_factory=lambda: [2021, 2022, 2023, 2024, 2025])
    gps_by_year: dict = field(default_factory=lambda: FULL_GPS_BY_YEAR)
    drivers_by_year: dict = field(default_factory=lambda: FULL_DRIVERS_BY_YEAR)
    use_small_sample: bool = False
    max_laps_per_driver: Optional[int] = None
    # __post_init__ aplica el preset PRUEBA sobre gps_by_year, use_small_sample
    # y max_laps_per_driver cuando run_mode == "PRUEBA".

@dataclass
class SignalConfig:
    sample_rate_hz: int = 1
    target_seconds: int = 1
    rolling_window_seconds: int = 5

@dataclass
class TsfelConfig:
    window_seconds: int = 5
    step: int = 1
    input_columns: list[str] = field(
        default_factory=lambda: ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]
    )
    selection_max_laps: int = 40
    max_nan_ratio: float = 0.20
    correlation_threshold: float = 0.90
    max_features: int = 30
    min_mutual_info: float = 0.0005
```

`FULL_GPS_BY_YEAR`, `FULL_DRIVERS_BY_YEAR` y `TEST_GPS_BY_YEAR` se conservan como diccionarios a nivel de módulo (datos largos, no son configuración tuneable).

### 3.2 Constante de versión

```python
FLOW_VERSION = "1.0.0"
```

Se incrementa cuando una decisión metodológica cambia (frecuencia, definición del target, ventanas, criterios de limpieza, política de selección de features).

### 3.3 Tabla de migración de referencias

| Antes | Después |
|---|---|
| `config.SAMPLE_RATE_HZ` | `config.signal.sample_rate_hz` |
| `config.TARGET_SECONDS` | `config.signal.target_seconds` |
| `config.ROLLING_WINDOW_SECONDS` | `config.signal.rolling_window_seconds` |
| `config.TARGET_COLUMN` *(roto)* | `config.train.target_column` |
| `config.RAW_DATA_DIR` *(roto)* | `config.paths.raw_data_dir` |
| `config.YEARS` | `config.extract.years` |
| `config.RUN_MODE` | `config.extract.run_mode` |
| `config.GPS_BY_YEAR` | `config.extract.gps_by_year` |
| `config.DRIVERS_BY_YEAR` | `config.extract.drivers_by_year` |
| `config.SESSION_TYPE` | `config.extract.session_type` |
| `config.USE_SMALL_SAMPLE` | `config.extract.use_small_sample` |
| `config.MAX_LAPS_PER_DRIVER` | `config.extract.max_laps_per_driver` |
| `config.CLEAN_TRACK_STATUS` | `config.extract.clean_track_status` |
| `config.TSFEL_WINDOW_SECONDS` | `config.tsfel.window_seconds` |
| `config.TSFEL_STEP` | `config.tsfel.step` |
| `config.TSFEL_INPUT_COLUMNS` | `config.tsfel.input_columns` |
| `config.tsfel.tsfel_max_features` | `config.tsfel.max_features` |
| `config.tsfel.tsfel_correlation_threshold` | `config.tsfel.correlation_threshold` |
| `config.tsfel.tsfel_min_mutual_info` | `config.tsfel.min_mutual_info` |
| `config.tsfel.tsfel_max_nan_ratio` | `config.tsfel.max_nan_ratio` |
| `config.tsfel.tsfel_selection_max_laps` | `config.tsfel.selection_max_laps` |

## 4. Trazabilidad

Mantener `print` (lo que ya usa el proyecto). En cada runner se imprime:

- **Inicio:** título de fase, `flow_version` y los parámetros del scope.
- **Por unidad procesada:** progreso cada N vueltas (`Vueltas procesadas: 120/450`).
- **Shapes y columnas:** tras leer raw, tras añadir features, antes y después de filtros.
- **Resumen final:** filas, vueltas, columnas, features filtradas/seleccionadas, ruta del artefacto generado.

Ejemplo de bloque de selección TSFEL (Fase 3):

```
TSFEL columnas iniciales: 312
Tras filtro NaN (>20%): 298
Tras filtro constantes: 261
Candidatas para correlación (top MI*5): 150
Seleccionadas finales (corr<0.90, max=30): 30
```

## 5. JSONs de resumen con `meta`

Cada fase escribe un JSON de resumen. Cada uno empieza con un bloque `meta`:

```json
{
  "meta": {
    "flow_version": "1.0.0",
    "generated_at": "2026-04-29T20:55:00",
    "phase": "feature_selection",
    "config_snapshot": {
      "signal": { "sample_rate_hz": 1, "target_seconds": 1, "rolling_window_seconds": 5 },
      "tsfel":  { "window_seconds": 5, "step": 1, "max_features": 30,
                  "correlation_threshold": 0.9, "min_mutual_info": 0.0005,
                  "max_nan_ratio": 0.2, "selection_max_laps": 40 }
    }
  },
  "...resto del resumen propio de la fase..."
}
```

Ficheros:

- `extraction_summary.json` — **nuevo**. Filas, vueltas, sesiones cargadas, sesiones descartadas, columnas presentes/faltantes en `TELEMETRY_COLUMNS`.
- `base_dataset_summary.json` — **nuevo**. Filas, vueltas, columnas con tipos, vueltas descartadas con motivo agregado.
- `final_dataset_summary.json` — **nuevo**. Filas, vueltas, columnas, número de columnas TSFEL realmente añadidas, lista de features TSFEL aplicadas.
- `feature_selection_summary.json` — existente, se le añade `meta`.
- `selected_tsfel_features.json` — existente, **se mantiene como lista plana** (la trazabilidad recae sobre `feature_selection_summary.json`, que ya enumera `selected_feature_names`). Evita romper `cargar_variables_tsfel_seleccionadas`.

## 6. Política de docstrings y comentarios

- **Docstring de una línea** por defecto: "Calcula y_delta_d_1s como distancia recorrida en los próximos `target_seconds`."
- **Docstring con bloque "Por qué"** solo cuando hay decisión metodológica o restricción (típicamente en runners y funciones con riesgo de leakage o coste algorítmico relevante).
- **Comentarios inline** solo si el código es contraintuitivo (ej. `# umbral calculado sobre train para no filtrar con info del futuro`).
- **Quitar** los bloques "Recibe / Devuelve" actuales en helpers triviales: la signatura tipada ya documenta lo mismo.
- Sin comentarios que repitan código (`# itera sobre vueltas` antes de `for lap in laps:`).

## 7. Plan de implementación (fases / commits)

Plan único, una sola spec. Cada fase es un commit verificable que deja el repo en verde.

| # | Fase | Resumen | Verificación |
|---|---|---|---|
| 0 | Blindar alineación TSFEL/target | En selección TSFEL y build final, ordenar por `SampleInLap`, resetear índices por vuelta y concatenar features/target con `ignore_index=True`. La alineación pasa a ser posicional, no por etiquetas heredadas de pandas. | Ejecutar fase 3 con `base_dataset.parquet` existente o en modo pequeño. Confirmar por salida de consola que `len(tsfel_features) == len(target)` antes de MI. |
| 1 | Arreglar imports rotos mínimos | Cambiar imports inexistentes `src.data_extraction.data_pipeline` por imports reales actuales. No mover archivos todavía. | Import manual de módulos principales o `uv run python -m unittest` si la suite está disponible. |
| 2 | Consolidar `config.py` | Crear `ExtractConfig`, `SignalConfig`; extender `TsfelConfig` sin prefijo `tsfel_`; añadir `FLOW_VERSION = "1.0.0"`; eliminar planas; actualizar referencias, incluidas las referencias mínimas en `src/train/` si compilan contra la config nueva. | Pipeline en `RUN_MODE = "PRUEBA"` arranca sin `AttributeError` en las fases activadas. |
| 3 | `parquet_io.py` | Mover `_EscritorParquetPorBloques`, `_iterar_vueltas_desde_parquet`, `_combinar_partes_vuelta`. Cuerpos intactos. | Fase 2 produce `base_dataset.parquet`. |
| 4 | `cleaning.py` | Mover `unir_meteorologia_en_vuelta`, `normalizar_serie_binaria`, `normalizar_tipos_y_valores_faltantes`, `WEATHER_COLUMNS`. Cuerpos intactos. | Fase 2 sigue funcionando. |
| 5 | `features.py` | Mover target + físicas + rolling **y** todas las funciones TSFEL. Cuerpos intactos salvo el refuerzo de índices de la fase 0. | Fase 3 y fase 4 producen artefactos. |
| 6 | `laps.py` y eliminación de `data_pipeline.py` | Mover `es_vuelta_limpia`. Mover `TELEMETRY_COLUMNS` a `extraction.py`. Eliminar `data_pipeline.py` solo cuando no quede ningún import activo. | `rg "data_pipeline"` no devuelve imports activos. |
| 7 | Renombrar runners si sigue mereciendo la pena | `extract_data.py` → `extraction.py`. Partir `build_dataset.py` en `build_base.py` + `build_final.py` solo si después de las extracciones sigue siendo demasiado grande. Actualizar imports en `main.py`. | `main.py` ejecuta las fases correctas en modo pequeño. |
| 8 | Trazabilidad y JSONs `meta` | Añadir prints estructurados útiles y bloque `meta` primero a `feature_selection_summary.json`. Crear `extraction_summary.json`, `base_dataset_summary.json` y `final_dataset_summary.json` solo si aportan trazabilidad clara sin complicar los runners. | Inspección manual de los JSONs generados. |
| 9 | Docstrings y comentarios | Pasada por funciones públicas según política de la sección 6. Quitar bloques "Recibe/Devuelve" repetitivos. `uv run black src/data/`. | Lectura. |
| 10 | README | Actualizar `README.md` con la nueva estructura de `src/data/`, la alineación TSFEL/target y la presencia de `flow_version`. | Lectura. |

Las fases 3-6 son movimientos casi puros: si los cuerpos se mantienen, el riesgo funcional es bajo. Las fases 0 y 2 son las más delicadas porque tocan alineación metodológica y referencias globales de configuración.

## 8. Riesgos y cómo se mitigan

- **Regresión silenciosa al mover código:** mitigada ejecutando fases pequeñas del pipeline en `RUN_MODE = "PRUEBA"` y revisando artefactos generados. Las fases 3-6 no deberían tocar cuerpos salvo imports y ubicaciones.
- **Alineación incorrecta por índices pandas repetidos:** mitigada reseteando índices por vuelta antes de calcular TSFEL y concatenando matrices con `ignore_index=True`. La alineación lógica se basa en el orden temporal (`SampleInLap`), no en etiquetas heredadas del parquet.
- **Referencias residuales a constantes planas:** la fase 2 hace una pasada exhaustiva. La verificación es ejecutar las fases activadas del pipeline; un `AttributeError` salta inmediatamente.
- **`selected_tsfel_features.json` se mantiene como lista plana:** decisión consciente para no romper `cargar_variables_tsfel_seleccionadas`. La trazabilidad recae sobre `feature_selection_summary.json`.
- **Imports rotos preexistentes** (`src.data_extraction.data_pipeline`): se corrigen al principio para no arrastrar un error conocido durante todo el refactor.

## 9. No incluido

- Cambios de comportamiento en `src/train/` (anomalías, evaluación, entrenamiento). Solo se permiten ajustes mecánicos de imports o referencias a `config` si son necesarios.
- Cambios en métricas, modelos o splits.
- Cambios en `src/utils.py` más allá de los necesarios para los movimientos.
- Tests nuevos: no se añaden en esta iteración. La verificación será manual y por ejecución parcial del pipeline, especialmente en la fase 0 de alineación TSFEL/target.
