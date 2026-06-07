# Refactor de `src/data/` y consolidación de `src/config.py` — Plan

> **Para agentes:** Implementar tarea por tarea. Cada tarea debe dejar el repo en un estado revisable. Pasos con `- [ ]` para tracking.
>
> **Spec:** `docs/superpowers/specs/2026-04-29-data-refactor-design.md`

**Objetivo:** Reorganizar `src/data/` en módulos pequeños por responsabilidad, consolidar `src/config.py` eliminando constantes planas, añadir trazabilidad y `flow_version` en JSONs, sin cambiar el comportamiento del pipeline.

**Arquitectura:** 10 tareas secuenciales. La Task 0 corrige primero la alineación TSFEL/target por posición temporal. Las Tasks 2-5 son movimientos casi puros (cuerpo intacto salvo el refuerzo de índices ya aplicado en Task 0). La Task 1 toca `config.py` y cada referencia. Las Tasks 6-7 introducen renombres, prints y JSONs nuevos.

**Tech stack:** Python 3.10+, pandas, pyarrow, fastf1, tsfel, sklearn, dataclasses, uv, black.

**Convenciones:**
- Verificación por tarea: revisión manual, `uv run python -m py_compile ...`, imports puntuales y, donde se indique, ejecución parcial de `uv run python main.py` con `RUN_MODE = "PRUEBA"`.
- No se añaden tests nuevos en esta iteración.
- No se hacen commits automáticos sin revisión previa del usuario. Si el usuario pide commit, usar mensajes en español con prefijo `refactor:`.
- Cuerpos de funciones TSFEL no se tocan durante los movimientos posteriores. La única excepción explícita es la Task 0, que cambia índices para evitar desalineación entre `X` e `y`.
- No usar `--no-verify` ni reescrituras grandes que no estén en este plan.

---

## Task 0: Blindar alineación TSFEL/target por posición

**Files:**
- Modify: `src/data/feature_selection_tsfel.py`
- Modify: `src/data/build_dataset.py`
- Modify: `README.md`

### Contexto

La selección TSFEL alinea hoy el target con:

```python
y = lap_data.loc[tsfel_data.index, config.train.target_column]
```

Ese patrón depende de etiquetas de índice pandas. Si una vuelta llega con índices repetidos o heredados de un parquet, `.loc` puede seleccionar varias filas por etiqueta y desalinear `tsfel_features` con `target`.

La unidad lógica del proyecto no es el índice pandas: es la muestra temporal dentro de vuelta, ordenada por `SampleInLap`. Esta tarea fuerza índices locales limpios por vuelta y concatena matrices por posición.

### Steps

- [x] **Step 0.1: Resetear índice por vuelta en selección TSFEL**

En `src/data/feature_selection_tsfel.py`, dentro de `construir_matriz_tsfel`, sustituir:

```python
lap_data = lap_data.sort_values("SampleInLap")
```

por:

```python
lap_data = lap_data.sort_values("SampleInLap").reset_index(drop=True)
```

- [x] **Step 0.2: Alinear target por posición, no por etiqueta**

En la misma función, sustituir el bloque:

```python
y = lap_data.loc[tsfel_data.index, config.train.target_column]
valid_mask = y.notna()

tsfel_data = tsfel_data.loc[valid_mask]
y = y.loc[valid_mask]
```

por:

```python
y = lap_data.iloc[tsfel_data.index][config.train.target_column]
valid_mask = y.notna().to_numpy()

tsfel_data = tsfel_data.iloc[valid_mask].reset_index(drop=True)
y = y.iloc[valid_mask].reset_index(drop=True)
```

- [x] **Step 0.3: Concatenar matrices con índice limpio**

En la misma función, sustituir:

```python
features = pd.concat(feature_chunks, axis=0)
target = pd.concat(target_chunks, axis=0)
```

por:

```python
features = pd.concat(feature_chunks, axis=0, ignore_index=True)
target = pd.concat(target_chunks, axis=0, ignore_index=True)
```

- [x] **Step 0.4: Añadir trazabilidad mínima de filas antes de MI**

En `ejecutar_seleccion_tsfel`, justo después de comprobar que `tsfel_features` no está vacío, añadir:

```python
print(f"TSFEL matrix rows: {len(tsfel_features):,}")
print(f"Target rows: {len(target):,}")
```

- [x] **Step 0.5: Resetear índice por vuelta en build final**

En `src/data/build_dataset.py`, dentro de `construir_datos_finales_vuelta`, sustituir:

```python
lap_data_sorted = lap_data.sort_values("SampleInLap").copy()
```

por:

```python
lap_data_sorted = lap_data.sort_values("SampleInLap").reset_index(drop=True)
```

- [x] **Step 0.6: Documentar la decisión metodológica**

En `README.md`, en “Decisiones metodológicas fijas”, añadir:

```markdown
- La alineación entre TSFEL y target se hace por posición temporal dentro de la vuelta tras ordenar por `SampleInLap`, no por etiquetas heredadas del índice pandas.
```

En el bloque de `src/data/feature_selection_tsfel.py`, añadir:

```markdown
  - Resetea índices por vuelta para mantener la alineación posicional entre TSFEL y `y_delta_d_1s`.
```

- [x] **Step 0.7: Formatear Python tocado**

```bash
uv run black src/data/feature_selection_tsfel.py src/data/build_dataset.py
```

Esperado: black termina sin errores.

- [x] **Step 0.8: Verificación ligera sin tests nuevos**

```bash
uv run python -m py_compile src/data/feature_selection_tsfel.py src/data/build_dataset.py
uv run python -c "from src.data.feature_selection_tsfel import construir_matriz_tsfel; print('feature_selection_tsfel import ok')"
```

Esperado:

```text
feature_selection_tsfel import ok
```

- [x] **Step 0.9: Revisión antes de continuar**

Revisar con el usuario el diff de:

```bash
git diff -- README.md
```

Nota: si `src/data/` o `docs/superpowers/` están ignorados por git, revisar los ficheros directamente con `nl -ba` o `sed`.

No continuar con Task 1 hasta que el usuario confirme que la Fase 0 queda bien.

## Task 1: Consolidar `src/config.py` y eliminar constantes planas

**Files:**
- Modify: `src/config.py` (entero)
- Modify: `src/data/data_pipeline.py:11,196,301-302,327`
- Modify: `src/data/extract_data.py:9-19,76,81-82,96,240,258,260-261,267-289`
- Modify: `src/data/build_dataset.py:14,15,272-285,332`
- Modify: `src/data/feature_selection_tsfel.py:13,38,77,112,210,229-232,241`

### Contexto

Hoy `config.py` mezcla constantes planas (`SAMPLE_RATE_HZ`, `RUN_MODE`, etc.) con dataclasses (`paths`, `train`, `tsfel`, ...). Algunas planas ya no existen aunque el código las referencia (`config.TARGET_COLUMN`, `config.RAW_DATA_DIR`) → `AttributeError` latente.

Esta tarea:
1. Añade `ExtractConfig`, `SignalConfig`, extiende `TsfelConfig` (sin prefijo `tsfel_`).
2. Añade `FLOW_VERSION = "1.0.0"`.
3. Elimina todas las constantes planas tuneables.
4. Actualiza cada referencia en `src/data/*`.

`FULL_GPS_BY_YEAR`, `FULL_DRIVERS_BY_YEAR` y `TEST_GPS_BY_YEAR` se conservan a nivel de módulo (datos largos, no son configuración).

### Steps

- [x] **Step 1.1: Reescribir `src/config.py` con la nueva estructura**

Reemplaza el contenido completo del fichero por (manteniendo `FULL_GPS_BY_YEAR`, `FULL_DRIVERS_BY_YEAR` y `TEST_GPS_BY_YEAR` con su contenido actual):

```python
"""Configuracion del proyecto.

Edita este fichero para controlar que datos se cargan y que fases se ejecutan.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


FLOW_VERSION = "1.0.0"


@dataclass
class PathConfig:
    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[1]
    )

    def __post_init__(self):
        self.cache_dir = self.project_root / "cache"
        self.data_dir = self.project_root / "data"
        self.raw_data_dir = self.data_dir / "raw"
        self.interim_data_dir = self.data_dir / "interim"
        self.processed_data_dir = self.data_dir / "processed"
        self.artifacts_dir = self.data_dir / "artifacts"
        self.feature_selection_dir = self.artifacts_dir / "feature_selection"
        self.models_dir = self.artifacts_dir / "models"
        self.evaluation_dir = self.artifacts_dir / "evaluation"
        self.anomaly_dir = self.artifacts_dir / "anomaly"


@dataclass
class PipelineConfig:
    run_extract_phase: bool = False
    run_build_base_phase: bool = False
    run_tsfel_selection_phase: bool = True
    run_build_final_phase: bool = False
    run_train_phase: bool = False
    run_evaluation_phase: bool = False
    run_inspect_anomaly_phase: bool = False


# Diccionarios de calendarios y pilotos. Datos largos, no se editan vía dataclass.
FULL_GPS_BY_YEAR = {
    # ... (mantener exactamente el contenido actual de líneas 53-178) ...
}

TEST_GPS_BY_YEAR = {
    # ... (mantener líneas 181-187) ...
}

FULL_DRIVERS_BY_YEAR = {
    # ... (mantener líneas 189-307) ...
}


@dataclass
class ExtractConfig:
    run_mode: str = "COMPLETO"          # "PRUEBA" | "COMPLETO"
    session_type: str = "R"
    clean_track_status: str = "1"
    years: list = field(default_factory=lambda: [2021, 2022, 2023, 2024, 2025])
    gps_by_year: dict = field(default_factory=lambda: FULL_GPS_BY_YEAR)
    drivers_by_year: dict = field(default_factory=lambda: FULL_DRIVERS_BY_YEAR)
    use_small_sample: bool = False
    max_laps_per_driver: Optional[int] = None

    def __post_init__(self):
        if self.run_mode == "PRUEBA":
            self.gps_by_year = TEST_GPS_BY_YEAR
            self.use_small_sample = True
            self.max_laps_per_driver = 6
        elif self.run_mode != "COMPLETO":
            raise ValueError("run_mode must be 'PRUEBA' or 'COMPLETO'.")


@dataclass
class SignalConfig:
    sample_rate_hz: int = 1
    target_seconds: int = 1
    rolling_window_seconds: int = 5


@dataclass
class TsfelConfig:
    window_seconds: int = 5
    step: int = 1
    input_columns: list = field(
        default_factory=lambda: ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]
    )
    selection_max_laps: int = 40
    max_nan_ratio: float = 0.20
    correlation_threshold: float = 0.90
    max_features: int = 30
    min_mutual_info: float = 0.0005


@dataclass
class TrainConfig:
    target_column: str = "y_delta_d_1s"
    test_lap_ratio: float = 0.20
    random_state: int = 42
    train_max_rows: Optional[int] = 30_000
    test_max_rows: Optional[int] = 10_000
    cv_max_rows: Optional[int] = 10_000
    cv_n_splits: int = 5
    random_forest_n_estimators: int = 250
    random_forest_max_depth: int = 18
    random_forest_max_samples: Optional[int] = 30_000
    random_forest_n_jobs: int = 1
    decision_tree_max_depth: int = 12
    run_cv: bool = True
    run_optuna: bool = True
    run_anomaly_detection: bool = True


@dataclass
class OptunaConfig:
    models: list = field(
        default_factory=lambda: [
            "RandomForest",
            "HistGradientBoostingRegressor",
            "XGBoost",
            "LightGBM",
        ]
    )
    n_trials: int = 5
    timeout_per_model: int = 600


@dataclass
class AnomalyConfig:
    model_name: str = "best"
    score_type: str = "absolute_residual"
    threshold_method: str = "quantile"
    threshold_quantile: float = 0.99
    score_batch_rows: int = 50_000
    score_write_rows: int = 100_000
    top_n: int = 50
    plots_top_laps: int = 10
    time_sort_columns: list = field(
        default_factory=lambda: ["Year", "GP", "Driver", "LapUID", "SampleInLap"]
    )
    use_adwin: bool = True
    adwin_delta: float = 0.002
    adwin_clock: int = 32
    use_kswin: bool = False
    kswin_alpha: float = 0.005
    kswin_window_size: int = 100
    kswin_stat_size: int = 30
    use_pagehinkley: bool = False
    pagehinkley_min_instances: int = 30
    pagehinkley_delta: float = 0.005
    pagehinkley_threshold: float = 50.0


paths = PathConfig()
pipeline = PipelineConfig()
extract = ExtractConfig()
signal = SignalConfig()
train = TrainConfig()
tsfel = TsfelConfig()
optuna = OptunaConfig()
anomaly = AnomalyConfig()
```

> **Importante:** copia el contenido literal de `FULL_GPS_BY_YEAR`, `TEST_GPS_BY_YEAR` y `FULL_DRIVERS_BY_YEAR` desde `src/config.py` actual antes de reescribir. No los inventes.

- [x] **Step 1.2: Actualizar `src/data/data_pipeline.py`**

Tres cambios:

```python
# Línea 196: dentro de obtener_columnas_entrada_tsfel
return [
    column for column in config.tsfel.input_columns if column in lap_data.columns
]
```

```python
# Líneas 301-302: dentro de extraer_variables_tsfel_por_vuelta
window_size = int(config.signal.sample_rate_hz * config.tsfel.window_seconds)
step_size = int(config.tsfel.step)
```

```python
# Línea 327: dentro de la llamada a tsfel.time_series_features_extractor
fs=config.signal.sample_rate_hz,
```

- [x] **Step 1.3: Actualizar `src/data/extract_data.py`**

Cambios:

```python
# Línea 9-13: arreglar import roto (apunta a un módulo inexistente)
from src.data.data_pipeline import (
    TELEMETRY_COLUMNS,
    es_vuelta_limpia,
    unir_meteorologia_en_vuelta,
)
```

```python
# Línea 76: dentro de obtener_vueltas_limpias_por_piloto
clean_mask = driver_laps.apply(
    lambda lap_row: es_vuelta_limpia(lap_row, config.extract.clean_track_status),
    axis=1,
)
```

```python
# Líneas 81-82
if config.extract.use_small_sample and config.extract.max_laps_per_driver is not None:
    clean_laps = clean_laps.head(config.extract.max_laps_per_driver)
```

```python
# Línea 96: dentro de extraer_telemetria_vuelta
resample_rule = _construir_regla_remuestreo(config.signal.sample_rate_hz)
```

```python
# Línea 240: dentro de ejecutar_extraccion
print(f"Modo de extraccion: {config.extract.run_mode}")
```

```python
# Líneas 258-261
for year in config.extract.years:
    try:
        grand_prix_list = config.extract.gps_by_year[year]
        driver_list = config.extract.drivers_by_year[year]
```

```python
# Líneas 267-275
print(f"Cargando sesion: {year} {grand_prix} ({config.extract.session_type})")
try:
    session = fastf1.get_session(year, grand_prix, config.extract.session_type)
    session.load()
except Exception as error:
    print(
        f"Sesion descartada: {year} {grand_prix} ({config.extract.session_type}) -> {error}"
    )
    continue
```

```python
# Línea 287-289: arreglar el config.RAW_DATA_DIR roto
output_file = (
    config.paths.raw_data_dir
    / f"{year}_{grand_prix_tag}_{driver}_{config.extract.session_type}.parquet"
)
```

- [x] **Step 1.4: Actualizar `src/data/build_dataset.py`**

```python
# Línea 14-20: import block
from src import config
from src.data.data_pipeline import (
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
    anadir_columna_objetivo,
    extraer_variables_tsfel_por_vuelta,
)
```

```python
# Líneas 270-283: dentro de construir_datos_base_vuelta
lap_with_target = anadir_columna_objetivo(
    lap_data_sorted,
    sample_rate_hz=config.signal.sample_rate_hz,
    target_seconds=config.signal.target_seconds,
)
lap_with_physics = anadir_variables_fisicas(
    lap_with_target,
    sample_rate_hz=config.signal.sample_rate_hz,
)
lap_with_rolling = anadir_variables_ventana_movil(
    lap_with_physics,
    sample_rate_hz=config.signal.sample_rate_hz,
    window_seconds=config.signal.rolling_window_seconds,
)

lap_ready = lap_with_rolling.dropna(subset=[config.train.target_column])
```

```python
# Línea 332: dentro de construir_dataset_base
raw_files = listar_archivos_parquet(config.paths.raw_data_dir)
if not raw_files:
    print(f"No se encontraron parquet raw en {config.paths.raw_data_dir}")
```

- [x] **Step 1.5: Actualizar `src/data/feature_selection_tsfel.py`**

Eliminar el prefijo `tsfel_` redundante en cada acceso:

```python
# Línea 38-41
if len(lap_ids) <= max_laps:
    selected_laps = lap_ids
else:
    selected_laps = lap_ids.sample(max_laps, random_state=config.train.random_state)
```

```python
# Línea 112: dentro de limpiar_matriz_variables
keep_nan = nan_ratio[nan_ratio <= config.tsfel.max_nan_ratio].index
```

```python
# Líneas 209-211: dentro de ejecutar_seleccion_tsfel
sample_data = muestrear_vueltas(
    base_data,
    config.tsfel.selection_max_laps,
)
```

```python
# Líneas 226-233
ranking, selected = seleccionar_por_mi_y_correlacion(
    tsfel_features,
    target,
    max_features=config.tsfel.max_features,
    corr_threshold=config.tsfel.correlation_threshold,
    min_mi=config.tsfel.min_mutual_info,
    candidate_multiplier=5,
)
```

```python
# Líneas 240-242
candidates_count = int(
    len(
        ranking[ranking["mutual_information"] >= config.tsfel.min_mutual_info]
    )
)
```

- [x] **Step 1.6: Verificar que no quedan referencias a constantes planas**

Comando:

```bash
cd /home/sergio/TFG/f1-timeseries-tfg
grep -rEn 'config\.(SAMPLE_RATE_HZ|TARGET_SECONDS|ROLLING_WINDOW_SECONDS|TARGET_COLUMN|RAW_DATA_DIR|YEARS|RUN_MODE|GPS_BY_YEAR|DRIVERS_BY_YEAR|SESSION_TYPE|USE_SMALL_SAMPLE|MAX_LAPS_PER_DRIVER|CLEAN_TRACK_STATUS|TSFEL_WINDOW_SECONDS|TSFEL_STEP|TSFEL_INPUT_COLUMNS|tsfel_max_features|tsfel_correlation_threshold|tsfel_min_mutual_info|tsfel_max_nan_ratio|tsfel_selection_max_laps|RANDOM_STATE)\b' src/ main.py
```

Esperado: **sin output** (no quedan referencias). Si aparece algún match, corrígelo antes de continuar.

- [x] **Step 1.7: Verificar sintaxis e imports principales**

```bash
uv run python -m py_compile src/config.py src/data/data_pipeline.py src/data/extract_data.py src/data/build_dataset.py src/data/feature_selection_tsfel.py
uv run python -c "from src import config; print(config.FLOW_VERSION); print(config.signal.sample_rate_hz)"
```

Esperado: compila sin errores e imprime `1.0.0` y `1`.

- [x] **Step 1.8: Verificar pipeline arranca sin AttributeError (PRUEBA mode)**

Activar temporalmente `RUN_MODE = "PRUEBA"` en `config.py` y todas las fases excepto las pesadas:

```python
# Editar config.py temporalmente: ExtractConfig.run_mode = "PRUEBA"
# Editar PipelineConfig: solo run_build_base_phase = True (asume que data/raw/ existe)
```

Si `data/raw/` no tiene parquets, activar también `run_extract_phase = True` (extraerá pocas vueltas en PRUEBA).

```bash
uv run python main.py
```

Esperado: ejecuta sin `AttributeError`. Revertir los flags antes de seguir.

- [x] **Step 1.9: Revisión antes de continuar**

```bash
git diff -- src/config.py src/data/data_pipeline.py src/data/extract_data.py src/data/build_dataset.py src/data/feature_selection_tsfel.py
```

Revisar el diff con el usuario. Si el usuario pide commit:

```bash
git add src/config.py src/data/data_pipeline.py src/data/extract_data.py src/data/build_dataset.py src/data/feature_selection_tsfel.py
git commit -m "refactor: consolidar config en dataclasses y añadir FLOW_VERSION"
```

---

## Task 2: Crear `src/data/parquet_io.py`

**Files:**
- Create: `src/data/parquet_io.py`
- Modify: `src/data/build_dataset.py:1-29`

### Contexto

`_EscritorParquetPorBloques`, `_iterar_vueltas_desde_parquet` y `_combinar_partes_vuelta` viven en `build_dataset.py` pero son infraestructura de I/O que pertenece a otra responsabilidad. Cuerpos intactos.

### Steps

- [x] **Step 2.1: Crear `src/data/parquet_io.py`**

Mover **íntegramente** las clases/funciones desde `src/data/build_dataset.py:31-191` al nuevo fichero. Cabecera del nuevo módulo:

```python
"""Lectura y escritura incremental de parquet por bloques de vuelta."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.utils import asegurar_directorios

PARQUET_READ_BATCH_ROWS = 50_000
PARQUET_WRITE_BATCH_ROWS = 25_000


# clase _EscritorParquetPorBloques  (cuerpo idéntico)
# función _combinar_partes_vuelta  (cuerpo idéntico)
# función _iterar_vueltas_desde_parquet  (cuerpo idéntico)
```

> Nota: `PARQUET_READ_BATCH_ROWS` y `PARQUET_WRITE_BATCH_ROWS` se mueven aquí. `GC_INTERVAL_LAPS` se queda en `build_dataset.py` (es de orquestación, no de I/O).

- [x] **Step 2.2: Actualizar `src/data/build_dataset.py` para importar desde el nuevo módulo**

```python
# Cabecera de imports (líneas 1-29)
"""Constructores de datasets para la fase 2 y la fase 4."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import tsfel

from src import config
from src.data.data_pipeline import (
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
    anadir_columna_objetivo,
    extraer_variables_tsfel_por_vuelta,
)
from src.data.parquet_io import _EscritorParquetPorBloques, _iterar_vueltas_desde_parquet
from src.utils import asegurar_directorios, listar_archivos_parquet, imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SELECTED_TSFEL_FILE = config.paths.feature_selection_dir / "selected_tsfel_features.json"
GC_INTERVAL_LAPS = 200
```

Borrar las definiciones de `_EscritorParquetPorBloques`, `_combinar_partes_vuelta`, `_iterar_vueltas_desde_parquet` y las constantes `PARQUET_READ_BATCH_ROWS`, `PARQUET_WRITE_BATCH_ROWS` que ahora viven en `parquet_io.py`.

- [x] **Step 2.3: Verificar sintaxis e imports**

```bash
uv run python -m py_compile src/data/parquet_io.py src/data/build_dataset.py
uv run python -c "from src.data.parquet_io import _EscritorParquetPorBloques, _iterar_vueltas_desde_parquet; print('parquet_io import ok')"
```

Esperado: imprime `parquet_io import ok`.

- [x] **Step 2.4: Revisión antes de continuar**

```bash
git diff -- src/data/parquet_io.py src/data/build_dataset.py
```

Si el usuario pide commit:

```bash
git add src/data/parquet_io.py src/data/build_dataset.py
git commit -m "refactor: extraer escritor lector parquet a parquet_io"
```

---

## Task 3: Crear `src/data/cleaning.py`

**Files:**
- Create: `src/data/cleaning.py`
- Modify: `src/data/data_pipeline.py:13-22,40-88`
- Modify: `src/data/build_dataset.py:194-256`
- Modify: `src/data/extract_data.py:9-13`

### Contexto

Mover normalizaciones y merge de meteo a un módulo único `cleaning.py`. Cuerpos intactos.

### Steps

- [x] **Step 3.1: Crear `src/data/cleaning.py`**

```python
"""Normalizaciones de tipos/valores faltantes y merge meteorológico."""

from __future__ import annotations

import pandas as pd

WEATHER_COLUMNS = [
    "Time",
    "AirTemp",
    "Humidity",
    "Pressure",
    "Rainfall",
    "TrackTemp",
    "WindDirection",
    "WindSpeed",
]


# Mover desde data_pipeline.py:61-88 (cuerpo intacto):
def unir_meteorologia_en_vuelta(...):
    ...


# Mover desde build_dataset.py:194-223 (cuerpo intacto):
def normalizar_serie_binaria(...):
    ...


# Mover desde build_dataset.py:226-256 (cuerpo intacto):
def normalizar_tipos_y_valores_faltantes(...):
    ...
```

- [x] **Step 3.2: Borrar las funciones movidas en sus ubicaciones originales**

En `src/data/data_pipeline.py`:
- Borrar la constante `WEATHER_COLUMNS` (líneas 13-22).
- Borrar la función `unir_meteorologia_en_vuelta` (líneas 61-88).

En `src/data/build_dataset.py`:
- Borrar `normalizar_serie_binaria` (líneas 194-223).
- Borrar `normalizar_tipos_y_valores_faltantes` (líneas 226-256).

- [x] **Step 3.3: Actualizar imports**

`src/data/extract_data.py:9-13`:

```python
from src.data.data_pipeline import TELEMETRY_COLUMNS, es_vuelta_limpia
from src.data.cleaning import unir_meteorologia_en_vuelta
```

`src/data/build_dataset.py` (añadir al bloque de imports):

```python
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
```

> `normalizar_serie_binaria` solo se usa internamente desde `normalizar_tipos_y_valores_faltantes`, así que no necesita exportarse fuera de `cleaning.py`.

- [x] **Step 3.4: Verificar sintaxis e imports**

```bash
uv run python -m py_compile src/data/cleaning.py src/data/data_pipeline.py src/data/build_dataset.py src/data/extract_data.py
uv run python -c "from src.data.cleaning import unir_meteorologia_en_vuelta, normalizar_tipos_y_valores_faltantes; print('cleaning import ok')"
```

- [x] **Step 3.5: Revisión antes de continuar**

```bash
git diff -- src/data/cleaning.py src/data/data_pipeline.py src/data/build_dataset.py src/data/extract_data.py
```

Si el usuario pide commit:

```bash
git add src/data/cleaning.py src/data/data_pipeline.py src/data/build_dataset.py src/data/extract_data.py
git commit -m "refactor: agrupar normalizaciones y merge meteo en cleaning"
```

---

## Task 4: Crear `src/data/features.py` (target + físicas + rolling + TSFEL)

**Files:**
- Create: `src/data/features.py`
- Modify: `src/data/data_pipeline.py` (queda casi vacío tras esta tarea)
- Modify: `src/data/build_dataset.py:14-20`
- Modify: `src/data/feature_selection_tsfel.py:13`

### Contexto

Las funciones que **añaden columnas a una vuelta** se concentran en un único `features.py`. Incluye target, físicas, rolling y la extracción TSFEL completa (con sus 4 helpers privados). **Cuerpos intactos**.

### Steps

- [x] **Step 4.1: Crear `src/data/features.py`**

Estructura:

```python
"""Funciones que añaden columnas a una vuelta: target, físicas, rolling y TSFEL.

Las funciones TSFEL conservan su lógica original y solo se mueven aquí para
agrupar todas las features bajo un único módulo.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import tsfel

from src import config


# ---- Target -------------------------------------------------------------
# (cuerpo idéntico al de data_pipeline.py:91-109)
def anadir_columna_objetivo(...):
    ...


# ---- Variables físicas --------------------------------------------------
# (cuerpo idéntico al de data_pipeline.py:112-136)
def anadir_variables_fisicas(...):
    ...


# ---- Rolling features ---------------------------------------------------
# (cuerpo idéntico al de data_pipeline.py:139-183)
def anadir_variables_ventana_movil(...):
    ...


# ---- TSFEL --------------------------------------------------------------
# (cuerpos idénticos a los de data_pipeline.py:186-342)
def obtener_columnas_entrada_tsfel(...):
    ...


def preparar_tabla_entrada_tsfel(...):
    ...


def filtrar_columnas_tsfel_seleccionadas(...):
    ...


def _filtrar_configuracion_tsfel_a_variables_seleccionadas(...):
    ...


def extraer_variables_tsfel_por_vuelta(...):
    ...
```

Mover el contenido **literalmente**. No tocar lógica ni nombres.

- [x] **Step 4.2: Vaciar `src/data/data_pipeline.py`**

Tras mover lo anterior, el módulo solo conserva `TELEMETRY_COLUMNS` y `es_vuelta_limpia`. Resultado:

```python
"""Restos pendientes de mover en tareas posteriores. Se eliminará al final."""

from __future__ import annotations

import pandas as pd


TELEMETRY_COLUMNS = [
    "Time",
    "SessionTime",
    "Date",
    "Speed",
    "RPM",
    "Throttle",
    "Brake",
    "DRS",
    "nGear",
    "X",
    "Y",
    "Distance",
]


def es_vuelta_limpia(lap_row: pd.Series, clean_track_status: str) -> bool:
    """Comprueba si una vuelta cumple las reglas de limpieza del proyecto."""
    is_accurate = bool(lap_row.get("IsAccurate", True))
    has_no_pit = pd.isna(lap_row.get("PitInTime")) and pd.isna(
        lap_row.get("PitOutTime")
    )
    is_not_deleted = not bool(lap_row.get("Deleted", False))
    track_status = str(lap_row.get("TrackStatus", clean_track_status))
    has_green_flag = track_status == str(clean_track_status)

    return is_accurate and has_no_pit and is_not_deleted and has_green_flag
```

- [x] **Step 4.3: Actualizar imports**

`src/data/build_dataset.py:14-20`:

```python
from src.data.features import (
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
    anadir_columna_objetivo,
    extraer_variables_tsfel_por_vuelta,
)
```

`src/data/feature_selection_tsfel.py:13`:

```python
from src.data.features import extraer_variables_tsfel_por_vuelta
```

- [x] **Step 4.4: Verificar sintaxis, imports y ejecución parcial si hay datos**

```bash
uv run python -m py_compile src/data/features.py src/data/data_pipeline.py src/data/build_dataset.py src/data/feature_selection_tsfel.py
uv run python -c "from src.data.features import extraer_variables_tsfel_por_vuelta; print('features import ok')"
```

Si `data/interim/base_dataset.parquet` existe, ejecutar también las fases 3 y 4 con `RUN_MODE = "PRUEBA"`:

```bash
# Activar en config.py: run_tsfel_selection_phase = True, run_build_final_phase = True
uv run python main.py
```

Esperado: produce `final_dataset.parquet` y `selected_tsfel_features.json` sin errores. Revertir flags antes de seguir.

- [x] **Step 4.5: Revisión antes de continuar**

```bash
git diff -- src/data/features.py src/data/data_pipeline.py src/data/build_dataset.py src/data/feature_selection_tsfel.py
```

Si el usuario pide commit:

```bash
git add src/data/features.py src/data/data_pipeline.py src/data/build_dataset.py src/data/feature_selection_tsfel.py
git commit -m "refactor: unificar target fisicas rolling y TSFEL en features"
```

---

## Task 5: Crear `src/data/laps.py` y eliminar `data_pipeline.py`

**Files:**
- Create: `src/data/laps.py`
- Modify: `src/data/extract_data.py:9-13`
- Delete: `src/data/data_pipeline.py`

### Contexto

`es_vuelta_limpia` es lo último que queda en `data_pipeline.py`. `TELEMETRY_COLUMNS` se traslada a `extract_data.py` (donde es la única usuaria real). Tras esta tarea, `data_pipeline.py` desaparece.

### Steps

- [x] **Step 5.1: Crear `src/data/laps.py`**

```python
"""Reglas a nivel de vuelta (limpieza, criterios de aceptación)."""

from __future__ import annotations

import pandas as pd


def es_vuelta_limpia(lap_row: pd.Series, clean_track_status: str) -> bool:
    """Comprueba si una vuelta cumple las reglas de limpieza del proyecto.

    Por qué: descartamos vueltas con safety car, bandera roja, pit-in/out o
    marcadas como imprecisas. Su dinámica no es la del ritmo de carrera, así
    que entrenar con ellas degrada el modelo.
    """
    is_accurate = bool(lap_row.get("IsAccurate", True))
    has_no_pit = pd.isna(lap_row.get("PitInTime")) and pd.isna(
        lap_row.get("PitOutTime")
    )
    is_not_deleted = not bool(lap_row.get("Deleted", False))
    track_status = str(lap_row.get("TrackStatus", clean_track_status))
    has_green_flag = track_status == str(clean_track_status)

    return is_accurate and has_no_pit and is_not_deleted and has_green_flag
```

- [x] **Step 5.2: Mover `TELEMETRY_COLUMNS` a `src/data/extract_data.py`**

Añadir al inicio del módulo (tras los imports):

```python
TELEMETRY_COLUMNS = [
    "Time",
    "SessionTime",
    "Date",
    "Speed",
    "RPM",
    "Throttle",
    "Brake",
    "DRS",
    "nGear",
    "X",
    "Y",
    "Distance",
]
```

Cambiar el bloque de imports (líneas 9-13) a:

```python
from src.data.cleaning import unir_meteorologia_en_vuelta
from src.data.laps import es_vuelta_limpia
```

- [x] **Step 5.3: Eliminar `src/data/data_pipeline.py`**

```bash
git rm src/data/data_pipeline.py
```

- [x] **Step 5.4: Verificar que no hay imports residuales del módulo eliminado**

```bash
grep -rEn 'from src\.data\.data_pipeline|from src\.data_extraction' src/ main.py tests/
```

Esperado: **sin output**.

- [x] **Step 5.5: Verificar sintaxis e imports**

```bash
uv run python -m py_compile src/data/laps.py src/data/extract_data.py
uv run python -c "from src.data.laps import es_vuelta_limpia; print('laps import ok')"
```

- [x] **Step 5.6: Revisión antes de continuar**

```bash
git diff -- src/data/laps.py src/data/extract_data.py
```

Si el usuario pide commit:

```bash
git add src/data/laps.py src/data/extract_data.py
git commit -m "refactor: extraer es_vuelta_limpia a laps y eliminar data_pipeline"
```

---

## Task 6: Renombrar runners y partir `build_dataset.py`

**Files:**
- Rename: `src/data/extract_data.py` → `src/data/extraction.py`
- Rename: `src/data/feature_selection_tsfel.py` → `src/data/feature_selection.py`
- Create: `src/data/build_base.py`
- Create: `src/data/build_final.py`
- Delete: `src/data/build_dataset.py`
- Modify: `main.py`

### Steps

- [x] **Step 6.1: Renombrar `extract_data.py` → `extraction.py`**

```bash
git mv src/data/extract_data.py src/data/extraction.py
```

Sin cambios de contenido en este step.

- [x] **Step 6.2: Renombrar `feature_selection_tsfel.py` → `feature_selection.py`**

```bash
git mv src/data/feature_selection_tsfel.py src/data/feature_selection.py
```

- [x] **Step 6.3: Crear `src/data/build_base.py`**

Mover desde `build_dataset.py` lo que toca a la fase 2:

```python
"""Fase 2: construye el dataset base (target + físicas + rolling) por bloques."""

from __future__ import annotations

import gc
from pathlib import Path

import pandas as pd

from src import config
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
from src.data.features import (
    anadir_columna_objetivo,
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
)
from src.data.parquet_io import _EscritorParquetPorBloques
from src.utils import imprimir_fase, listar_archivos_parquet

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
GC_INTERVAL_LAPS = 200


# Mover íntegros, sin cambios de cuerpo:
#   construir_datos_base_vuelta  (build_dataset.py:259-286)
#   procesar_archivo_raw         (build_dataset.py:289-318)
#   construir_dataset_base       (build_dataset.py:321-357)


if __name__ == "__main__":
    construir_dataset_base()
```

- [x] **Step 6.4: Crear `src/data/build_final.py`**

Mover desde `build_dataset.py` lo que toca a la fase 4:

```python
"""Fase 4: añade variables TSFEL al dataset base y guarda el dataset final."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import tsfel

from src import config
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
from src.data.features import extraer_variables_tsfel_por_vuelta
from src.data.parquet_io import _EscritorParquetPorBloques, _iterar_vueltas_desde_parquet
from src.utils import imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
GC_INTERVAL_LAPS = 200


# Mover íntegros, sin cambios de cuerpo:
#   cargar_variables_tsfel_seleccionadas  (build_dataset.py:360-382)
#   construir_datos_finales_vuelta        (build_dataset.py:385-407)
#   construir_dataset_final               (build_dataset.py:410-465)


if __name__ == "__main__":
    construir_dataset_final()
```

- [x] **Step 6.5: Eliminar `src/data/build_dataset.py`**

```bash
git rm src/data/build_dataset.py
```

- [x] **Step 6.6: Actualizar `main.py`**

Sustituir las líneas 13-26 por:

```python
    if config.pipeline.run_extract_phase:
        from src.data.extraction import ejecutar_extraccion

        ejecutar_extraccion()

    if config.pipeline.run_build_base_phase:
        from src.data.build_base import construir_dataset_base

        construir_dataset_base()

    if config.pipeline.run_tsfel_selection_phase:
        from src.data.feature_selection import ejecutar_seleccion_tsfel

        ejecutar_seleccion_tsfel()

    if config.pipeline.run_build_final_phase:
        from src.data.build_final import construir_dataset_final

        construir_dataset_final()
```

- [x] **Step 6.7: Limpiar imports residuales**

Buscar referencias a los nombres antiguos:

```bash
grep -rEn 'from src\.data\.(extract_data|build_dataset|feature_selection_tsfel)|src\.data_extraction' src/ main.py tests/
```

Esperado: **sin output**.

- [x] **Step 6.8: Ejecutar pipeline completo (PRUEBA mode)**

Activar en `config.py`:

```python
extract = ExtractConfig(run_mode="PRUEBA")
pipeline = PipelineConfig(
    run_extract_phase=True,
    run_build_base_phase=True,
    run_tsfel_selection_phase=True,
    run_build_final_phase=True,
)
```

```bash
uv run python main.py
```

Esperado: las cuatro fases corren sin error y producen `data/raw/*.parquet`, `data/interim/base_dataset.parquet`, `data/artifacts/feature_selection/selected_tsfel_features.json`, `data/processed/final_dataset.parquet`. Revertir flags antes de seguir.

- [x] **Step 6.9: Verificar sintaxis e imports**

```bash
uv run python -m py_compile src/data/extraction.py src/data/feature_selection.py src/data/build_base.py src/data/build_final.py main.py
uv run python -c "from src.data.build_base import construir_dataset_base; from src.data.build_final import construir_dataset_final; print('split runners import ok')"
```

- [x] **Step 6.10: Revisión antes de continuar**

```bash
git diff -- src/data/extraction.py src/data/feature_selection.py src/data/build_base.py src/data/build_final.py main.py
```

Si el usuario pide commit:

```bash
git add src/data/extraction.py src/data/feature_selection.py src/data/build_base.py src/data/build_final.py main.py
git commit -m "refactor: renombrar runners y partir build_dataset"
```

---

## Task 7: Trazabilidad (prints) y JSONs `meta`

**Files:**
- Create: `src/data/_summary.py` (helper compartido para escribir JSONs con `meta`)
- Modify: `src/data/extraction.py` (Fase 1)
- Modify: `src/data/build_base.py` (Fase 2)
- Modify: `src/data/feature_selection.py` (Fase 3)
- Modify: `src/data/build_final.py` (Fase 4)

### Contexto

Hasta aquí el comportamiento observable no cambia. Esta tarea añade los únicos cambios visibles: prints estructurados y nuevos JSONs `extraction_summary.json`, `base_dataset_summary.json`, `final_dataset_summary.json`. `feature_selection_summary.json` ya existe; se le añade el bloque `meta`.

### Steps

- [x] **Step 7.1: Crear `src/data/_summary.py`**

```python
"""Helper para escribir JSONs de resumen con metadatos (flow_version, snapshot)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from src import config


def construir_meta(phase: str, scopes: list[str]) -> dict[str, Any]:
    """Construye el bloque `meta` con flow_version, timestamp y snapshot de config.

    `scopes` son los nombres de los dataclass relevantes para esa fase
    ("extract", "signal", "tsfel", "train", ...). Solo esos se incluyen en el
    snapshot para no inflar el JSON con configuración irrelevante.
    """
    snapshot: dict[str, Any] = {}
    for scope in scopes:
        instance = getattr(config, scope)
        snapshot[scope] = _serializable(asdict(instance))

    return {
        "flow_version": config.FLOW_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "phase": phase,
        "config_snapshot": snapshot,
    }


def escribir_resumen(path: Path, phase: str, scopes: list[str], body: dict[str, Any]) -> None:
    """Escribe un JSON con `meta` al inicio y el cuerpo aportado por la fase."""
    payload = {"meta": construir_meta(phase, scopes), **body}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=str)


def _serializable(value: Any) -> Any:
    """Convierte rutas y otros tipos no-JSON a string."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serializable(v) for v in value]
    return value
```

- [x] **Step 7.2: Añadir trazabilidad y `extraction_summary.json` a la Fase 1**

Modificar `src/data/extraction.py::ejecutar_extraccion`. Cambios:

```python
# Al inicio, tras imprimir_fase
from src.data._summary import escribir_resumen

print(f"flow_version: {config.FLOW_VERSION}")
print(
    f"Parámetros: years={config.extract.years} | "
    f"session={config.extract.session_type} | "
    f"sample_rate_hz={config.signal.sample_rate_hz} | "
    f"max_laps_per_driver={config.extract.max_laps_per_driver}"
)
```

```python
# Recolectar contadores (añadir antes del bucle):
sessions_loaded = 0
sessions_skipped = 0
missing_columns: dict[str, int] = {}  # columna -> sesiones donde faltaba
```

```python
# En el except del session.load(): incrementar sessions_skipped += 1
# En el caso exitoso: sessions_loaded += 1
# Tras extraer telemetría de cada vuelta, comprobar columnas faltantes
# respecto a TELEMETRY_COLUMNS y agregar al diccionario.
```

```python
# Al final, antes del print "Extraccion terminada":
summary_path = config.paths.artifacts_dir / "extraction_summary.json"
escribir_resumen(
    summary_path,
    phase="extraction",
    scopes=["extract", "signal"],
    body={
        "total_rows": total_rows,
        "total_laps": total_laps,
        "sessions_loaded": sessions_loaded,
        "sessions_skipped": sessions_skipped,
        "missing_columns_per_session": missing_columns,
    },
)
print(f"Resumen guardado: {summary_path}")
```

- [x] **Step 7.3: Añadir trazabilidad y `base_dataset_summary.json` a la Fase 2**

Modificar `src/data/build_base.py`:

```python
# Al inicio de construir_dataset_base, tras imprimir_fase:
from src.data._summary import escribir_resumen

print(f"flow_version: {config.FLOW_VERSION}")
print(
    f"Parámetros: sample_rate_hz={config.signal.sample_rate_hz} | "
    f"target_seconds={config.signal.target_seconds} | "
    f"rolling_window_seconds={config.signal.rolling_window_seconds}"
)
```

```python
# Cambiar procesar_archivo_raw para que devuelva (laps_processed, laps_skipped_target_nan, laps_skipped_exception):
def procesar_archivo_raw(raw_file: Path, writer) -> tuple[int, int, int]:
    processed_laps = 0
    skipped_target_nan = 0
    skipped_exception = 0
    raw_data = pd.read_parquet(raw_file)

    for lap_uid, lap_data in raw_data.groupby("LapUID", sort=False):
        if lap_data.empty:
            continue

        try:
            processed_lap = construir_datos_base_vuelta(lap_data)
        except Exception as error:
            print(f"  Vuelta {lap_uid} descartada ({error})")
            skipped_exception += 1
            continue

        if processed_lap.empty:
            skipped_target_nan += 1
            continue

        writer.escribir(processed_lap)
        processed_laps += 1

    return processed_laps, skipped_target_nan, skipped_exception
```

```python
# En construir_dataset_base, agregar contadores y escribir resumen al final:
total_processed_laps = 0
total_skipped_target_nan = 0
total_skipped_exception = 0
columns_seen: list[str] = []

# (en el bucle)
processed, skipped_nan, skipped_exc = procesar_archivo_raw(raw_file, writer)
total_processed_laps += processed
total_skipped_target_nan += skipped_nan
total_skipped_exception += skipped_exc

# Tras finalizar:
if BASE_DATASET_FILE.exists():
    sample = pd.read_parquet(BASE_DATASET_FILE).head(1)
    columns_seen = sample.columns.tolist()

summary_path = config.paths.artifacts_dir / "base_dataset_summary.json"
escribir_resumen(
    summary_path,
    phase="build_base",
    scopes=["signal", "train"],
    body={
        "rows": writer.rows_written,
        "laps_processed": total_processed_laps,
        "laps_skipped_target_nan": total_skipped_target_nan,
        "laps_skipped_exception": total_skipped_exception,
        "columns": columns_seen,
        "n_columns": len(columns_seen),
    },
)
print(f"Resumen guardado: {summary_path}")
```

- [x] **Step 7.4: Reforzar trazabilidad y añadir `meta` a la Fase 3**

Modificar `src/data/feature_selection.py`:

```python
# Al inicio de ejecutar_seleccion_tsfel, tras imprimir_fase:
print(f"flow_version: {config.FLOW_VERSION}")
print(
    f"Parámetros: window_seconds={config.tsfel.window_seconds} | "
    f"step={config.tsfel.step} | max_features={config.tsfel.max_features} | "
    f"corr_threshold={config.tsfel.correlation_threshold} | "
    f"min_mi={config.tsfel.min_mutual_info} | "
    f"max_nan_ratio={config.tsfel.max_nan_ratio}"
)
```

Cambiar `limpiar_matriz_variables` para imprimir el desglose:

```python
def limpiar_matriz_variables(features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    initial_columns = len(features.columns)
    print(f"TSFEL columnas iniciales: {initial_columns}")

    nan_ratio = features.isna().mean()
    keep_nan = nan_ratio[nan_ratio <= config.tsfel.max_nan_ratio].index
    features = features[keep_nan]
    print(f"Tras filtro NaN (>{config.tsfel.max_nan_ratio*100:.0f}%): {len(features.columns)}")

    nunique = features.nunique(dropna=False)
    keep_non_constant = nunique[nunique > 1].index
    features = features[keep_non_constant]
    print(f"Tras filtro constantes: {len(features.columns)}")

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True))
    features = features.fillna(0)

    summary = {
        "initial_tsfel_columns": initial_columns,
        "after_nan_filter": len(keep_nan),
        "after_constant_filter": len(features.columns),
    }
    return features, summary
```

Reemplazar la escritura del JSON al final por el helper:

```python
# Líneas 244-254 original: sustituir por
from src.data._summary import escribir_resumen

body = {
    "sample_rows": int(len(sample_data)),
    "sample_laps": int(sample_data["LapUID"].nunique()),
    "clean_summary": clean_summary,
    "candidates_after_min_mi": candidates_count,
    "selected_features": int(len(selected)),
    "selected_feature_names": selected,
}
escribir_resumen(SUMMARY_FILE, phase="feature_selection", scopes=["signal", "tsfel"], body=body)
print(f"Resumen guardado: {SUMMARY_FILE}")
```

> Nota: `selected_tsfel_features.json` se mantiene como **lista plana**. Solo `feature_selection_summary.json` lleva `meta`.

- [x] **Step 7.5: Añadir trazabilidad y `final_dataset_summary.json` a la Fase 4**

Modificar `src/data/build_final.py::construir_dataset_final`:

```python
# Al inicio, tras imprimir_fase:
from src.data._summary import escribir_resumen

print(f"flow_version: {config.FLOW_VERSION}")
print(
    f"Parámetros: window_seconds={config.tsfel.window_seconds} | "
    f"step={config.tsfel.step} | sample_rate_hz={config.signal.sample_rate_hz}"
)

selected_features = cargar_variables_tsfel_seleccionadas()
n_selected = len(selected_features) if selected_features else None
print(f"TSFEL features aplicadas: {n_selected if n_selected is not None else '(todas)'}")
```

```python
# Tras el bucle de vueltas, antes de retornar:
final_columns: list[str] = []
if FINAL_DATASET_FILE.exists():
    sample = pd.read_parquet(FINAL_DATASET_FILE).head(1)
    final_columns = sample.columns.tolist()

base_columns: list[str] = []
if BASE_DATASET_FILE.exists():
    base_sample = pd.read_parquet(BASE_DATASET_FILE).head(1)
    base_columns = base_sample.columns.tolist()

# nº de columnas TSFEL aplicadas = columnas del final - columnas del base
n_tsfel_columns = max(0, len(final_columns) - len(base_columns))

summary_path = config.paths.artifacts_dir / "final_dataset_summary.json"
escribir_resumen(
    summary_path,
    phase="build_final",
    scopes=["signal", "tsfel"],
    body={
        "rows": writer.rows_written,
        "laps_processed": processed_laps,
        "n_columns": len(final_columns),
        "n_tsfel_columns": n_tsfel_columns,
        "tsfel_features_applied": selected_features if selected_features else "all",
    },
)
print(f"Resumen guardado: {summary_path}")
```

- [x] **Step 7.6: Ejecutar pipeline completo (PRUEBA mode)**

```bash
# config.py: extract = ExtractConfig(run_mode="PRUEBA"), las 4 run_*_phase activas
uv run python main.py
```

Esperado:
- Stdout muestra `flow_version: 1.0.0` al inicio de cada fase.
- Stdout muestra el desglose de filtros TSFEL en Fase 3.
- Existen los 4 JSONs:
  - `data/artifacts/extraction_summary.json`
  - `data/artifacts/base_dataset_summary.json`
  - `data/artifacts/feature_selection/feature_selection_summary.json`
  - `data/artifacts/final_dataset_summary.json`
- Cada uno tiene un bloque `meta` con `flow_version`, `generated_at`, `phase`, `config_snapshot`.

Inspeccionar:

```bash
python -c "import json; print(json.load(open('data/artifacts/extraction_summary.json'))['meta'])"
python -c "import json; print(json.load(open('data/artifacts/base_dataset_summary.json'))['meta'])"
python -c "import json; print(json.load(open('data/artifacts/final_dataset_summary.json'))['meta'])"
```

- [x] **Step 7.7: Verificar sintaxis e imports**

```bash
uv run python -m py_compile src/data/_summary.py src/data/extraction.py src/data/build_base.py src/data/feature_selection.py src/data/build_final.py
uv run python -c "from src.data._summary import construir_meta; print(construir_meta('check', ['signal'])['flow_version'])"
```

- [x] **Step 7.8: Revisión antes de continuar**

```bash
git diff -- src/data/_summary.py src/data/extraction.py src/data/build_base.py src/data/feature_selection.py src/data/build_final.py
```

Si el usuario pide commit:

```bash
git add src/data/_summary.py src/data/extraction.py src/data/build_base.py src/data/feature_selection.py src/data/build_final.py
git commit -m "refactor: anadir trazabilidad y JSONs meta"
```

---

## Task 8: Pasada de docstrings y formato

**Files:**
- Modify: `src/data/extraction.py`
- Modify: `src/data/build_base.py`
- Modify: `src/data/build_final.py`
- Modify: `src/data/feature_selection.py`
- Modify: `src/data/features.py`
- Modify: `src/data/cleaning.py`
- Modify: `src/data/parquet_io.py`
- Modify: `src/data/laps.py`
- Modify: `src/data/_summary.py`

### Contexto

Aplicar política de docstrings (sección 6 de la spec):
- Una línea por defecto.
- Bloque "Por qué" solo en runners y funciones con decisión metodológica (ej. `seleccionar_por_mi_y_correlacion`, `anadir_columna_objetivo`, `unir_meteorologia_en_vuelta`, `extraer_variables_tsfel_por_vuelta`, `construir_datos_base_vuelta`, `cargar_variables_tsfel_seleccionadas`).
- Quitar bloques "Recibe / Devuelve" repetitivos en helpers triviales.
- Comentarios inline solo donde el porqué no es obvio.

### Steps

- [x] **Step 8.1: Pasada por `features.py`**

- En las cabeceras `Recibe:` / `Devuelve:` puramente repetitivas (mayoría), reducir a una línea.
- Añadir bloque "Por qué" en `anadir_columna_objetivo` (justificar shift hacia el futuro y descarte de NaN al final de cada vuelta).
- Añadir bloque "Por qué" en `extraer_variables_tsfel_por_vuelta` (alineación de índices, dominio statistical, overlap = 1 − step/window).

Ejemplo de antes/después:

```python
# Antes:
def _construir_regla_remuestreo(sample_rate_hz: int) -> str:
    """Convierte una frecuencia en Hz en una regla de resample para pandas.

    Recibe:
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.

    Devuelve:
        Una cadena con el resultado.
    """
    ...

# Después:
def _construir_regla_remuestreo(sample_rate_hz: int) -> str:
    """Convierte una frecuencia en Hz en una regla de resample para pandas (`'1000ms'`)."""
    ...
```

- [x] **Step 8.2: Pasada por `cleaning.py`, `parquet_io.py`, `laps.py`, `_summary.py`**

Misma política. Una línea por defecto. Bloque "Por qué" en `unir_meteorologia_en_vuelta` (`direction="backward"` evita leakage temporal) y en `_EscritorParquetPorBloques` (porqué del fichero `.tmp` y promoción atómica).

- [x] **Step 8.3: Pasada por `extraction.py`, `build_base.py`, `build_final.py`, `feature_selection.py`**

Estos son runners. Mantener un bloque "Por qué" cuando aporte (descarte de vueltas, criterios de limpieza, política del umbral). Una línea para los helpers internos.

- [x] **Step 8.4: Formatear con black**

```bash
uv run black src/data/
```

- [x] **Step 8.5: Verificar formato, sintaxis y pipeline**

```bash
uv run python -m py_compile src/data/*.py
```

```bash
# config.py: PRUEBA, 4 fases activas
uv run python main.py
```

Esperado: pipeline corre sin error.

- [x] **Step 8.6: Revisión antes de continuar**

```bash
git diff -- src/data/
```

Si el usuario pide commit:

```bash
git add src/data/
git commit -m "refactor: simplificar docstrings de data"
```

---

## Task 9: Actualizar `README.md`

**Files:**
- Modify: `README.md`

### Contexto

CLAUDE.md exige actualizar `README.md` cuando cambia la estructura del pipeline. Esta tarea documenta la nueva organización y la convención `flow_version`.

### Steps

- [x] **Step 9.1: Localizar la sección de estructura en `README.md`**

```bash
grep -n -E "src/data|estructura|pipeline" README.md
```

Identificar la sección a sustituir/extender.

- [x] **Step 9.2: Sustituir o añadir la sección "Estructura de `src/data/`"**

Insertar (o reemplazar la versión antigua) con:

```markdown
### Estructura de `src/data/`

| Fichero | Responsabilidad |
|---|---|
| `extraction.py` | Fase 1. Carga sesiones FastF1, resamplea telemetría a 1 Hz y persiste raw parquet por piloto. |
| `laps.py` | Reglas a nivel de vuelta (`es_vuelta_limpia`). |
| `cleaning.py` | Normalización de tipos/valores faltantes y merge meteorológico. |
| `features.py` | Target (`y_delta_d_1s`), variables físicas, rolling y extracción TSFEL. |
| `build_base.py` | Fase 2. Construye el dataset base (target + físicas + rolling) por bloques. |
| `feature_selection.py` | Fase 3. Selecciona variables TSFEL con MI + filtro de correlación. |
| `build_final.py` | Fase 4. Aplica TSFEL al dataset base y persiste el dataset final. |
| `parquet_io.py` | Escritura/lectura incremental de parquet por bloques de vuelta. |
| `_summary.py` | Helper para escribir JSONs de resumen con `meta` (flow_version, snapshot). |

### `flow_version`

Constante en `src/config.py` (`FLOW_VERSION = "1.0.0"`). Se incrementa cuando cambia algo metodológico (frecuencia, target, ventanas, criterios de limpieza, política de selección de features). Se incluye en cada JSON de resumen para que los artefactos sean trazables.
```

- [x] **Step 9.3: Revisión antes de continuar**

```bash
git diff -- README.md
```

Si el usuario pide commit:

```bash
git add README.md
git commit -m "docs: documentar nueva estructura de data"
```

---

## Verificación final

Tras completar las 10 tareas:

```bash
# Sin referencias a la organización antigua
grep -rEn 'src\.data\.(data_pipeline|extract_data|build_dataset|feature_selection_tsfel)|src\.data_extraction' src/ main.py tests/

# Sin constantes planas residuales en config
grep -rEn 'config\.(SAMPLE_RATE_HZ|TARGET_SECONDS|ROLLING_WINDOW_SECONDS|TARGET_COLUMN|RAW_DATA_DIR|YEARS|RUN_MODE|GPS_BY_YEAR|DRIVERS_BY_YEAR|SESSION_TYPE|USE_SMALL_SAMPLE|MAX_LAPS_PER_DRIVER|CLEAN_TRACK_STATUS|TSFEL_WINDOW_SECONDS|TSFEL_STEP|TSFEL_INPUT_COLUMNS)' src/ main.py

# Sintaxis de los módulos refactorizados
uv run python -m py_compile src/data/*.py main.py src/config.py

# Pipeline completo en PRUEBA
# (config.py con run_mode="PRUEBA" y las 4 run_*_phase activas)
uv run python main.py

# Comprobar artefactos producidos
ls -la data/artifacts/extraction_summary.json data/artifacts/base_dataset_summary.json data/artifacts/feature_selection/feature_selection_summary.json data/artifacts/final_dataset_summary.json
```

Esperado: greps sin output, sintaxis correcta, pipeline corre, los 4 JSONs existen y tienen bloque `meta`.
