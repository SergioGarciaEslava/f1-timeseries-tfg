# Auditoría de ML Pipeline y Dashboard — Plan de ejecución

> Estado: items críticos C1-C6 ya aplicados (ver historial del README).
> Alcance de este documento: tareas restantes detalladas para que otro agente las ejecute sin contexto previo.
> Fuera de alcance: la consolidación de `_EscritorParquet*` queda pospuesta por decisión del usuario.

Cada tarea incluye: objetivo, ficheros y líneas, código antes/después y pasos de verificación. Aplicar en el orden listado dentro de cada bloque. Tras cada tarea completada, ejecutar:

```bash
uv run python -m unittest
uv run black <fichero_modificado>
```

No hacer commits hasta el final de cada bloque (T-, S-, L-).

---

## Bloque T — Issues metodológicos

### T1. Documentar limitación de ADWIN sobre stream heterogéneo

**Objetivo:** dejar constancia honesta de que `drift_events.json` no representa concept drift puro, porque ADWIN se alimenta de un stream que mezcla circuitos, pilotos y temporadas.

**Sin cambio de código.** Solo edición de `README.md`.

**Acción:**

1. Abrir `README.md`, sección "Limitaciones" (alrededor de la línea 586).
2. Añadir como nuevo bullet (mantener estilo conciso del resto):

   ```markdown
   - ADWIN se ejecuta sobre un stream ordenado por `Year, GP, Driver, LapUID, SampleInLap`. Cada frontera de contexto introduce un cambio de distribución que el detector marca como drift. `drift_events.json` debe interpretarse como mezcla de cambios de contexto y posible drift, no como concept drift puro.
   ```

3. Confirmar que el bullet aparece tras el de "KSWIN y PageHinkley" para mantener todo lo de drift junto.

**Verificación:** `grep -n "ADWIN" README.md` debe devolver al menos una línea en la sección de Limitaciones.

---

### T2. Documentar limitación del umbral de anomalía global

**Objetivo:** dejar explícito que `threshold_quantile=0.99` calculado sobre todo el train no se adapta al contexto (curva lenta vs recta rápida).

**Sin cambio de código.** Solo edición de `README.md`.

**Acción:**

1. En `README.md`, sección "Limitaciones", añadir bullet:

   ```markdown
   - El umbral de anomalía es global: se calcula como cuantil 0.99 sobre los residuos de train sin diferenciar contexto. En zonas de baja velocidad el error absoluto es naturalmente menor, así que el threshold único sobre-flaggea anomalías en secciones complejas (curvas, frenadas) e infra-flaggealas en secciones simples (rectas largas).
   ```

**Verificación:** `grep -n "umbral.*global\|threshold.*global" README.md`.

---

### T3. Verificar que CV y Optuna CV usan el mismo subset (assert)

**Objetivo:** la auditoría original sospechaba que CV de validación y CV de Optuna podían recibir subsets distintos. La revisión muestra que `muestrear_vueltas_por_ano` es determinista y ambas llamadas reciben el mismo `train_meta`, así que el subset es idéntico. Esta tarea solo añade una verificación explícita y un log para que el invariante quede documentado en código.

**Ficheros y líneas:** `src/train/train_baseline.py:148-150`.

**Estado actual:**

```python
    if config.train.run_optuna:
        cv_laps, cv_rows = muestrear_vueltas_por_ano(
            train_meta, config.train.cv_max_rows, "optuna-cv"
        )
        print(f"Optuna CV: {len(cv_laps)} vueltas, ~{cv_rows:,} filas")
```

**Acción:** justo antes de la línea 148, capturar el subset de CV de validación si está disponible y aserir igualdad con el de Optuna. La forma más sencilla es exponer las `cv_laps` de `validar_con_group_kfold` y compararlas. Como esa función actualmente no las devuelve, se hace una verificación independiente:

1. En `src/train/train_baseline.py`, dentro de `ejecutar_entrenamiento`, justo después del bloque CV (línea ~144) y antes del bloque Optuna (línea ~146), añadir:

   ```python
   cv_subset_laps: list[str] | None = None
   if config.train.run_cv:
       cv_subset_laps, _ = muestrear_vueltas_por_ano(
           train_meta, config.train.cv_max_rows, "cv-check"
       )
   ```

2. Dentro del bloque `if config.train.run_optuna:` (justo tras obtener `cv_laps`), añadir:

   ```python
       if cv_subset_laps is not None:
           assert sorted(cv_laps) == sorted(cv_subset_laps), (
               "El subset de CV usado por Optuna difiere del de la validación CV. "
               "Revisa muestrear_vueltas_por_ano y los seeds."
           )
   ```

**Verificación:** ejecutar entrenamiento con `train.run_cv = True` y `train.run_optuna = True`. El assert no debe disparar. Si lo hace, el invariante se ha roto y hay que investigar antes de seguir.

---

### T4. Documentar split train/test sin orden temporal

**Objetivo:** la sección "Limitaciones" del README ya menciona parcialmente que la validación es por `LapUID` pero no temporal. Hay que dejar explícito que `train_test_split` usa `shuffle=True` y mezcla años.

**Sin cambio de código.**

**Acción:**

1. En `README.md` → "Limitaciones", localizar el bullet:

   ```markdown
   - La validación sigue agrupada por vuelta, pero no modela todavía una separación temporal estricta por temporada o evento.
   ```

2. Reemplazarlo por:

   ```markdown
   - La validación sigue agrupada por vuelta (`LapUID`), pero el split usa `train_test_split(shuffle=True)`: vueltas de 2025 pueden quedar en train y vueltas de 2021 en test. No simula "predecir carreras futuras a partir de pasadas", solo "predecir vueltas no vistas". Una separación temporal estricta queda como mejora futura.
   ```

**Verificación:** `grep -n "shuffle=True\|temporal" README.md` debe encontrar la nueva redacción.

---

### T5. `ffill` selectivo por tipo de señal

**Objetivo:** evitar que un sensor binario o discreto caído arrastre el último valor real durante varias muestras. Aplicar `ffill` solo a columnas continuas.

**Fichero:** `src/data/cleaning.py`, función `normalizar_tipos_y_valores_faltantes` (líneas 81-111).

**Estado actual (línea 90):**

```python
    normalized_data = data.copy().ffill()
```

**Estado objetivo:** aplicar `ffill` exclusivamente a columnas continuas; las binarias/discretas se rellenan en su rama específica más abajo (que ya existe en líneas 92-109).

**Acción:**

1. Reemplazar la línea 90 por:

   ```python
       normalized_data = data.copy()

       continuous_signals = [
           "Speed",
           "RPM",
           "Throttle",
           "X",
           "Y",
           "Distance",
           "Acceleration",
           "AngleChange",
           "AirTemp",
           "Humidity",
           "Pressure",
           "TrackTemp",
           "WindDirection",
           "WindSpeed",
       ]
       continuous_present = [
           column for column in continuous_signals if column in normalized_data.columns
       ]
       if continuous_present:
           normalized_data[continuous_present] = normalized_data[
               continuous_present
           ].ffill()
   ```

2. El resto de la función (líneas 92-111) se mantiene tal cual: `Rainfall` se normaliza como binario, las numéricas se rellenan con `0`, las `object` con `"Unknown"`, las `bool` con `False`. Para señales discretas como `Brake`, `DRS`, `nGear`, ya entran en la rama de numéricas con `fillna(0)` (sentinel explícito), que es exactamente lo deseado tras este fix.

**Verificación:**

1. Crear/regenerar un dataset base pequeño (modo PRUEBA) y cargar `data/interim/base_dataset.parquet`.
2. Confirmar que no hay NaN en columnas continuas: `df[continuous_present].isna().sum().sum() == 0`.
3. Confirmar que `Brake`, `DRS`, `nGear` están todas en `{0, 1, ...}` enteros, sin valores arrastrados de muestras anteriores.

---

### T6. `assert` en alineamiento TSFEL

**Objetivo:** prevenir truncado silencioso si en el futuro se cambia `step_size` y la longitud restante no divide.

**Fichero:** `src/data/features.py`, líneas 265-268.

**Estado actual:**

```python
    aligned_index = lap_data.index[
        window_size - 1 : window_size - 1 + step_size * len(tsfel_data) : step_size
    ]
    tsfel_data.index = aligned_index
    return filtrar_columnas_tsfel_seleccionadas(tsfel_data, selected_features)
```

**Acción:** insertar entre `aligned_index = ...` y `tsfel_data.index = aligned_index` el assert:

```python
    assert len(aligned_index) == len(tsfel_data), (
        "Alineamiento TSFEL truncado: revisar window_size/step_size "
        f"(esperado {len(tsfel_data)}, obtenido {len(aligned_index)})."
    )
```

**Verificación:** ejecutar `pipeline.run_build_final_phase = True` con un subconjunto pequeño. El assert no debe disparar con `step_size=1` actual. Si dispara, indica que la lógica TSFEL ya no produce filas alineables y hay que revisar antes de continuar.

---

## Bloque S — Simplificación (código muerto y sobreingeniería)

### S1. Borrar `panel_anomalia` y aliases muertos

**Objetivo:** eliminar funciones no usadas en ningún sitio del proyecto.

**Ficheros:**

- `src/dashboard/components.py` líneas 135-185 (`header` y `panel_anomalia`).
- `src/dashboard/selectors.py` líneas 69-70 (`seleccionar_contexto = filtros_horizontales`).

**Acción:**

1. **Antes de borrar nada**, verificar que no hay imports externos:

   ```bash
   grep -rn "panel_anomalia\|seleccionar_contexto\|components\.header" \
       /home/sergio/TFG/f1-timeseries-tfg --include="*.py" \
       | grep -v __pycache__
   ```

   Solo deben aparecer las definiciones internas en `components.py` y `selectors.py`. Si hay otros call sites, **detener y reportar**.

2. En `src/dashboard/components.py`:
   - Borrar de la línea 135 (`# Alias para compatibilidad`) hasta la línea 185 inclusive (cierre de `panel_anomalia`). Eso elimina `header` (alias) y `panel_anomalia` (función completa).
   - Mantener `severity_badge` (líneas 140-144), que sí se usa.

3. En `src/dashboard/selectors.py`:
   - Borrar las líneas 69-70:
     ```python
     # Alias para compatibilidad con imports existentes
     seleccionar_contexto = filtros_horizontales
     ```

**Verificación:**

```bash
uv run python -c "from src.dashboard import components, selectors"
uv run streamlit run app.py    # arranque sin errores
```

---

### S2. Eliminar `DashboardPaths`/`DEFAULT_PATHS` y consumir `config.paths.*`

**Objetivo:** retirar una abstracción que duplica `config.paths` con paths hardcodeados.

**Fichero principal:** `src/dashboard/data.py`.

**Mapeo de propiedades de `DashboardPaths` → `config.paths`:**

- `paths.artifacts_dir` → `config.paths.artifacts_dir`
- `paths.anomaly_dir` → `config.paths.anomaly_dir`
- `paths.explainability_dir` → `config.paths.artifacts_dir / "explainability"` (no existe en `PathConfig`; ver paso 1).
- `paths.models_dir` → `config.paths.models_dir`
- `paths.processed_dir` → `config.paths.processed_data_dir`

**Acción:**

1. **Añadir `explainability_dir` a `PathConfig`** en `src/config/config.py`, dentro de `__post_init__` (junto a `anomaly_dir`):

   ```python
           self.explainability_dir = self.artifacts_dir / "explainability"
   ```

   Documentar la nueva ruta también en la sección "Rutas" del README (tabla `PathConfig`).

2. En `src/dashboard/data.py`:
   - Borrar las líneas 5-7 (imports `dataclass`, `Path`) si dejan de usarse después del refactor. `Path` puede seguir siendo necesario en firmas de funciones; comprobar tras los siguientes pasos.
   - Borrar la dataclass `DashboardPaths` completa (líneas 17-44).
   - Borrar `DEFAULT_PATHS = DashboardPaths()` (línea 44).

3. En todas las funciones del módulo (`cargar_thresholds`, `cargar_anomaly_scores`, `cargar_anomaly_by_lap`, `cargar_top_anomalous_samples`, `cargar_model_metrics`, `cargar_model_metadata`, `cargar_shap_summary`, `cargar_shap_global`, `cargar_shap_local`, `cargar_telemetria_vuelta`, `cargar_telemetria_vuelta_referencia`):

   - Quitar el parámetro `paths: DashboardPaths = DEFAULT_PATHS` de la firma.
   - Reemplazar usos de `paths.X` por `config.paths.X` según el mapeo de arriba.

   Ejemplo para `cargar_thresholds`:

   ```python
   # antes
   def cargar_thresholds(paths: DashboardPaths = DEFAULT_PATHS) -> dict[str, Any]:
       return _leer_json(paths.anomaly_dir / "thresholds.json")

   # después
   def cargar_thresholds() -> dict[str, Any]:
       return _leer_json(config.paths.anomaly_dir / "thresholds.json")
   ```

   Ejemplo para `cargar_telemetria_vuelta`:

   ```python
   # antes
   def cargar_telemetria_vuelta(
       lap_uid: str, paths: DashboardPaths = DEFAULT_PATHS
   ) -> pd.DataFrame:
       path = paths.processed_dir / "final_dataset.parquet"

   # después
   def cargar_telemetria_vuelta(lap_uid: str) -> pd.DataFrame:
       path = config.paths.processed_data_dir / "final_dataset.parquet"
   ```

4. En llamadas anidadas (`cargar_anomaly_scores` llama a `cargar_thresholds`, `cargar_telemetria_vuelta_referencia` llama a `cargar_telemetria_vuelta`), quitar el argumento `paths`. Verificar con grep:

   ```bash
   grep -n "paths=" /home/sergio/TFG/f1-timeseries-tfg/src/dashboard/data.py
   ```

   No debe quedar ningún `paths=...` ni `paths: DashboardPaths`.

5. Buscar usos de `DashboardPaths` o `DEFAULT_PATHS` desde fuera de `data.py`:

   ```bash
   grep -rn "DashboardPaths\|DEFAULT_PATHS" /home/sergio/TFG/f1-timeseries-tfg/src \
       /home/sergio/TFG/f1-timeseries-tfg/app.py --include="*.py" | grep -v __pycache__
   ```

   No debe devolver nada tras el refactor.

**Verificación:**

```bash
uv run python -m unittest
uv run streamlit run app.py    # carga inicial sin error
```

---

### S3. Eliminar `TRAIN_YEARS` y los condicionales muertos

**Objetivo:** `config.TRAIN_YEARS` no existe en ninguna dataclass del config, por lo que `getattr(config, "TRAIN_YEARS", None)` siempre devuelve `None` y todas las ramas que dependen de él son código muerto.

**Fichero:** `src/train/data_loading.py`.

**Acción:**

1. Borrar la línea 22:

   ```python
   TRAIN_YEARS = getattr(config, "TRAIN_YEARS", None)
   ```

2. En `obtener_filtros_dataset` (líneas 26-37), borrar las líneas 32-33:

   ```python
       if TRAIN_YEARS:
           filters.append(("Year", "in", list(TRAIN_YEARS)))
   ```

3. En `guardar_informacion_division` (línea 128), borrar la entrada:

   ```python
           "train_years": list(TRAIN_YEARS) if TRAIN_YEARS else None,
   ```

4. Tras estos borrados, `obtener_filtros_dataset` queda con un solo condicional. Simplificar si se quiere a:

   ```python
   def obtener_filtros_dataset(
       lap_ids: list[str] | None = None,
   ) -> list[tuple[str, str, object]] | None:
       """Construye filtros parquet para el subconjunto pedido."""
       if not lap_ids:
           return None
       return [("LapUID", "in", lap_ids)]
   ```

**Verificación:**

```bash
grep -n "TRAIN_YEARS\|train_years" /home/sergio/TFG/f1-timeseries-tfg/src/train/data_loading.py
# No debe devolver resultados.
uv run python -m unittest
```

Confirmar también que `data/artifacts/train_test_laps.json` ya no contiene la clave `"train_years"` tras la próxima ejecución de entrenamiento.

---

### S4. Eliminar el bloque `try/except sys.path`

**Objetivo:** retirar un hack que solo se justificaba si se ejecutaba el script directamente, no bajo `uv run`.

**Fichero:** `src/train/inspect_anomalies.py`, líneas 9-21.

**Estado actual:**

```python
import pyarrow.parquet as pq
from pathlib import Path
import sys

try:
    from src.config import config
    from src.utils import asegurar_directorios, imprimir_fase, crear_nombre_seguro
except ModuleNotFoundError:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.config import config
    from src.utils import asegurar_directorios, imprimir_fase, crear_nombre_seguro

matplotlib.use("Agg")
```

**Acción:** dejar el bloque como:

```python
import pyarrow.parquet as pq

from src.config import config
from src.utils import asegurar_directorios, imprimir_fase, crear_nombre_seguro

matplotlib.use("Agg")
```

Nótese: se eliminan los imports `from pathlib import Path` y `import sys` si no se usan en otra parte del módulo. Verificar antes de borrar:

```bash
grep -n "^Path\|[^a-z]Path(\|sys\." /home/sergio/TFG/f1-timeseries-tfg/src/train/inspect_anomalies.py
```

Si `Path` o `sys` aparecen en el resto del fichero, mantener su import.

**Verificación:**

```bash
uv run python -m unittest
# Activar inspect_anomalies y ejecutar end-to-end con datos pequeños:
# pipeline.run_inspect_anomaly_phase = True (y resto False)
uv run python main.py
```

---

### S5. Borrar el CSS muerto de la barra de sectores HTML

**Objetivo:** eliminar reglas CSS que ningún componente del dashboard usa (la barra de sectores se renderiza con Plotly).

**Fichero:** `src/dashboard/styles.py`, líneas 178-212.

**Acción:**

1. Verificar que las clases no se usan en ningún sitio:

   ```bash
   grep -rn "sector-bar\|sector-indicator" \
       /home/sergio/TFG/f1-timeseries-tfg/src \
       /home/sergio/TFG/f1-timeseries-tfg/app.py --include="*.py" | grep -v __pycache__
   ```

   Solo debería aparecer en `styles.py`. Si hay usos, **detener**.

2. Borrar las líneas 178-212 inclusive (desde `.sector-bar-container {{` hasta `}}` final del bloque `.sector-indicator`).

3. Comprobar que no queda una coma o regla suelta que rompa el bloque CSS contenedor: abrir el fichero y verificar que la siguiente regla (`.kpi-hero` en línea 213) sigue bien anclada al template.

**Verificación:** abrir el dashboard y comprobar que renderiza igual que antes (la barra de sectores ya era Plotly, no debe cambiar nada visible).

---

### S6. Consolidar `SEVERITY_ORDER` y `SEVERITY_RANK` en una única constante

**Objetivo:** una sola fuente de verdad para el rank de severidades.

**Estado actual:**

- `src/dashboard/styles.py:3`: `SEVERITY_ORDER = {"normal": 0, "warning": 1, "high": 2}` (no se importa desde ningún sitio externo).
- `src/train/detect_anomalies.py:43`: `SEVERITY_RANK = {"normal": 0, "warning": 1, "high": 2}` (se usa en líneas 223 y 278 del propio módulo).

Verificar usos antes de tocar:

```bash
grep -rn "SEVERITY_ORDER\|SEVERITY_RANK" /home/sergio/TFG/f1-timeseries-tfg/src --include="*.py"
```

Resultado esperado: `SEVERITY_ORDER` aparece solo en `styles.py:3` (huérfano). `SEVERITY_RANK` se usa en `detect_anomalies.py`. Hay además usos in-line del mismo dict literal en `dashboard/data.py:185, 318, 359, 422` y en `dashboard/components.py` (revisar).

**Acción:**

1. Borrar `SEVERITY_ORDER = {...}` de `src/dashboard/styles.py:3`.
2. **No** mover `SEVERITY_RANK` fuera de `detect_anomalies.py` (no compensa crear un módulo de constantes solo para esto). Mantener la definición ahí y, si algún módulo del dashboard necesita el rank en el futuro, importarlo:

   ```python
   from src.train.detect_anomalies import SEVERITY_RANK
   ```

3. Opcional (si se quiere reducir más duplicación): los literales `{"normal": 0, "warning": 1, "high": 2}` en `dashboard/data.py:185, 318, 359, 422` pueden reemplazarse por un import de `SEVERITY_RANK`. **Solo si no introduce un import circular** (`detect_anomalies` no importa de `dashboard/data`). Verificar antes:

   ```bash
   grep -n "from src.dashboard" /home/sergio/TFG/f1-timeseries-tfg/src/train/detect_anomalies.py
   ```

   Si está limpio, hacer el import en `dashboard/data.py`.

**Verificación:**

```bash
grep -rn "SEVERITY_ORDER" /home/sergio/TFG/f1-timeseries-tfg/src --include="*.py"
# No debe devolver resultados.
uv run python -m unittest
```

---

### S7. Inline `_empty(columns)`

**Objetivo:** retirar un wrapper trivial usado en un único call site.

**Fichero:** `src/dashboard/data.py`.

**Estado actual:**

- Definición en líneas 119-120.
- Call sites: `data.py:128`, `data.py:180` (otro uso). Verificar:

  ```bash
  grep -n "_empty(" /home/sergio/TFG/f1-timeseries-tfg/src/dashboard/data.py
  ```

**Acción:**

1. Reemplazar cada `_empty(<cols>)` por `pd.DataFrame(columns=<cols>)`.
2. Borrar la definición:

   ```python
   def _empty(columns: list[str]) -> pd.DataFrame:
       return pd.DataFrame(columns=columns)
   ```

**Verificación:**

```bash
grep -n "_empty" /home/sergio/TFG/f1-timeseries-tfg/src/dashboard/data.py
# No debe devolver resultados.
uv run python -m unittest
```

---

### S8. Mover `FLOW_VERSION` a `PipelineConfig`

**Objetivo:** alinear `FLOW_VERSION` con el resto del config (todo vive en dataclasses, salvo esta constante suelta).

**Fichero:** `src/config/config.py`.

**Estado actual:**

- Línea 10: `FLOW_VERSION = "1.0.0"` como módulo-level.
- Usos: `_summary.py:22`, `feature_selection.py:243`, `build_base_dataset.py:82`, `build_final_dataset.py:68`, `extraction.py:260`. Todos como `config.FLOW_VERSION`.

**Acción:**

1. En `src/config/config.py`:
   - Borrar la línea 10: `FLOW_VERSION = "1.0.0"`.
   - Añadir un campo en `PipelineConfig` (alrededor de línea 33). Suponiendo que la dataclass actualmente empieza con `run_extract_phase: bool = False`, insertar **al inicio** de los campos:

     ```python
     @dataclass
     class PipelineConfig:
         flow_version: str = "1.0.0"
         run_extract_phase: bool = False
         # ... resto sin cambios
     ```

2. Actualizar los 5 call sites de `config.FLOW_VERSION` a `config.pipeline.flow_version`:

   - `src/data/_summary.py:22`
   - `src/data/feature_selection.py:243`
   - `src/data/build_base_dataset.py:82`
   - `src/data/build_final_dataset.py:68`
   - `src/data/extraction.py:260`

   Sustitución global segura:

   ```bash
   grep -rln "config\.FLOW_VERSION" /home/sergio/TFG/f1-timeseries-tfg/src \
       | xargs sed -i 's/config\.FLOW_VERSION/config.pipeline.flow_version/g'
   ```

3. Actualizar el README, sección "`flow_version`" (alrededor de la línea 129):

   ```markdown
   `flow_version` vive en `config.pipeline` (`src/config/config.py`). Se incluye en los JSONs de resumen para que cada artefacto sea trazable a una versión metodológica concreta.
   ```

**Verificación:**

```bash
grep -rn "FLOW_VERSION\|config\.FLOW_VERSION" /home/sergio/TFG/f1-timeseries-tfg/src --include="*.py"
# Solo debe aparecer la nueva forma config.pipeline.flow_version (si acaso).
uv run python -m unittest
uv run python main.py    # con run_extract_phase=False y otra fase activada que imprima flow_version
```

El `print(f"flow_version: ...")` debe seguir mostrando `1.0.0`.

---

## Bloque L — Legibilidad

### L1. Limpieza de docstrings redundantes

**Objetivo:** eliminar docstrings tipo "Recibe:/Devuelve:" que repiten el nombre y la firma sin aportar contexto. Política alineada con `.claude/CLAUDE.md`: docstrings solo cuando el porqué no es obvio.

**Reglas para esta tarea:**

- Si el nombre y los tipos de la firma ya describen completamente la función → **eliminar** el docstring.
- Si la función toma decisiones no triviales (umbrales, clasificación, fallback, decisión metodológica) → **reducir a una línea** que explique el porqué de esa decisión (no la firma).

**Lista de funciones a tocar:**

| Fichero | Función | Líneas docstring | Acción |
|---|---|---|---|
| `src/train/detect_anomalies.py` | `_a_valor_json` | 48-54 | Eliminar docstring. |
| `src/train/detect_anomalies.py` | `_guardar_json` | 69-76 | Eliminar docstring. |
| `src/train/detect_anomalies.py` | `calcular_umbral` | 406-416 | Reducir a 1 línea: porqué del cuantil sobre train. |
| `src/train/detect_anomalies.py` | `clasificar_severidad` | 434-442 | Reducir a 1 línea: cómo se mapean cuantiles a `normal/warning/high`. |
| `src/train/detect_anomalies.py` | `puntuar_dataset_completo` | 457-465 | Reducir a 1 línea sobre por qué se puntúa todo el dataset (incluye train) y se etiqueta con `split`. |
| `src/train/detect_anomalies.py` | `construir_detectores_drift` | 474-482 | Reducir a 1 línea: por qué KSWIN y PageHinkley quedan tras flag. |
| `src/data/features.py` | `anadir_variables_ventana_movil` | 71-79 | Reducir a 1 línea sobre la decisión de `min_periods=1` (tras C3) y por qué no se hace drop. |
| `src/data/cleaning.py` | `unir_meteorologia_en_vuelta` | 22-29 | Eliminar docstring. |
| `src/data/cleaning.py` | `normalizar_serie_binaria` | 50-56 | Eliminar docstring. |
| `src/data/cleaning.py` | `normalizar_tipos_y_valores_faltantes` | 82-88 | Reducir a 1 línea sobre por qué se normaliza por dtype y no globalmente (tras T5). |

**Antes de aplicar masivamente:** comprobar que ninguna otra parte del código depende del texto exacto del docstring (poco probable, pero seguro):

```bash
grep -rn '"""Recibe:' /home/sergio/TFG/f1-timeseries-tfg/src --include="*.py"
```

Y asegurar que `__doc__` no se lee programáticamente en tests:

```bash
grep -rn "__doc__\|\.__doc__" /home/sergio/TFG/f1-timeseries-tfg --include="*.py"
```

**Acción por función:** abrir el fichero, localizar el bloque docstring y aplicar la tabla. Mantener consistente: si se elimina, no dejar una línea en blanco extra antes del primer `def` interno.

**Verificación:**

```bash
uv run python -m unittest
uv run black src/
```

---

### L2. Simplificar `normalizar_anomaly_scores`

**Objetivo:** la función actual (`src/dashboard/data.py:123-174`) tiene 10 bloques `if` consecutivos para soportar artefactos antiguos. Tras los regenerados de C1-C6, los datos en disco ya tienen el esquema completo: las ramas de fallback se vuelven dead code en operación normal, pero introducen ruido.

**Precondición:** que el pipeline se haya re-ejecutado tras C1-C6 y los parquets en `data/artifacts/anomaly/` contengan ya las columnas: `prediction_error`, `absolute_error`, `anomaly_score`, `is_anomaly`, `severity`, `threshold`, `visual_warning_threshold`. **Verificar antes de empezar:**

```bash
uv run python -c "
import pandas as pd
df = pd.read_parquet('data/artifacts/anomaly/anomaly_scores.parquet')
required = ['prediction_error','absolute_error','anomaly_score','is_anomaly','severity','threshold','visual_warning_threshold']
missing = [c for c in required if c not in df.columns]
print('missing:', missing)
print('rows:', len(df))
"
```

Si `missing` no está vacío, **detener**: regenerar primero.

**Estado actual:** ver `src/dashboard/data.py:123-174`.

**Acción:**

1. Reemplazar el cuerpo de `normalizar_anomaly_scores` por:

   ```python
   def normalizar_anomaly_scores(
       scores: pd.DataFrame, thresholds: dict[str, Any] | None = None
   ) -> pd.DataFrame:
       """Garantiza el contrato de columnas que consume el dashboard."""
       if scores.empty:
           return pd.DataFrame(columns=ANOMALY_SCORE_COLUMNS)

       result = scores.copy()
       for column in ANOMALY_SCORE_COLUMNS:
           if column not in result.columns:
               result[column] = pd.NA
       return result[ANOMALY_SCORE_COLUMNS]
   ```

2. El parámetro `thresholds` deja de usarse internamente. Mantener la firma para no romper call sites:

   ```python
   # call sites en data.py:222, 233 — pasan thresholds posicional, sigue funcionando.
   ```

3. Si hay tests que validen comportamiento de retro-compat (ramas que rellenan `prediction_error` desde `y_hat - y_true`, etc.), actualizarlos:

   ```bash
   grep -rn "normalizar_anomaly_scores" /home/sergio/TFG/f1-timeseries-tfg/tests --include="*.py"
   ```

   Si esos tests existen, decidir: o se borran (porque el contrato de retro-compat ya no aplica tras regeneración), o se mantienen y se restaura la lógica antigua. **Recomendado:** borrarlos si la cobertura es exclusiva de retro-compat.

**Verificación:**

1. `uv run python -m unittest`.
2. Lanzar el dashboard y navegar entre vueltas. Los paneles `panel_score`, `panel_telemetria`, top laps deben renderizar sin "Sin datos" inesperados.
3. Si aparecen NaN en columnas que antes se derivaban (`prediction_error`, `severity`), volver al backup y regenerar artefactos antes de aplicar este fix.

---

## Resumen ordenado de ejecución

Aplicar de arriba a abajo. Cada fila es un bloque atómico que termina con tests verdes antes de pasar al siguiente.

1. **T1, T2, T4** — solo edición del README. Sin riesgo.
2. **T3, T6** — añadir asserts. Si alguno dispara, parar.
3. **T5** — `ffill` selectivo. Regenerar `base_dataset.parquet` después.
4. **S3, S4, S7, S5** — borrar código muerto trivial.
5. **S8** — mover `FLOW_VERSION`. Cambio en 5 call sites.
6. **S6** — consolidar severidades.
7. **S2** — refactor de `DashboardPaths` (más invasivo, hacer aislado).
8. **S1** — borrar `panel_anomalia` y aliases.
9. **L1** — limpieza de docstrings.
10. **L2** — simplificar `normalizar_anomaly_scores` (después de regenerar artefactos).

Tras completar todo:

```bash
uv run python -m unittest
uv run black src/
git diff --stat        # revisión global del cambio
```

---

## No aplicar (descartado del catálogo original)

| Item original | Motivo |
|---|---|
| Crash si `final_dataset.parquet` no existe (dashboard) | YA RESUELTO en `data.py:274-275`. |
| `empty_state` inalcanzable por `setdefault` | Camino sí alcanzable cuando `anomaly_by_lap` está vacío. |
| OHE `drop_first=False` (multicolinealidad) | Sin impacto para árboles; predicciones de `LinearRegression` válidas. |
| MI inestable (k-vecinos NN) | Aceptable para TFG. |
| Selección greedy descarta features útiles | Heurística defendible. |
| Validación duplicada de cuantiles | Lógica trivial, sin bugs observables. |
| SHAP `TreeExplainer` falla con `LinearRegression` | Tras C2 el "mejor" será un árbol con alta probabilidad. Documentar y dejar. |
| No hay validation set dedicado | Aceptable para TFG. |
| Scatter sin densidad / sin ACF | Cosmético/académico. |
| `linear_scaler.joblib` mal nombrado | Renombrado opcional sin impacto. |
| `from __future__ import annotations` x23 | Cosmético. |
| Bilingüismo en nombres | Reescritura amplia sin impacto en defensa. |
| Imports lazy | Funcionalmente correcto, refactorizar puede introducir ciclos. |
| `config.py` "god config" (split por ficheros) | Refactor grande, ROI bajo. |
| Helpers JSON duplicados | Duplicación mínima. |
| Helper `reemplazar_infinitos` | Indirección sin valor. |
| Convención `_` privada inconsistente | Cosmético. |
| Mejoras dashboard 3.7-3.19 | Prescindibles para la defensa. |
| Consolidar `_EscritorParquet*` | Pospuesto explícitamente por el usuario. |
