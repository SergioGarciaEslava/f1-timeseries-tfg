# Dashboard con Backend Interactivo — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convertir el dashboard estático en un dashboard servido por un backend FastAPI local que permite cambiar umbral, cambiar modelo activo, re-puntuar y re-entrenar desde la UI, **reutilizando el código existente y sin dejar duplicado ni código muerto**.

**Architecture:** Los parquets y artefactos en disco siguen siendo la única fuente de verdad. Se consolida UN solo camino de construcción de payloads en `src/export/data.py`, que consumen tanto el exportador estático (`export_react.py`) como el nuevo backend. El backend orquesta el estado en runtime, encola una tarea pesada a la vez, reporta progreso por SSE y promociona artefactos con escritura atómica. El pipeline CLI (`main.py`) sigue funcionando sin cambios.

**Tech Stack:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, pandas, pyarrow, joblib, sklearn, `src/export/*`, `src/train/*`, unittest, React + Vite + TypeScript, EventSource.

**Relación con planes previos:** Este plan **sustituye** a `docs/superpowers/plans/2026-05-29-fastapi-dashboard-mvp.md` y `docs/superpowers/plans/2026-05-29-dynamic-backend-completo.md`. La diferencia esencial: aquellos creaban un `dashboard_service.py` que reimplementaba loaders ya existentes; este consolida primero y reutiliza. Déjalos en `docs/` como histórico, pero implementa **este**.

**Spec de referencia:** `docs/superpowers/specs/2026-06-03-requisitos-backend-interactivo-design.md` (delta de requisitos) y `docs/superpowers/specs/2026-05-24-dynamic-backend-design.md` (diseño técnico del backend).

---

## Principios de este plan (orden de prioridad del usuario)

1. **No duplicar.** Antes de crear una función en `backend/`, comprueba si ya existe en `src/export/data.py` o `src/train/detect_anomalies.py` y reutilízala.
2. **No dejar código muerto.** Cada fase termina con una verificación de que lo que sustituye queda eliminado o convertido en un único punto de uso.
3. **Simplificar.** El backend es una capa fina de orquestación; la lógica de datos vive en `src/`.
4. **UX/UI con sentido.** Los controles nuevos (umbral, modelo, re-score, re-train) viven en un panel coherente con feedback de progreso, estados deshabilitados y confirmaciones, no botones sueltos.

## Mapa de reutilización (leer antes de empezar)

| Necesidad del backend | Ya existe en | No crear nuevo |
|-----------------------|--------------|----------------|
| Leer parquet/JSON con tolerancia a fallos | `src/export/data.py::_leer_parquet`, `_leer_json` | — |
| Cargar telemetría de una vuelta por `LapUID` | `data.py::cargar_telemetria_vuelta` (se extiende con `columns`) | `export_react.get_telemetry_for_react` |
| Unir telemetría con scores | `data.py::unir_telemetria_con_scores` | reimplementación en service |
| Saneado inf/NaN → None para JSON | `export_react.clean_dataframe_for_json` (se mueve a `data.py`) | `_records` del MVP |
| Metadata de vuelta de referencia | `export_react.lookup_reference_metadata` (se mueve a `data.py`) | `_reference_metadata` del MVP |
| Cargar thresholds / scores / by_lap / shap / metrics | `data.py::cargar_*` | reimplementación |
| Umbrales sobre train + severidades | `detect_anomalies.calcular_umbrales`, `clasificar_severidad` | recálculo manual |
| Re-puntuar dataset con un modelo + escribir resúmenes | `train_baseline._ejecutar_deteccion_anomalias` + `detect_anomalies.puntuar_dataset_completo` | `rescore_with_model` desde cero |
| Cargar train laps perezosamente | `data_loading.cargar_tabla_division`, `SPLIT_INFO_FILE` | lectura ad-hoc |
| Re-entrenar | `train_baseline.ejecutar_entrenamiento` | pipeline nuevo |

---

## File Structure

**Consolidación en `src/` (Fase 1–2):**
- Modify `src/export/data.py`: añade `registros_json`, `cargar_metadata_referencia`, extiende `cargar_telemetria_vuelta(columns=...)`, añade `construir_detalle_vuelta`, `construir_estado_global`. Único punto de construcción de payloads.
- Modify `src/export/export_react.py`: elimina `get_telemetry_for_react`, `clean_dataframe_for_json`, `lookup_reference_metadata`; reusa los de `data.py`; el bucle de export usa `construir_detalle_vuelta` y `construir_estado_global`.
- Modify `src/train/detect_anomalies.py`: scoring split-aware, `output_dir` inyectable, `progress_callback`, escritura atómica; helper `construir_split_por_lap`.

**Backend (Fase 3–6):**
- Create `backend/__init__.py`, `backend/config.py`, `backend/app.py`, `backend/__main__.py`.
- Create `backend/state.py`: `Task`, `ServerState`, `ProgressReporter`.
- Create `backend/schemas.py`: modelos Pydantic request/response.
- Create `backend/services/dashboard_service.py`: capa fina sobre `src/export/data.py` (lectura, filtro, paginación).
- Create `backend/services/task_manager.py`: una tarea pesada a la vez, cola de eventos.
- Create `backend/services/control_service.py`: umbral, modelo activo, re-score, re-train (reusa `src/train/*`).
- Create `backend/routers/dashboard.py` (lectura), `backend/routers/control.py` (mutación), `backend/routers/events.py` (SSE).

**Frontend (Fase 7):**
- Modify `frontend/src/data/types.ts`, `frontend/src/data/dashboardData.ts`, `frontend/vite.config.ts`.
- Create `frontend/src/data/useServerEvents.ts` (hook SSE).
- Create `frontend/src/components/ControlPanel.tsx`, `frontend/src/components/TaskProgressBar.tsx`.
- Modify `frontend/src/components/DashboardLayout.tsx`, `frontend/src/components/Header.tsx`.

**Docs (Fase 0 y 8):**
- Modify `docs/requisitos.md`, `README.md`.

---

## Fase 0 — Delta de requisitos (barato, primero)

### Task 0: Aplicar el delta en `docs/requisitos.md`

**Files:**
- Modify: `docs/requisitos.md`

- [ ] **Step 1: Reformular RF-31, RNF-16, RNF-23**

Sustituye el texto y la justificación de esas tres filas por las versiones del spec `2026-06-03-requisitos-backend-interactivo-design.md` (Sección A). No cambies su ID.

- [ ] **Step 2: Añadir RF-45..RF-48 y RNF-24..RNF-25**

Añade en la subsección 1.7 (o una nueva 1.8 "Control interactivo") las filas RF-45, RF-46, RF-47, RF-48 y en 2.x las RNF-24, RNF-25 con el texto del spec (Sección B).

- [ ] **Step 3: Actualizar tabla resumen**

Cambia el resumen final a Funcionales **48**, No Funcionales **25**, RI **23**, Total **96**.

- [ ] **Step 4: Nota de precondición split-aware**

Añade bajo RF-18/RNF-03 una nota: "El recálculo de umbral desde la UI exige que `anomaly_scores.parquet` etiquete cada muestra como train/test (ver Fase 2); sin ello el cuantil dejaría de calcularse solo sobre train."

- [ ] **Step 5: Commit**

```bash
git add docs/requisitos.md
git commit -m "docs: delta de requisitos para dashboard con backend interactivo"
```

---

## Fase 1 — Consolidar el camino de datos (no duplicar)

Esta fase es la que materializa "no dejar código muerto". Se hace **antes** del backend para que este reutilice.

### Task 1: Mover el saneado JSON y la metadata de referencia a `data.py`

**Files:**
- Modify: `src/export/data.py`
- Modify: `tests/test_dashboard_data.py` (o crea `tests/test_export_data.py` si no existe)

- [ ] **Step 1: Test del saneado**

Añade en el test de export data:

```python
import numpy as np
import pandas as pd
from src.export import data as export_data


def test_registros_json_neutraliza_inf_y_nan():
    df = pd.DataFrame([{"a": np.inf, "b": np.nan, "c": 1.0}])
    registros = export_data.registros_json(df)
    assert registros == [{"a": None, "b": None, "c": 1.0}]
```

- [ ] **Step 2: Verificar rojo**

```bash
uv run python -m unittest tests.test_dashboard_data
```
Expected: FAIL con `AttributeError: module ... has no attribute 'registros_json'`.

- [ ] **Step 3: Implementar `registros_json` y `cargar_metadata_referencia` en `data.py`**

Mueve el cuerpo de `clean_dataframe_for_json` (export_react.py:93-105) a `data.py` con nombre `registros_json`, y el de `lookup_reference_metadata` (export_react.py:49-76) a `cargar_metadata_referencia`. Importa `numpy as np` en `data.py` si no está.

```python
def registros_json(df: pd.DataFrame) -> list[dict]:
    """inf/NaN no son JSON validos (Starlette usa allow_nan=False y json.dump
    escribiria Infinity). Pasamos inf a NaN y, sobre dtype object para que el None
    sobreviva, convertimos los nulos en None."""
    if df.empty:
        return []
    limpio = (
        df.replace([np.inf, -np.inf], np.nan)
        .astype(object)
        .where(lambda d: pd.notnull(d), None)
    )
    return limpio.to_dict(orient="records")


def cargar_metadata_referencia(
    lap_uid: str, inspected_summary: pd.DataFrame
) -> dict[str, Any] | None:
    if inspected_summary.empty or "LapUID" not in inspected_summary.columns:
        return None
    fila = inspected_summary.loc[
        inspected_summary["LapUID"].astype(str) == str(lap_uid)
    ]
    if fila.empty:
        return None
    ref = fila.iloc[0].get("reference_lap_uid")
    if pd.isna(ref) or not str(ref):
        return None

    def _py(val):
        if pd.isna(val):
            return None
        return val.item() if hasattr(val, "item") else val

    return {
        "LapUID": str(ref),
        "Year": _py(fila.iloc[0].get("reference_year")),
        "GP": _py(fila.iloc[0].get("reference_gp")),
        "Driver": _py(fila.iloc[0].get("Driver")),
        "LapNumber": _py(fila.iloc[0].get("reference_lap_number")),
    }
```

- [ ] **Step 4: Verificar verde**

```bash
uv run python -m unittest tests.test_dashboard_data
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/export/data.py tests/test_dashboard_data.py
git commit -m "refactor(export): centralizar saneado JSON y metadata de referencia en data.py"
```

### Task 2: Unificar la carga de telemetría (eliminar `get_telemetry_for_react`)

**Files:**
- Modify: `src/export/data.py:246-260` (`cargar_telemetria_vuelta`)
- Modify: `tests/test_dashboard_data.py`

- [ ] **Step 1: Test de columnas extra**

```python
def test_cargar_telemetria_vuelta_admite_columnas_extra(tmp_path, monkeypatch):
    # Usa el fixture existente de final_dataset.parquet con nGear/DRS.
    # Verifica que pasando columns=[...]+["nGear","DRS"] se incluyen.
    ...
```
(Reutiliza el patrón de fixtures del test existente; si no hay, crea un parquet temporal con `LapUID`, `SampleInLap`, `Speed`, `nGear`, `DRS`.)

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Añadir parámetro `columns` opcional**

```python
def cargar_telemetria_vuelta(
    lap_uid: str, columns: list[str] | None = None
) -> pd.DataFrame:
    path = config.paths.processed_data_dir / "final_dataset.parquet"
    pedidas = columns if columns is not None else TELEMETRY_COLUMNS
    if not path.exists() or not lap_uid:
        return pd.DataFrame(columns=pedidas)
    dataset = ds.dataset(path, format="parquet")
    disponibles = set(dataset.schema.names)
    cols = [c for c in pedidas if c in disponibles]
    table = dataset.to_table(columns=cols, filter=pc.field("LapUID") == str(lap_uid))
    return table.to_pandas()
```

- [ ] **Step 4: Borrar `get_telemetry_for_react` de `export_react.py`** y sustituir sus 2 llamadas por:

```python
telemetry = export_data.cargar_telemetria_vuelta(lap_uid, REACT_TELEMETRY_COLUMNS)
```
Mantén `REACT_TELEMETRY_COLUMNS = export_data.TELEMETRY_COLUMNS + ["nGear", "DRS"]` en export_react (o muévelo a data.py como `TELEMETRY_COLUMNS_REACT`). Decide uno y úsalo en ambos sitios.

- [ ] **Step 5: Verificar**

```bash
uv run python -m unittest tests.test_dashboard_data
uv run python -c "import src.export.export_react"  # no debe romper imports
```

- [ ] **Step 6: Commit**

```bash
git add src/export/data.py src/export/export_react.py tests/test_dashboard_data.py
git commit -m "refactor(export): unificar carga de telemetria por vuelta"
```

### Task 3: Extraer `construir_detalle_vuelta` y `construir_estado_global` (un solo builder)

Este es el corazón del DRY: el exportador estático y el backend producen el **mismo** payload por vuelta. Se extrae a `data.py` y `export_react` pasa a ser un wrapper que escribe a disco.

**Files:**
- Modify: `src/export/data.py`
- Modify: `src/export/export_react.py`
- Modify: `tests/test_dashboard_data.py`

- [ ] **Step 1: Test del builder de detalle**

```python
def test_construir_detalle_vuelta_arma_payload(...):
    # Con fixtures de anomaly_by_lap, final_dataset, anomaly_scores, shap_local:
    detalle = export_data.construir_detalle_vuelta("lap-1")
    assert detalle["metadata"]["LapUID"] == "lap-1"
    assert isinstance(detalle["telemetry"], list)
    assert detalle["selected_anomaly"]["shap_local"][0]["feature"] == "Speed"
    import json
    json.dumps(detalle, allow_nan=False)  # no NaN colado
```

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Implementar los builders en `data.py`**

`construir_detalle_vuelta(lap_uid)` reúne lo que hoy hace el bucle de `ejecutar_export_react` (export_react.py:311-366) pero **sin** redondeo (el redondeo es solo para el export estático) y devolviendo el dict. Reusa `cargar_anomaly_by_lap`, `cargar_anomaly_scores` (filtrado por LapUID), `cargar_telemetria_vuelta`, `unir_telemetria_con_scores`, `cargar_metadata_referencia`, `cargar_shap_local_completo`/`filtrar_shap_local`, `registros_json`. Lanza `KeyError(lap_uid)` si la vuelta no existe.

`construir_estado_global()` reúne lo que hace export_react.py:244-289 (KPIs, métricas, model_selection, shap_global, thresholds, conventions) y lo devuelve como dict. Reusa `calcular_kpis_globales`, `cargar_model_metrics`, `cargar_shap_global`, `construir_tabla_seleccion_frontend` (mueve esta también a data.py o impórtala).

```python
def construir_detalle_vuelta(lap_uid: str) -> dict[str, Any]:
    laps = cargar_anomaly_by_lap()
    fila = laps.loc[laps["LapUID"].astype(str) == str(lap_uid)]
    if fila.empty:
        raise KeyError(lap_uid)
    lap = fila.iloc[0]
    scores = cargar_anomaly_scores()
    lap_scores = scores.loc[scores["LapUID"].astype(str) == str(lap_uid)]
    telemetry = cargar_telemetria_vuelta(lap_uid, TELEMETRY_COLUMNS_REACT)
    if not telemetry.empty:
        telemetry = unir_telemetria_con_scores(telemetry, lap_scores)
        if "SampleInLap" in telemetry.columns:
            telemetry = telemetry.sort_values("SampleInLap")
    inspected = _leer_inspected_summary()
    ref_meta = cargar_metadata_referencia(lap_uid, inspected)
    ref_tel = pd.DataFrame()
    if ref_meta and ref_meta.get("LapUID"):
        ref_tel = cargar_telemetria_vuelta(str(ref_meta["LapUID"]), TELEMETRY_COLUMNS_REACT)
        if not ref_tel.empty:
            ref_tel = unir_telemetria_con_scores(ref_tel, scores)
            if "SampleInLap" in ref_tel.columns:
                ref_tel = ref_tel.sort_values("SampleInLap")
    top_sample = lap.get("top_sample_in_lap")
    top_int = int(top_sample) if pd.notnull(top_sample) else None
    shap_local = []
    if top_int is not None:
        shap_df = filtrar_shap_local(cargar_shap_local_completo(), lap_uid, top_int)
        shap_local = registros_json(shap_df.head(10))
    return {
        "metadata": {
            "LapUID": str(lap.get("LapUID")),
            "Year": _py(lap.get("Year")),
            "GP": str(lap.get("GP")),
            "Driver": str(lap.get("Driver")),
            "LapNumber": _py(lap.get("LapNumber")),
            "max_anomaly_score": _py(lap.get("max_anomaly_score")) or 0.0,
            "max_severity": str(lap.get("max_severity", "normal")),
            "has_reference_lap": not ref_tel.empty,
        },
        "telemetry": registros_json(telemetry),
        "reference_telemetry": registros_json(ref_tel),
        "reference_metadata": ref_meta,
        "selected_anomaly": {"SampleInLap": top_int, "shap_local": shap_local},
    }
```
(`_py` = helper de conversión a escalar nativo; `_leer_inspected_summary` = lee `inspected_anomalies_summary.csv` con tolerancia, o `pd.DataFrame()`.)

- [ ] **Step 4: `export_react.py` pasa a wrapper**

En `ejecutar_export_react`, sustituye el bucle de construcción de `lap_data` por:

```python
lap_data = export_data.construir_detalle_vuelta(lap_uid)
lap_data = _redondear_payload(lap_data)  # redondeo solo para el export estatico
safe_json_dump(lap_data, laps_dir / f"lap_{lap_uid}.json")
```
y `global_state = export_data.construir_estado_global()` + campos propios del export estático (`export_date`, `manifest`). El redondeo (`round_floats`) se aplica solo aquí, no en el builder.

- [ ] **Step 5: Verificar**

```bash
uv run python -m unittest tests.test_dashboard_data
```
Expected: PASS. Confirma que `export_react.py` ya no define `get_telemetry_for_react`, `clean_dataframe_for_json` ni `lookup_reference_metadata`:
```bash
rg -n "def get_telemetry_for_react|def clean_dataframe_for_json|def lookup_reference_metadata" src/export/export_react.py
```
Expected: sin resultados (código muerto eliminado).

- [ ] **Step 6: Commit**

```bash
git add src/export/data.py src/export/export_react.py tests/test_dashboard_data.py
git commit -m "refactor(export): builder unico de detalle de vuelta y estado global"
```

---

## Fase 2 — Scoring split-aware, atómico e inyectable (precondición de la UI)

Sin esto, RF-45 (umbral desde UI) violaría RF-18/RNF-03. Hoy `construir_resultados_puntuacion` fija `split="scored"` para todas las filas.

### Task 4: `construir_split_por_lap` y split real en resultados

**Files:**
- Modify: `src/train/detect_anomalies.py`
- Modify: `tests/test_detect_anomalies.py`

- [ ] **Step 1: Test del mapa de split**

```python
def test_construir_split_por_lap_prioriza_sampled(tmp_path, monkeypatch):
    payload = {
        "train_laps": ["a", "b"], "test_laps": ["c"],
        "sampled_train_laps": ["a"], "sampled_test_laps": ["c"],
    }
    # escribe payload en SPLIT_INFO_FILE temporal, monkeypatch del path
    mapa = detect_anomalies.construir_split_por_lap()
    assert mapa["a"] == "train"
    assert mapa["c"] == "test"
```

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Implementar `construir_split_por_lap`**

```python
from src.train.data_loading import SPLIT_INFO_FILE

def construir_split_por_lap(split_info_path: Path = SPLIT_INFO_FILE) -> dict[str, str]:
    info = _leer_json_split(split_info_path)  # {} si no existe
    mapa: dict[str, str] = {}
    for lap in info.get("train_laps", []):
        mapa[str(lap)] = "train"
    for lap in info.get("test_laps", []):
        mapa[str(lap)] = "test"
    # sampled gana si esta presente
    for lap in info.get("sampled_train_laps", []):
        mapa[str(lap)] = "train"
    for lap in info.get("sampled_test_laps", []):
        mapa[str(lap)] = "test"
    return mapa
```

- [ ] **Step 4: Usar el mapa en `construir_resultados_puntuacion`**

Cambia la firma para aceptar `split_by_lap: dict[str, str] | None = None` y sustituye `results["split"] = SCORED_SPLIT_NAME` por:

```python
if split_by_lap:
    results["split"] = (
        results["LapUID"].astype(str).map(split_by_lap).fillna(SCORED_SPLIT_NAME)
    )
else:
    results["split"] = SCORED_SPLIT_NAME
```

- [ ] **Step 5: Verificar**

```bash
uv run python -m unittest tests.test_detect_anomalies
```
Expected: PASS (existentes + nuevo).

- [ ] **Step 6: Commit**

```bash
git add src/train/detect_anomalies.py tests/test_detect_anomalies.py
git commit -m "feat(anomaly): scoring split-aware por LapUID"
```

### Task 5: `output_dir` inyectable, `progress_callback` y escritura atómica

**Files:**
- Modify: `src/train/detect_anomalies.py`
- Modify: `tests/test_detect_anomalies.py`

- [ ] **Step 1: Test de output_dir + callback**

```python
def test_puntuar_dataset_completo_escribe_en_output_dir_y_reporta(tmp_path, ...):
    eventos = []
    resumen = detect_anomalies.puntuar_dataset_completo(
        model_name="fake", model=FakeModel(), contrato=contrato,
        threshold=1.0, visual_warning_threshold=0.5,
        output_dir=tmp_path, split_by_lap={"lap-1": "train"},
        progress_callback=lambda p, m: eventos.append((p, m)),
    )
    assert (tmp_path / "anomaly_scores.parquet").exists()
    assert eventos and eventos[-1][0] == 100.0
```

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Refactor de la firma**

```python
def puntuar_dataset_completo(
    model_name: str,
    model: Any,
    contrato: dict,
    threshold: float,
    visual_warning_threshold: float | None = None,
    output_dir: Path | None = None,
    split_by_lap: dict[str, str] | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> _ResumenPuntuacionAnomalias:
    base = output_dir or config.paths.anomaly_dir
    scores_file = base / "anomaly_scores.parquet"
    top_file = base / "top_anomalous_samples.parquet"
    lap_file = base / "anomaly_by_lap.parquet"
    driver_file = base / "anomaly_by_driver.parquet"
    gp_file = base / "anomaly_by_gp.parquet"
    ...
```
Reemplaza los usos de las constantes `ANOMALY_SCORES_FILE`, etc. por las rutas derivadas de `base`. Pasa `split_by_lap` a `construir_resultados_puntuacion`. Llama `progress_callback(pct, msg)` por lote (estimando pct por filas escritas) y `progress_callback(100.0, "Resúmenes generados")` al final. Si `progress_callback is None`, no-op.

- [ ] **Step 4: Escritura atómica al directorio real**

Cuando `output_dir` apunta a un temporal y luego se promociona (lo hará el control_service), `puntuar_dataset_completo` ya escribe a `base`. La promoción atómica `.tmp → real` la hace el caller (Task 9). Aquí basta con que `base` sea parametrizable. Verifica que `_EscritorParquetPorBloques` ya usa promoción por fichero temporal (lo usa); si no, envuélvelo.

- [ ] **Step 5: Verificar**

```bash
uv run python -m unittest tests.test_detect_anomalies
```

- [ ] **Step 6: Commit**

```bash
git add src/train/detect_anomalies.py tests/test_detect_anomalies.py
git commit -m "feat(anomaly): scoring con output_dir inyectable y progreso"
```

---

## Fase 3 — Esqueleto del backend + API de lectura (reutiliza data.py)

### Task 6: Dependencias y esqueleto FastAPI

**Files:**
- Modify: `pyproject.toml`
- Create: `backend/__init__.py`, `backend/config.py`, `backend/app.py`, `backend/__main__.py`
- Test: `tests/test_backend_app.py`

- [ ] **Step 1: Test de health**

```python
from fastapi.testclient import TestClient
from backend.app import create_app

def test_health():
    r = TestClient(create_app()).get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
```

- [ ] **Step 2: Verificar rojo** (`ModuleNotFoundError`).

- [ ] **Step 3: Añadir deps** a `[project.dependencies]`: `"fastapi>=0.115"`, `"uvicorn[standard]>=0.30"`. Luego `uv sync`.

- [ ] **Step 4: Implementar** `backend/config.py`, `backend/app.py`, `backend/__main__.py`.

```python
# backend/config.py
from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class BackendSettings:
    host: str = os.getenv("F1_BACKEND_HOST", "127.0.0.1")
    port: int = int(os.getenv("F1_BACKEND_PORT", "8000"))
    serve_frontend: bool = os.getenv("F1_SERVE_FRONTEND", "0") == "1"
    enable_training_endpoint: bool = os.getenv("F1_ENABLE_TRAINING_ENDPOINT", "0") == "1"

settings = BackendSettings()
```

```python
# backend/app.py
from __future__ import annotations
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

def create_app() -> FastAPI:
    app = FastAPI(title="F1 Time Series Dashboard API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app

app = create_app()
```

```python
# backend/__main__.py
from __future__ import annotations
import uvicorn
from backend.config import settings

def main() -> None:
    uvicorn.run("backend.app:app", host=settings.host, port=settings.port, reload=False)

if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Verificar verde** y **Step 6: Commit** (`feat: esqueleto backend FastAPI`).

### Task 7: Servicio de lectura como capa fina sobre `data.py`

**Files:**
- Create: `backend/services/__init__.py`, `backend/services/dashboard_service.py`
- Test: `tests/test_backend_dashboard_service.py`

- [ ] **Step 1: Tests** que verifican que el service **delega** en `data.py` (no reimplementa):

```python
def test_list_laps_filtra_y_pagina(...):
    # fixture anomaly_by_lap con 2 vueltas
    res = dashboard_service.list_laps(year=2024, gp="Belgium", severity="high",
                                      sort="-max_anomaly_score", page=1, limit=10)
    assert res["total"] == 1 and res["items"][0]["LapUID"] == "lap-1"

def test_get_lap_detail_delega_en_data(monkeypatch):
    called = {}
    monkeypatch.setattr(dashboard_service.export_data, "construir_detalle_vuelta",
                        lambda uid: called.setdefault("uid", uid) or {"metadata": {"LapUID": uid}})
    assert dashboard_service.get_lap_detail("lap-1")["metadata"]["LapUID"] == "lap-1"
    assert called["uid"] == "lap-1"
```

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Implementar el service fino**

```python
"""Capa fina de lectura: filtra/pagina sobre los loaders de src/export/data.py."""
from __future__ import annotations
from typing import Any
from src.export import data as export_data

SORTABLE = {"max_anomaly_score", "mean_anomaly_score", "anomaly_rate",
            "anomaly_count", "LapNumber", "Year"}

def get_global_state() -> dict[str, Any]:
    return export_data.construir_estado_global()

def get_lap_detail(lap_uid: str) -> dict[str, Any]:
    return export_data.construir_detalle_vuelta(lap_uid)  # lanza KeyError si falta

def list_laps(year=None, gp=None, driver=None, severity=None,
              sort="-max_anomaly_score", page=1, limit=50) -> dict[str, Any]:
    df = export_data.cargar_anomaly_by_lap()
    if df.empty:
        return {"items": [], "total": 0, "page": max(page, 1), "limit": max(limit, 1)}
    if year is not None: df = df.loc[df["Year"].astype("Int64") == int(year)]
    if gp: df = df.loc[df["GP"].astype(str) == str(gp)]
    if driver: df = df.loc[df["Driver"].astype(str) == str(driver)]
    if severity: df = df.loc[df["max_severity"].astype(str) == str(severity)]
    desc = sort.startswith("-"); col = sort[1:] if desc else sort
    if col not in SORTABLE: col, desc = "max_anomaly_score", True
    if col in df.columns: df = df.sort_values(col, ascending=not desc)
    total = int(len(df)); p = max(int(page), 1); lim = min(max(int(limit), 1), 5000)
    start = (p - 1) * lim
    return {"items": export_data.registros_json(df.iloc[start:start + lim]),
            "total": total, "page": p, "limit": lim}

def get_filters() -> dict[str, list[Any]]:
    df = export_data.cargar_anomaly_by_lap()
    if df.empty:
        return {"years": [], "gps": [], "drivers": [], "severities": []}
    return {
        "years": sorted(int(v) for v in df["Year"].dropna().unique()),
        "gps": sorted(str(v) for v in df["GP"].dropna().unique()),
        "drivers": sorted(str(v) for v in df["Driver"].dropna().unique()),
        "severities": sorted(str(v) for v in df["max_severity"].dropna().unique()),
    }
```

- [ ] **Step 4: Verificar verde** y **Step 5: Commit** (`feat(backend): servicio de lectura fino sobre data.py`).

### Task 8: Rutas de lectura

**Files:**
- Create: `backend/schemas.py`, `backend/routers/__init__.py`, `backend/routers/dashboard.py`
- Modify: `backend/app.py`
- Test: `tests/test_backend_api.py`

- [ ] **Step 1: Tests de API** (`/api/health`, `/api/global-state`, `/api/laps` con query params, `/api/laps/{id}` 404 vía `KeyError`, `/api/filters`). Mockea `backend.routers.dashboard.service.*`.

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Implementar** `schemas.py` (`HealthResponse`, `LapSummary`, `PaginatedLaps`, `Filters`) y `routers/dashboard.py` con `APIRouter(prefix="/api", tags=["dashboard"])`, endpoints `def` (no async), `Annotated[..., Query()]`, `response_model` en `/health|/laps|/filters` y `dict` en `/global-state|/laps/{id}`. `KeyError → HTTPException(404, f"LapUID not found: {uid}")`.

- [ ] **Step 4: Registrar router** en `app.py` (`app.include_router(dashboard_router)`), eliminando el `@app.get("/api/health")` inline para no duplicarlo (el health pasa al router).

- [ ] **Step 5: Verificar verde** y **Step 6: Commit** (`feat(backend): rutas de lectura del dashboard`).

---

## Fase 4 — Estado, tareas y control (umbral + modelo activo)

### Task 9: Estado de servidor, Task y TaskManager

**Files:**
- Create: `backend/state.py`, `backend/services/task_manager.py`
- Test: `tests/test_backend_task_manager.py`

- [ ] **Step 1: Tests**: crear tarea fija `current_task`; segunda tarea mientras corre lanza `TaskAlreadyRunning`; completar limpia `current_task` y añade a history; subscriber recibe `task_started/progress/completed/data_refreshed`.

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Implementar `state.py`**

```python
@dataclass
class Task:
    id: str; type: str
    status: Literal["queued", "running", "completed", "failed"]
    percent: float; message: str; started_at: datetime
    completed_at: datetime | None = None; error: str | None = None

@dataclass
class ServerState:
    active_model: str; threshold: float; warning_threshold: float
    available_models: list[str]
    current_task: Task | None = None
    task_history: list[Task] = field(default_factory=list)
    last_data_refresh: datetime | None = None

    @classmethod
    def from_disk(cls) -> "ServerState":
        th = export_data.cargar_thresholds()
        meta = export_data.cargar_model_metadata()
        modelos = sorted(p.stem for p in config.paths.models_dir.glob("*.joblib")
                         if p.stem != "linear_scaler")
        return cls(
            active_model=th.get("model_name") or meta.get("best_model_name", "unknown"),
            threshold=float(th.get("threshold", 0.0)),
            warning_threshold=float(th.get("visual_warning_threshold", 0.0)),
            available_models=modelos,
        )
```
`ProgressReporter` con `.progress(pct, msg)` y `.data_refreshed()` que publican a la cola del TaskManager.

- [ ] **Step 4: Implementar `task_manager.py`** con `ThreadPoolExecutor(max_workers=1)` (no `ProcessPoolExecutor`: joblib/sklearn + callbacks complican la serialización; el hilo único basta para correctness). API: `submit(task_type, fn)`, `get_task(id)`, `list_tasks()`, `async subscribe()`. `submit` lanza `TaskAlreadyRunning` si hay tarea activa.

- [ ] **Step 5: Verificar verde** y **Step 6: Commit** (`feat(backend): estado de servidor y task manager de una tarea`).

### Task 10: control_service — umbral y modelo activo (reusa `src/train`)

**Files:**
- Create: `backend/services/control_service.py`
- Test: `tests/test_backend_control_service.py`

- [ ] **Step 1: Tests**

```python
def test_reasignar_umbral_usa_solo_train(...):
    # anomaly_scores.parquet temporal con split train/test
    # tras reasignar, los cuantiles salen de split=="train"; si no hay train -> ValueError
    ...

def test_rescore_modelo_desconocido_lanza_value_error(...):
    with pytest.raises(ValueError):
        control_service.rescore_modelo("NoExiste", progress=FakeProgress())
```

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Implementar `reasignar_umbral`** reutilizando `detect_anomalies`:

```python
def reasignar_umbral(threshold_quantile, warning_quantile, progress,
                     artifact_dir=None) -> dict:
    base = artifact_dir or config.paths.anomaly_dir
    scores = pd.read_parquet(base / "anomaly_scores.parquet")
    train = scores.loc[scores["split"] == "train", "anomaly_score"].to_numpy()
    if train.size == 0:
        raise ValueError("No hay muestras de train para recalcular umbrales.")
    progress.progress(20, "Calculando cuantiles sobre train")
    warning = float(np.quantile(train, warning_quantile))
    high = float(np.quantile(train, threshold_quantile))
    scores["threshold"] = high
    scores["visual_warning_threshold"] = warning
    scores["is_anomaly"] = scores["anomaly_score"] > high
    scores["severity"] = detect_anomalies.clasificar_severidad(
        scores["anomaly_score"].to_numpy(), warning, high)
    progress.progress(60, "Reescribiendo artefactos")
    _escribir_atomico(scores, base)          # scores + resúmenes vía agregar_resumenes_desde_parquet
    payload = _payload_thresholds(high, warning, threshold_quantile, warning_quantile)
    detect_anomalies._guardar_json(base / "thresholds.json", payload)
    progress.progress(100, "Umbral actualizado"); progress.data_refreshed()
    return payload
```
`_escribir_atomico` escribe a `*.tmp` y promociona con `Path.replace`; regenera top/by_lap/by_driver/by_gp con `detect_anomalies.agregar_resumenes_desde_parquet`.

- [ ] **Step 4: Implementar `rescore_modelo`** reutilizando el flujo de entrenamiento ya escrito:

```python
def rescore_modelo(model_name, progress, threshold_quantile=None,
                   warning_quantile=None) -> dict:
    modelos = {p.stem for p in config.paths.models_dir.glob("*.joblib")}
    if model_name not in modelos:
        raise ValueError(f"Modelo desconocido: {model_name}")
    model = joblib.load(config.paths.models_dir / f"{model_name}.joblib")
    contrato = json.loads((config.paths.models_dir / "feature_columns.json").read_text())
    progress.progress(10, "Cargando train para umbral")
    # Reusa el cálculo de umbral de train de _ejecutar_deteccion_anomalias:
    split = detect_anomalies.construir_split_por_lap()
    train_laps = [l for l, s in split.items() if s == "train"]
    cols = detect_anomalies.construir_columnas_puntuacion_con_contrato(contrato)
    x_tr, y_tr, _ = detect_anomalies.construir_entradas_puntuacion_con_contrato(
        cargar_tabla_division(train_laps, cols), contrato)
    train_scores = np.abs(predecir_features_modelo(model, x_tr) - y_tr.to_numpy())
    warn, high = detect_anomalies.calcular_umbrales(train_scores)  # respeta config quantiles
    progress.progress(30, "Re-puntuando dataset completo")
    detect_anomalies.puntuar_dataset_completo(
        model_name, model, contrato, threshold=high, visual_warning_threshold=warn,
        split_by_lap=split,
        progress_callback=lambda p, m: progress.progress(30 + p * 0.6, m))
    detect_anomalies._guardar_json(detect_anomalies.THRESHOLDS_FILE,
                                   _payload_thresholds(high, warn, ...))
    progress.progress(95, "Refrescando export estático")
    export_react.ejecutar_export_react()   # mantiene el fallback coherente
    progress.progress(100, "Re-score completo"); progress.data_refreshed()
    return {"model_name": model_name, "threshold": high, "visual_warning_threshold": warn}
```

- [ ] **Step 5: Verificar verde** y **Step 6: Commit** (`feat(backend): umbral y modelo activo reutilizando src/train`).

### Task 11: Rutas de control + tasks + SSE

**Files:**
- Create: `backend/routers/control.py`, `backend/routers/events.py`
- Modify: `backend/app.py`, `backend/schemas.py`
- Test: `tests/test_backend_control_api.py`, `tests/test_backend_events_api.py`

- [ ] **Step 1: Tests**: `POST /api/config/threshold` y `/api/config/active-model` y `/api/train/rescore` devuelven 202 con `task_id`; 409 si hay tarea activa; `GET /api/tasks`, `/api/tasks/{id}` (404 si falta); SSE formatea `event:`/`data:`.

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: Schemas request**: `ThresholdRequest` (validador warning<threshold), `ActiveModelRequest` (strip), `RescoreRequest`. (Mismo contrato que el spec técnico.)

- [ ] **Step 4: Implementar control.py** — cada POST hace `task_manager.submit(tipo, lambda progress: control_service.X(..., progress))` y devuelve `{"task_id": task.id}` con 202; captura `TaskAlreadyRunning → 409`.

- [ ] **Step 5: Implementar events.py** — `GET /api/events` (SSE vía `task_manager.subscribe()`), `GET /api/tasks`, `GET /api/tasks/{id}`.

- [ ] **Step 6: Registrar routers** en `app.py`. **Step 7: Verificar verde** y **Step 8: Commit** (`feat(backend): control, tasks y SSE`).

---

## Fase 5 — Re-entrenamiento (detrás de feature flag)

### Task 12: Servicio de re-entrenamiento

**Files:**
- Modify: `src/train/train_baseline.py` (opciones runtime sin romper CLI)
- Create: `backend/services/control_service.py` (función `retrain`)
- Modify: `backend/routers/control.py`
- Test: `tests/test_backend_training_service.py`

- [ ] **Step 1: Test** que mockea funciones caras y asegura orden: entrenar → scoring → explicabilidad → export → `data_refreshed`.

- [ ] **Step 2: Verificar rojo**, luego

- [ ] **Step 3: `ejecutar_entrenamiento_runtime(options)` en train_baseline** que sobreescribe temporalmente `config.train.run_cv/run_optuna` y filas, y restaura en `finally`. No duplica `ejecutar_entrenamiento`: la llama.

- [ ] **Step 4: `control_service.retrain`** que invoca `ejecutar_entrenamiento_runtime`, luego `explain_model.ejecutar_explicabilidad`, luego `export_react.ejecutar_export_react`, reportando progreso por fase.

- [ ] **Step 5: Ruta `POST /api/train/retrain`** que devuelve **403** salvo `settings.enable_training_endpoint`. Evita re-entrenamientos accidentales en la defensa.

- [ ] **Step 6: Verificar verde** y **Step 7: Commit** (`feat(backend): re-entrenamiento runtime tras feature flag`).

---

## Fase 6 — Frontend: cliente API, SSE y panel de control (UX/UI)

### Task 13: Cliente de datos contra `/api` (sustituye el estático)

**Files:**
- Modify: `frontend/src/data/types.ts`, `frontend/src/data/dashboardData.ts`, `frontend/vite.config.ts`
- Create: `frontend/src/data/useServerEvents.ts`

- [ ] **Step 1: `types.ts`** añade `PaginatedLaps`, `TaskStatus`, `TaskRef`, `ServerEvent`.

- [ ] **Step 2: Reescribir `dashboardData.ts`** apuntando a `/api`:

```typescript
import { GlobalState, LapIndex, LapDetail, PaginatedLaps, TaskRef } from './types';
const API = '/api';
const SIDEBAR_LIMIT = 300; // el Sidebar renderiza 1 <li> por vuelta; pedimos top-N

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}
export const fetchGlobalState = () => getJson<GlobalState>(`${API}/global-state`);
export const fetchLapsIndex = async () =>
  (await getJson<PaginatedLaps>(`${API}/laps?sort=-max_anomaly_score&limit=${SIDEBAR_LIMIT}`)).items;
export const fetchLapDetail = (uid: string) =>
  getJson<LapDetail>(`${API}/laps/${encodeURIComponent(uid)}`);
async function postJson<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (r.status === 409) throw new Error('Ya hay una tarea en curso');
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}
export const changeThreshold = (b: {threshold_quantile: number; warning_quantile: number}) =>
  postJson<TaskRef>(`${API}/config/threshold`, b);
export const changeActiveModel = (model_name: string) =>
  postJson<TaskRef>(`${API}/config/active-model`, {model_name});
export const rescore = (b: object) => postJson<TaskRef>(`${API}/train/rescore`, b);
```
**Mantén los nombres `fetchGlobalState/fetchLapsIndex/fetchLapDetail`** para no tocar `App.tsx`.

- [ ] **Step 3: `vite.config.ts`** proxy `/api → http://127.0.0.1:8000`.

- [ ] **Step 4: `useServerEvents.ts`** — `EventSource('/api/events')`, escucha `task_progress/task_completed/task_failed/data_refreshed`; expone `{task, onRefresh}`.

- [ ] **Step 5: Build** `cd frontend && npm run build`. **Step 6: Commit** (`feat(frontend): cliente API + SSE`).

### Task 14: ControlPanel y barra de progreso (UX/UI)

**Decisiones UX (justificación):**
- Un **único panel colapsable** "Controles del modelo" en la cabecera de la sidebar, no controles dispersos. Agrupa: selector de modelo activo, dos sliders de cuantil (warning < high, con el high siempre por encima), y acciones (Re-score / Re-train).
- **Estados claros:** mientras hay tarea activa, todos los controles se deshabilitan y aparece una `TaskProgressBar` fija arriba con porcentaje y mensaje. Esto comunica "el sistema está recalculando" sin que el usuario rompa nada (refuerza RF-48 y el mutex 409).
- **Re-train** solo visible/activado si el backend lo permite (lee `enable_training` de `/api/global-state` o un `/api/capabilities`); si no, se muestra deshabilitado con tooltip "Deshabilitado para la defensa".
- **Confirmación** antes de Re-train (modal simple): es una operación de minutos que sobreescribe artefactos.
- **Feedback de fin:** al recibir `data_refreshed`, refrescar datos y mostrar un toast "Datos actualizados (modelo X, umbral Y)".

**Files:**
- Create: `frontend/src/components/ControlPanel.tsx`, `frontend/src/components/TaskProgressBar.tsx`
- Modify: `frontend/src/components/DashboardLayout.tsx`, `frontend/src/components/Header.tsx`
- Modify: `frontend/src/styles/global.css` (clases del panel y la barra)

- [ ] **Step 1: `TaskProgressBar.tsx`** — barra fija superior; oculta si no hay tarea; muestra `task.percent` y `task.message`; color por `status` (running azul, failed rojo).

- [ ] **Step 2: `ControlPanel.tsx`** — recibe `globalState`, `activeTask`, callbacks. Sliders controlados; valida `warning_quantile < threshold_quantile` en el cliente (deshabilita el botón si no). Botones llaman `changeThreshold/changeActiveModel/rescore`. Deshabilitado si `activeTask` existe.

```tsx
export const ControlPanel: React.FC<Props> = ({ globalState, activeTask, onAction }) => {
  const busy = !!activeTask;
  const [model, setModel] = useState(globalState?.active_model ?? '');
  const [high, setHigh] = useState(0.99);
  const [warn, setWarn] = useState(0.95);
  const invalid = warn >= high;
  return (
    <section className="control-panel" aria-busy={busy}>
      <h3>Controles del modelo</h3>
      <label>Modelo activo
        <select value={model} disabled={busy}
                onChange={e => setModel(e.target.value)}>
          {(globalState?.model_metrics ?? []).map(m =>
            <option key={m.model} value={m.model}>{m.model}</option>)}
        </select>
      </label>
      {/* sliders high/warn con aria-labels; muestra invalid */}
      <div className="control-actions">
        <button disabled={busy || invalid}
          onClick={() => onAction(changeThreshold({threshold_quantile: high, warning_quantile: warn}))}>
          Aplicar umbral
        </button>
        <button disabled={busy} onClick={() => onAction(changeActiveModel(model))}>
          Cambiar modelo y re-puntuar
        </button>
      </div>
    </section>
  );
};
```

- [ ] **Step 3: Cablear en `DashboardLayout`/`App`** — montar `useServerEvents`; pasar `activeTask` y `onRefresh`; al `data_refreshed` recargar `fetchGlobalState`+`fetchLapsIndex`. Montar `TaskProgressBar` en `Header` y `ControlPanel` arriba de la `Sidebar`.

- [ ] **Step 4: Estilos** coherentes con `tokens.css` (mismos colores de severidad para la barra).

- [ ] **Step 5: Build** `cd frontend && npm run build`. **Step 6: Commit** (`feat(frontend): panel de control y progreso de tareas`).

---

## Fase 7 — Servir frontend, docs y barrido de código muerto

### Task 15: Servir `frontend/dist` desde FastAPI (un puerto)

**Files:**
- Modify: `backend/app.py`
- Test: `tests/test_backend_static_frontend.py`

- [ ] **Step 1: Test** — con `dist/index.html` y `serve_frontend=True`, `/` devuelve HTML; sin dist, `/api/health` sigue 200.
- [ ] **Step 2: Verificar rojo**, **Step 3:** montar `StaticFiles` solo si `frontend/dist` existe y `settings.serve_frontend`. **Step 4: Verificar**, **Step 5: Commit**.

### Task 16: README + barrido de código muerto

**Files:**
- Modify: `README.md`
- (posible) Delete/limpiar archivos sueltos de raíz

- [ ] **Step 1: README** — documenta `uv run python -m backend`, `npm run dev`, `F1_SERVE_FRONTEND=1`, `F1_ENABLE_TRAINING_ENDPOINT=1`, y que el export estático sigue como fallback. Actualiza la sección de arquitectura (backend + fuente de verdad en disco).

- [ ] **Step 2: Barrido de duplicado/muerto** — verifica que no quedó nada:

```bash
rg -n "def get_telemetry_for_react|def clean_dataframe_for_json|def lookup_reference_metadata" src/
rg -n "_records|_reference_metadata|_read_parquet|_read_json" backend/   # el backend NO debe reimplementar loaders
```
Expected: el primero sin resultados; el segundo solo si reusa de `data.py` (no definiciones nuevas).

- [ ] **Step 3: Cruft de raíz (avisar, no borrar a ciegas)** — los `test_*.py`, `fix_inspect*.py`, `repomix-output.xml`, `TFG.zip` de la raíz son ajenos a este trabajo y ensucian el discovery de `unittest`. Propón al usuario moverlos a `sandbox/` o borrarlos; **no** los borres sin OK (regla CLAUDE.md).

- [ ] **Step 4: Commit** (`docs: backend interactivo en README`).

### Task 17: Verificación final

**Files:** ninguno nuevo.

- [ ] **Step 1: Formatear**

```bash
uv run black backend src/export/data.py src/export/export_react.py src/train/detect_anomalies.py src/train/train_baseline.py tests
```

- [ ] **Step 2: Tests Python del trabajo** (subconjunto limpio; el discovery global arrastra cruft preexistente de la raíz):

```bash
uv run python -m unittest tests.test_dashboard_data tests.test_detect_anomalies \
  tests.test_backend_app tests.test_backend_dashboard_service tests.test_backend_api \
  tests.test_backend_task_manager tests.test_backend_control_service \
  tests.test_backend_control_api tests.test_backend_events_api \
  tests.test_backend_training_service tests.test_backend_static_frontend
```
Expected: todos pasan.

- [ ] **Step 3: Build frontend** `cd frontend && npm run build` (TypeScript estricto como gate, RNF-15).

- [ ] **Step 4: Smoke test backend**

```bash
F1_SERVE_FRONTEND=0 uv run python -m backend
# en otra terminal:
# GET /api/health, /api/global-state, /api/laps?limit=5, /api/filters -> 200
```

- [ ] **Step 5: Commit** de formato si hubo cambios.

---

## Self-Review

**Cobertura del spec de requisitos:**
- RF-31/RNF-16/RNF-23 reformulados → Task 0.
- RF-45 (umbral en vivo) → Task 10 (`reasignar_umbral`) + Task 11 (ruta) + Task 14 (UI).
- RF-46 (modelo activo + re-score) → Task 10 (`rescore_modelo`) + Task 11 + Task 14.
- RF-47 (re-train tras flag) → Task 12.
- RF-48 (SSE, una tarea) → Task 9 + Task 11 + Task 13/14.
- RNF-24 (escritura atómica) → Task 5 + Task 10 (`_escribir_atomico`).
- RNF-25 (estado reconstruible) → Task 9 (`ServerState.from_disk`).
- Precondición split-aware (RF-18/RNF-03) → Fase 2 (Tasks 4–5) **antes** de Task 10.

**No-duplicación / no código muerto:**
- El backend no reimplementa loaders: usa `src/export/data.py` (Task 7) — verificado en Task 16.
- `get_telemetry_for_react`, `clean_dataframe_for_json`, `lookup_reference_metadata` eliminados y unificados (Tasks 1–3) — verificado con `rg` en Task 16.
- `rescore_modelo` reutiliza `puntuar_dataset_completo` y `calcular_umbrales` (Task 10), no reescribe scoring.
- `retrain` reutiliza `ejecutar_entrenamiento` (Task 12), no duplica el pipeline.

**Consistencia de tipos/nombres:**
- Frontend conserva `fetchGlobalState/fetchLapsIndex/fetchLapDetail` (Task 13) → `App.tsx` intacto.
- `construir_detalle_vuelta`/`construir_estado_global` definidos en Task 3 y consumidos por Task 7 con el mismo nombre.
- `progress_callback(percent, message)` y `ProgressReporter.progress/.data_refreshed` consistentes entre Task 5, 9, 10, 12.

**Placeholder scan:** los pasos con código lo incluyen; los pasos de "implementar ruta/test" referencian contratos definidos en tareas previas. Donde se reutiliza código del spec técnico (`2026-05-24`) se indica explícitamente el contrato a respetar.

**Riesgos conocidos:**
- `ThreadPoolExecutor(1)` elegido sobre `ProcessPoolExecutor` por serialización de joblib/sklearn; es una decisión de correctness, no de rendimiento.
- El re-score completo puede tardar; la UI lo cubre con SSE y mutex 409. El re-train queda tras flag para la defensa.
