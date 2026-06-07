# FastAPI Dashboard MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a local FastAPI read-only backend for the React dashboard so the demo can query generated pipeline artifacts through `/api` without changing the core ML pipeline.

**Architecture:** Keep the expensive F1 pipeline offline and reproducible. The backend reads existing artifacts from `data/artifacts/`, `data/processed/final_dataset.parquet`, and `frontend/public/data/global_state.json`, then exposes only safe read endpoints for global state, filters, paginated laps, and lap detail. The original static JSON export remains available as a fallback.

**Tech Stack:** Python 3.11, FastAPI, Uvicorn, pandas, pyarrow, unittest, React + Vite + TypeScript.

---

## Scope Decision

The full spec in `docs/superpowers/specs/2026-05-24-dynamic-backend-design.md` is too risky one week before delivery because it includes runtime model switching, full dataset re-scoring, full retraining, background processes, SSE, artifact mutation, and frontend task state. Those parts can corrupt or stale the artifacts used in the defense if they fail halfway.

This plan implements the defensible part:

- `uv run python -m backend` starts a local API.
- React reads `/api/global-state`, `/api/laps`, `/api/laps/{lap_uid}`, and `/api/filters`.
- Lap detail is loaded dynamically from parquets by `LapUID`, so the backend is genuinely useful beyond the static top-N JSON export.
- No endpoint modifies thresholds, models, anomaly scores, SHAP files, or trained artifacts.

Deferred from the original spec by explicit delivery-safety decision:

- `POST /api/config/threshold`
- `POST /api/config/active-model`
- `POST /api/train/rescore`
- `POST /api/train/retrain`
- `GET /api/events`
- background task manager
- ProcessPoolExecutor orchestration
- runtime artifact overwrite

## Best Practices Applied (revisión 2026-05-29)

Decisiones tras revisar el código real y las guías FastAPI / backend-architect:

- **Serialización segura (bloqueante real).** Starlette serializa con `allow_nan=False` (`starlette/responses.py`): cualquier `NaN`/`inf` en una respuesta lanza 500. `unir_telemetria_con_scores` hace left-join, así que la última muestra de cada vuelta (sin target `y_delta_d_1s`) queda con `NaN` en las columnas de score → `get_lap_detail` daría 500 en casi todas las vueltas. `_records` neutraliza `inf`/`NaN` a `None` sobre dtype object (en float, `None` se recoerce a `NaN`). Hay un test que cubre una muestra sin score.
- **Paginación/filtrado server-side.** `anomaly_by_lap` tiene ~104k vueltas; traerlas todas (o 5000) al `Sidebar`, que renderiza un `<li>` por vuelta, cuelga el navegador. El servicio ya filtra/ordena/pagina en servidor (correcto). El frontend pide el **top-N de vueltas más anómalas** (constante explícita, renderable), no todo. Limitación documentada: el `Sidebar` filtra por GP dentro de ese top-N; el filtrado sobre las 104k vía `/api/laps` + `/api/filters` queda disponible para una iteración posterior.
- **FastAPI idiomático.** `Annotated` en parámetros `Query`; parámetros `prefix`/`tags` en el router; `response_model` en los endpoints de forma estructurada (`/health`, `/laps`, `/filters`) y `dict` en los heterogéneos (`/global-state`, `/laps/{id}`); endpoints con `def` (no `async`) porque la E/S de pandas/pyarrow es bloqueante (FastAPI los corre en threadpool); validación de `sort`/`severity` con allowlist.
- **No-objetivos deliberados.** Sin repository/DAO/ORM/CQRS, sin circuit breaker ni gateway: son patrones de escala empresarial impropios para leer parquets locales a una semana de entregar.

## File Structure

- Create `backend/__init__.py`: marks `backend` as an importable package.
- Create `backend/config.py`: small server settings object for host and port.
- Create `backend/services/dashboard_service.py`: artifact loading, filtering, pagination, lap detail assembly.
- Create `backend/schemas.py`: Pydantic response models for the structured endpoints (`HealthResponse`, `LapSummary`, `PaginatedLaps`, `Filters`).
- Create `backend/routers/dashboard.py`: FastAPI routes under `/api`.
- Create `backend/app.py`: app factory and router registration.
- Create `backend/__main__.py`: `uv run python -m backend` entrypoint.
- Create `tests/test_backend_dashboard_service.py`: service-level tests using temporary parquet and JSON artifacts.
- Create `tests/test_backend_api.py`: API route tests using FastAPI `TestClient` and mocked service functions.
- Modify `pyproject.toml`: add FastAPI and Uvicorn dependencies.
- Modify `frontend/src/data/types.ts`: add `PaginatedLaps`.
- Modify `frontend/src/data/dashboardData.ts`: switch dashboard data access from static JSON files to `/api`.
- Modify `frontend/vite.config.ts`: proxy `/api` to FastAPI during Vite development.
- Modify `README.md`: document the backend as a dashboard-serving option and keep static export as fallback.

## Task 1: Add Backend Dependencies And Package Skeleton

**Files:**
- Modify: `pyproject.toml`
- Create: `backend/__init__.py`
- Create: `backend/config.py`

- [ ] **Step 1: Update dependency list**

Patch `pyproject.toml` so the `[project].dependencies` list contains these two new entries near the existing application dependencies:

```toml
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
```

Expected resulting dependency block:

```toml
dependencies = [
    "black>=26.1.0",
    "fastapi>=0.115",
    "fastf1>=3.7.0",
    "ipykernel>=7.1.0",
    "matplotlib>=3.10.8",
    "numpy<=2.3.5",
    "openpyxl>=3.1.5",
    "pandas>=2.3.3",
    "pyarrow>=22.0.0",
    "scikit-learn>=1.8.0",
    "seaborn>=0.13.2",
    "statsmodels>=0.14.6",
    "tqdm>=4.67.1",
    "tsfel>=0.2.0",
    "xgboost>=3.1.3",
    "numba==0.63.1",
    "lightgbm>=4.6.0",
    "optuna>=3.5",
    "shap>=0.49.1",
    "streamlit>=1.56.0",
    "plotly>=6.7.0",
    "uvicorn[standard]>=0.30",
]
```

- [ ] **Step 2: Create backend package marker**

Create `backend/__init__.py` with:

```python
"""Backend FastAPI local para el dashboard React del TFG."""
```

- [ ] **Step 3: Create backend settings**

Create `backend/config.py` with:

```python
"""Configuracion ligera del backend local."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class BackendSettings:
    host: str = os.getenv("F1_BACKEND_HOST", "127.0.0.1")
    port: int = int(os.getenv("F1_BACKEND_PORT", "8000"))


settings = BackendSettings()
```

- [ ] **Step 4: Run dependency sync**

Run:

```bash
uv sync
```

Expected: command exits with code `0` and resolves `fastapi` and `uvicorn`.

- [ ] **Step 5: Commit**

Run:

```bash
git add pyproject.toml backend/__init__.py backend/config.py
git commit -m "feat: add FastAPI backend package"
```

## Task 2: Build Read-Only Dashboard Service

**Files:**
- Create: `tests/test_backend_dashboard_service.py`
- Create: `backend/services/dashboard_service.py`

- [ ] **Step 1: Write service tests**

Create `tests/test_backend_dashboard_service.py` with:

```python
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd


def build_paths(root: Path) -> SimpleNamespace:
    data_dir = root / "data"
    return SimpleNamespace(
        processed_data_dir=data_dir / "processed",
        anomaly_dir=data_dir / "artifacts" / "anomaly",
        explainability_dir=data_dir / "artifacts" / "explainability",
        react_data_dir=root / "frontend" / "public" / "data",
    )


def write_demo_artifacts(paths: SimpleNamespace) -> None:
    paths.processed_data_dir.mkdir(parents=True, exist_ok=True)
    paths.anomaly_dir.mkdir(parents=True, exist_ok=True)
    paths.explainability_dir.mkdir(parents=True, exist_ok=True)
    paths.react_data_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "LapUID": "lap-1",
                "Year": 2024,
                "GP": "Belgium",
                "Driver": "PIA",
                "LapNumber": 16,
                "mean_anomaly_score": 0.4,
                "max_anomaly_score": 1.8,
                "anomaly_count": 2,
                "sample_count": 2,
                "max_severity": "high",
                "top_sample_in_lap": 2,
            },
            {
                "LapUID": "lap-2",
                "Year": 2023,
                "GP": "Canada",
                "Driver": "ALO",
                "LapNumber": 18,
                "mean_anomaly_score": 0.2,
                "max_anomaly_score": 0.6,
                "anomaly_count": 0,
                "sample_count": 2,
                "max_severity": "normal",
                "top_sample_in_lap": 1,
            },
        ]
    ).to_parquet(paths.anomaly_dir / "anomaly_by_lap.parquet")

    pd.DataFrame(
        [
            {
                "LapUID": "lap-1",
                "Year": 2024,
                "GP": "Belgium",
                "Driver": "PIA",
                "LapNumber": 16,
                "SampleInLap": 1,
                "Distance": 10.0,
                "X": 1.0,
                "Y": 2.0,
                "Speed": 210.0,
                "Throttle": 95.0,
                "Brake": 0.0,
                "RPM": 11000.0,
                "nGear": 7,
                "DRS": 1,
                "y_delta_d_1s": 58.0,
            },
            {
                "LapUID": "lap-1",
                "Year": 2024,
                "GP": "Belgium",
                "Driver": "PIA",
                "LapNumber": 16,
                "SampleInLap": 2,
                "Distance": 70.0,
                "X": 3.0,
                "Y": 4.0,
                "Speed": 215.0,
                "Throttle": 100.0,
                "Brake": 0.0,
                "RPM": 11300.0,
                "nGear": 8,
                "DRS": 1,
                "y_delta_d_1s": 61.0,
            },
            {
                "LapUID": "lap-1",
                "Year": 2024,
                "GP": "Belgium",
                "Driver": "PIA",
                "LapNumber": 16,
                "SampleInLap": 3,
                "Distance": 130.0,
                "X": 5.0,
                "Y": 6.0,
                "Speed": 218.0,
                "Throttle": 100.0,
                "Brake": 0.0,
                "RPM": 11500.0,
                "nGear": 8,
                "DRS": 1,
                "y_delta_d_1s": float("nan"),
            },
        ]
    ).to_parquet(paths.processed_data_dir / "final_dataset.parquet")

    pd.DataFrame(
        [
            {
                "LapUID": "lap-1",
                "SampleInLap": 1,
                "prediction_error": 0.4,
                "absolute_error": 0.4,
                "anomaly_score": 0.4,
                "severity": "normal",
                "threshold": 1.0,
                "visual_warning_threshold": 0.7,
                "y_true": 58.0,
                "y_hat": 58.4,
            },
            {
                "LapUID": "lap-1",
                "SampleInLap": 2,
                "prediction_error": 1.8,
                "absolute_error": 1.8,
                "anomaly_score": 1.8,
                "severity": "high",
                "threshold": 1.0,
                "visual_warning_threshold": 0.7,
                "y_true": 61.0,
                "y_hat": 62.8,
            },
        ]
    ).to_parquet(paths.anomaly_dir / "anomaly_scores.parquet")

    pd.DataFrame(
        [
            {
                "LapUID": "lap-1",
                "SampleInLap": 2,
                "feature": "Speed",
                "shap_value": 0.42,
                "raw_feature_value": 215.0,
                "abs_shap_value": 0.42,
                "rank": 1,
            }
        ]
    ).to_parquet(paths.explainability_dir / "shap_local.parquet")

    with open(paths.react_data_dir / "global_state.json", "w", encoding="utf-8") as file:
        json.dump({"active_model": "RandomForestRegressor", "total_samples": 2}, file)


class TestBackendDashboardService(unittest.TestCase):
    def test_global_state_prefers_existing_static_export(self):
        from backend.services import dashboard_service

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = build_paths(Path(tmpdir))
            write_demo_artifacts(paths)

            with mock.patch.object(dashboard_service.config, "paths", paths):
                result = dashboard_service.get_global_state()

        self.assertEqual(result["active_model"], "RandomForestRegressor")
        self.assertEqual(result["total_samples"], 2)

    def test_list_laps_filters_sorts_and_paginates(self):
        from backend.services import dashboard_service

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = build_paths(Path(tmpdir))
            write_demo_artifacts(paths)

            with mock.patch.object(dashboard_service.config, "paths", paths):
                result = dashboard_service.list_laps(
                    year=2024,
                    gp="Belgium",
                    driver=None,
                    severity="high",
                    sort="-max_anomaly_score",
                    page=1,
                    limit=10,
                )

        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["LapUID"], "lap-1")
        self.assertEqual(result["items"][0]["anomaly_rate"], 1.0)

    def test_filters_are_sorted_and_deduplicated(self):
        from backend.services import dashboard_service

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = build_paths(Path(tmpdir))
            write_demo_artifacts(paths)

            with mock.patch.object(dashboard_service.config, "paths", paths):
                result = dashboard_service.get_filters()

        self.assertEqual(result["years"], [2023, 2024])
        self.assertEqual(result["gps"], ["Belgium", "Canada"])
        self.assertEqual(result["drivers"], ["ALO", "PIA"])
        self.assertEqual(result["severities"], ["high", "normal"])

    def test_lap_detail_reads_requested_lap_and_local_shap(self):
        from backend.services import dashboard_service

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = build_paths(Path(tmpdir))
            write_demo_artifacts(paths)

            with mock.patch.object(dashboard_service.config, "paths", paths):
                result = dashboard_service.get_lap_detail("lap-1")

        self.assertEqual(result["metadata"]["LapUID"], "lap-1")
        self.assertEqual(len(result["telemetry"]), 3)
        self.assertEqual(result["telemetry"][1]["severity"], "high")
        self.assertEqual(result["selected_anomaly"]["SampleInLap"], 2)
        self.assertEqual(result["selected_anomaly"]["shap_local"][0]["feature"], "Speed")
        # La ultima muestra no tiene score (sin target): debe quedar None, no NaN.
        self.assertIsNone(result["telemetry"][2]["severity"])
        self.assertIsNone(result["telemetry"][2]["anomaly_score"])
        # Y el detalle completo debe ser JSON valido (Starlette serializa con
        # allow_nan=False: un NaN/inf colado lanzaria 500).
        json.dumps(result, allow_nan=False)

    def test_lap_detail_raises_key_error_for_missing_lap(self):
        from backend.services import dashboard_service

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = build_paths(Path(tmpdir))
            write_demo_artifacts(paths)

            with mock.patch.object(dashboard_service.config, "paths", paths):
                with self.assertRaises(KeyError):
                    dashboard_service.get_lap_detail("missing-lap")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run service tests and verify failure**

Run:

```bash
uv run python -m unittest tests.test_backend_dashboard_service
```

Expected: FAIL with `ModuleNotFoundError: No module named 'backend.services'`.

- [ ] **Step 3: Create service package**

Create `backend/services/__init__.py` with:

```python
"""Servicios de lectura para el backend FastAPI."""
```

- [ ] **Step 4: Implement dashboard service**

Create `backend/services/dashboard_service.py` with:

```python
"""Lectura bajo demanda de artefactos para el dashboard React."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.config import config
from src.export import data as export_data


REACT_TELEMETRY_COLUMNS = export_data.TELEMETRY_COLUMNS + ["nGear", "DRS"]

# Columnas por las que se permite ordenar /api/laps (allowlist: evita ordenar por
# columnas internas o inexistentes y hace explicito el contrato del endpoint).
SORTABLE_COLUMNS = {
    "max_anomaly_score",
    "mean_anomaly_score",
    "anomaly_rate",
    "anomaly_count",
    "LapNumber",
    "Year",
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, columns=columns)
    except (FileNotFoundError, ValueError, OSError):
        return pd.DataFrame()


def _read_filtered_parquet(
    path: Path,
    lap_uid: str,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    if not path.exists() or not lap_uid:
        return pd.DataFrame()

    dataset = ds.dataset(path, format="parquet")
    available_columns = set(dataset.schema.names)
    selected_columns = (
        [column for column in columns if column in available_columns]
        if columns is not None
        else None
    )

    try:
        table = dataset.to_table(
            columns=selected_columns,
            filter=pc.field("LapUID") == str(lap_uid),
        )
    except (OSError, ValueError):
        return pd.DataFrame()
    return table.to_pandas()


def _read_shap_local(lap_uid: str, sample_in_lap: int | None) -> pd.DataFrame:
    if sample_in_lap is None:
        return pd.DataFrame()

    path = config.paths.explainability_dir / "shap_local.parquet"
    if not path.exists():
        return pd.DataFrame()

    dataset = ds.dataset(path, format="parquet")
    try:
        table = dataset.to_table(
            filter=(
                (pc.field("LapUID") == str(lap_uid))
                & (pc.field("SampleInLap") == int(sample_in_lap))
            )
        )
    except (OSError, ValueError):
        return pd.DataFrame()

    result = table.to_pandas()
    if "rank" in result.columns:
        result = result.sort_values("rank")
    return result


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    # inf/NaN no son JSON validos y Starlette serializa con allow_nan=False, asi que
    # cualquier inf/NaN en la respuesta lanzaria 500. Pasamos inf a NaN y convertimos
    # los nulos en None sobre dtype object (en columnas float, None se recoerce a NaN).
    cleaned = (
        df.replace([np.inf, -np.inf], np.nan)
        .astype(object)
        .where(lambda d: pd.notnull(d), None)
    )
    return cleaned.to_dict(orient="records")


def _scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _to_int(value: Any) -> int | None:
    scalar = _scalar(value)
    return int(scalar) if scalar is not None else None


def _to_float(value: Any) -> float | None:
    scalar = _scalar(value)
    return float(scalar) if scalar is not None else None


def _load_lap_index() -> pd.DataFrame:
    path = config.paths.anomaly_dir / "anomaly_by_lap.parquet"
    df = _read_parquet(path)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "LapUID",
                "Year",
                "GP",
                "Driver",
                "LapNumber",
                "mean_anomaly_score",
                "max_anomaly_score",
                "anomaly_count",
                "sample_count",
                "max_severity",
                "top_sample_in_lap",
                "anomaly_rate",
            ]
        )

    if "anomaly_rate" not in df.columns:
        if {"anomaly_count", "sample_count"} <= set(df.columns):
            denominator = df["sample_count"].replace(0, pd.NA)
            df["anomaly_rate"] = (df["anomaly_count"] / denominator).fillna(0.0)
        else:
            df["anomaly_rate"] = 0.0

    if "max_severity" not in df.columns:
        df["max_severity"] = "normal"

    return df


def get_global_state() -> dict[str, Any]:
    static_state = _read_json(config.paths.react_data_dir / "global_state.json")
    if static_state:
        return static_state

    laps = _load_lap_index()
    return {
        "export_date": None,
        "active_model": "unknown",
        "total_analyzed_laps": int(len(laps)),
        "total_anomalous_samples": int(laps.get("anomaly_count", pd.Series(dtype=int)).sum()),
        "total_samples": int(laps.get("sample_count", pd.Series(dtype=int)).sum()),
        "thresholds": export_data.cargar_thresholds(),
        "model_metrics": _records(export_data.cargar_model_metrics()),
        "shap_global": _records(export_data.cargar_shap_global()),
        "severities_available": ["normal", "warning", "high"],
        "manifest": {"source": "backend"},
        "conventions": {
            "prediction_error": "y_hat - y_true",
            "anomaly_score": "abs(prediction_error)",
        },
    }


def list_laps(
    year: int | None = None,
    gp: str | None = None,
    driver: str | None = None,
    severity: str | None = None,
    sort: str = "-max_anomaly_score",
    page: int = 1,
    limit: int = 50,
) -> dict[str, Any]:
    df = _load_lap_index()
    if df.empty:
        return {"items": [], "total": 0, "page": max(page, 1), "limit": max(limit, 1)}

    if year is not None and "Year" in df.columns:
        df = df.loc[df["Year"].astype("Int64") == int(year)]
    if gp and "GP" in df.columns:
        df = df.loc[df["GP"].astype(str) == str(gp)]
    if driver and "Driver" in df.columns:
        df = df.loc[df["Driver"].astype(str) == str(driver)]
    if severity and "max_severity" in df.columns:
        df = df.loc[df["max_severity"].astype(str) == str(severity)]

    descending = sort.startswith("-")
    sort_column = sort[1:] if descending else sort
    if sort_column not in SORTABLE_COLUMNS:
        # allowlist: ante un sort no soportado, caemos al orden por defecto.
        sort_column, descending = "max_anomaly_score", True
    if sort_column in df.columns:
        df = df.sort_values(sort_column, ascending=not descending)

    total = int(len(df))
    safe_page = max(int(page), 1)
    safe_limit = min(max(int(limit), 1), 5000)
    start = (safe_page - 1) * safe_limit
    end = start + safe_limit

    return {
        "items": _records(df.iloc[start:end]),
        "total": total,
        "page": safe_page,
        "limit": safe_limit,
    }


def get_filters() -> dict[str, list[Any]]:
    df = _load_lap_index()
    if df.empty:
        return {"years": [], "gps": [], "drivers": [], "severities": []}

    years = sorted(int(value) for value in df["Year"].dropna().unique())
    gps = sorted(str(value) for value in df["GP"].dropna().unique())
    drivers = sorted(str(value) for value in df["Driver"].dropna().unique())
    severities = sorted(str(value) for value in df["max_severity"].dropna().unique())
    return {
        "years": years,
        "gps": gps,
        "drivers": drivers,
        "severities": severities,
    }


def _telemetry_for_lap(lap_uid: str) -> pd.DataFrame:
    return _read_filtered_parquet(
        config.paths.processed_data_dir / "final_dataset.parquet",
        lap_uid=lap_uid,
        columns=REACT_TELEMETRY_COLUMNS,
    )


def _scores_for_lap(lap_uid: str) -> pd.DataFrame:
    return _read_filtered_parquet(
        config.paths.anomaly_dir / "anomaly_scores.parquet",
        lap_uid=lap_uid,
        columns=export_data.ANOMALY_SCORE_COLUMNS,
    )


def _reference_metadata(lap_uid: str) -> dict[str, Any] | None:
    path = config.paths.anomaly_dir / "inspected_anomalies_summary.csv"
    if not path.exists():
        return None

    try:
        summary = pd.read_csv(path)
    except OSError:
        return None

    if summary.empty or "LapUID" not in summary.columns:
        return None

    rows = summary.loc[summary["LapUID"].astype(str) == str(lap_uid)]
    if rows.empty:
        return None

    row = rows.iloc[0]
    ref_lap_uid = row.get("reference_lap_uid")
    if pd.isna(ref_lap_uid) or not str(ref_lap_uid):
        return None

    return {
        "LapUID": str(ref_lap_uid),
        "Year": _scalar(row.get("reference_year")),
        "GP": _scalar(row.get("reference_gp")),
        "Driver": _scalar(row.get("Driver")),
        "LapNumber": _scalar(row.get("reference_lap_number")),
    }


def get_lap_detail(lap_uid: str) -> dict[str, Any]:
    laps = _load_lap_index()
    row = laps.loc[laps["LapUID"].astype(str) == str(lap_uid)]
    if row.empty:
        raise KeyError(lap_uid)

    lap = row.iloc[0]
    scores = _scores_for_lap(lap_uid)
    telemetry = _telemetry_for_lap(lap_uid)
    if not telemetry.empty:
        telemetry = export_data.unir_telemetria_con_scores(telemetry, scores)
        if "SampleInLap" in telemetry.columns:
            telemetry = telemetry.sort_values("SampleInLap")

    top_sample = _scalar(lap.get("top_sample_in_lap"))
    top_sample_int = int(top_sample) if top_sample is not None else None
    shap_local = _read_shap_local(lap_uid, top_sample_int)

    ref_metadata = _reference_metadata(lap_uid)
    reference_telemetry = pd.DataFrame()
    if ref_metadata and ref_metadata.get("LapUID"):
        ref_scores = _scores_for_lap(str(ref_metadata["LapUID"]))
        reference_telemetry = _telemetry_for_lap(str(ref_metadata["LapUID"]))
        if not reference_telemetry.empty:
            reference_telemetry = export_data.unir_telemetria_con_scores(
                reference_telemetry,
                ref_scores,
            )
            if "SampleInLap" in reference_telemetry.columns:
                reference_telemetry = reference_telemetry.sort_values("SampleInLap")

    return {
        "metadata": {
            "LapUID": str(lap.get("LapUID")),
            "Year": _to_int(lap.get("Year")),
            "GP": str(lap.get("GP")),
            "Driver": str(lap.get("Driver")),
            "LapNumber": _to_int(lap.get("LapNumber")),
            "max_anomaly_score": _to_float(lap.get("max_anomaly_score")) or 0.0,
            "max_severity": str(lap.get("max_severity", "normal")),
            "has_reference_lap": ref_metadata is not None,
        },
        "telemetry": _records(telemetry),
        "reference_telemetry": _records(reference_telemetry),
        "reference_metadata": ref_metadata,
        "selected_anomaly": {
            "SampleInLap": top_sample_int,
            "shap_local": _records(shap_local),
        },
    }
```

- [ ] **Step 5: Run service tests and verify pass**

Run:

```bash
uv run python -m unittest tests.test_backend_dashboard_service
```

Expected: PASS with `Ran 5 tests`.

- [ ] **Step 6: Commit**

Run:

```bash
git add backend/services/__init__.py backend/services/dashboard_service.py tests/test_backend_dashboard_service.py
git commit -m "feat: serve dashboard artifacts from backend service"
```

## Task 3: Expose FastAPI Routes

**Files:**
- Create: `tests/test_backend_api.py`
- Create: `backend/schemas.py`
- Create: `backend/routers/__init__.py`
- Create: `backend/routers/dashboard.py`
- Create: `backend/app.py`
- Create: `backend/__main__.py`

- [ ] **Step 1: Write API tests**

Create `tests/test_backend_api.py` with:

```python
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from backend.app import create_app


class TestBackendApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app())

    def test_health_endpoint(self):
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_global_state_endpoint_uses_service(self):
        with mock.patch(
            "backend.routers.dashboard.service.get_global_state",
            return_value={"active_model": "RandomForestRegressor"},
        ):
            response = self.client.get("/api/global-state")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["active_model"], "RandomForestRegressor")

    def test_laps_endpoint_passes_query_parameters(self):
        service_response = {
            "items": [{"LapUID": "lap-1"}],
            "total": 1,
            "page": 2,
            "limit": 25,
        }

        with mock.patch(
            "backend.routers.dashboard.service.list_laps",
            return_value=service_response,
        ) as list_laps:
            response = self.client.get(
                "/api/laps?year=2024&gp=Belgium&driver=PIA&severity=high&page=2&limit=25"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), service_response)
        list_laps.assert_called_once_with(
            year=2024,
            gp="Belgium",
            driver="PIA",
            severity="high",
            sort="-max_anomaly_score",
            page=2,
            limit=25,
        )

    def test_lap_detail_endpoint_returns_404_when_lap_is_missing(self):
        with mock.patch(
            "backend.routers.dashboard.service.get_lap_detail",
            side_effect=KeyError("missing-lap"),
        ):
            response = self.client.get("/api/laps/missing-lap")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "LapUID not found: missing-lap")

    def test_filters_endpoint_uses_service(self):
        filters = {
            "years": [2024],
            "gps": ["Belgium"],
            "drivers": ["PIA"],
            "severities": ["high"],
        }

        with mock.patch(
            "backend.routers.dashboard.service.get_filters",
            return_value=filters,
        ):
            response = self.client.get("/api/filters")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), filters)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run API tests and verify failure**

Run:

```bash
uv run python -m unittest tests.test_backend_api
```

Expected: FAIL with `ModuleNotFoundError` for `backend.app` or `backend.routers`.

- [ ] **Step 3: Create router package**

Create `backend/routers/__init__.py` with:

```python
"""Rutas HTTP del backend FastAPI."""
```

- [ ] **Step 4: Implement response schemas and dashboard routes**

First create `backend/schemas.py` with the Pydantic response models:

```python
"""Modelos de respuesta (Pydantic) para los endpoints estructurados del dashboard."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class LapSummary(BaseModel):
    # Campos opcionales: la lista de vueltas se construye desde parquet y algun
    # campo podria faltar; con response_model_exclude_none no se emiten los nulos.
    LapUID: str
    Year: int | None = None
    GP: str | None = None
    Driver: str | None = None
    LapNumber: int | None = None
    max_anomaly_score: float | None = None
    mean_anomaly_score: float | None = None
    anomaly_count: int | None = None
    sample_count: int | None = None
    max_severity: str | None = None
    top_sample_in_lap: int | None = None
    anomaly_rate: float | None = None


class PaginatedLaps(BaseModel):
    items: list[LapSummary]
    total: int
    page: int
    limit: int


class Filters(BaseModel):
    years: list[int]
    gps: list[str]
    drivers: list[str]
    severities: list[str]
```

Then create `backend/routers/dashboard.py` with:

```python
"""Endpoints REST de solo lectura para el dashboard."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query

from backend.schemas import Filters, HealthResponse, PaginatedLaps
from backend.services import dashboard_service as service


router = APIRouter(prefix="/api", tags=["dashboard"])


@router.get("/health", response_model=HealthResponse)
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/global-state")
def global_state() -> dict[str, Any]:
    # Estado global heterogeneo (passthrough del export estatico): sin response_model.
    return service.get_global_state()


@router.get("/laps", response_model=PaginatedLaps, response_model_exclude_none=True)
def laps(
    year: Annotated[int | None, Query()] = None,
    gp: Annotated[str | None, Query()] = None,
    driver: Annotated[str | None, Query()] = None,
    severity: Annotated[str | None, Query()] = None,
    sort: Annotated[str, Query()] = "-max_anomaly_score",
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=5000)] = 50,
) -> dict[str, Any]:
    return service.list_laps(
        year=year,
        gp=gp,
        driver=driver,
        severity=severity,
        sort=sort,
        page=page,
        limit=limit,
    )


@router.get("/laps/{lap_uid}")
def lap_detail(lap_uid: str) -> dict[str, Any]:
    # Detalle heterogeneo (telemetria anidada): sin response_model.
    try:
        return service.get_lap_detail(lap_uid)
    except KeyError as exc:
        missing_lap = exc.args[0] if exc.args else lap_uid
        raise HTTPException(
            status_code=404,
            detail=f"LapUID not found: {missing_lap}",
        ) from exc


@router.get("/filters", response_model=Filters)
def filters() -> dict[str, list[Any]]:
    return service.get_filters()
```

- [ ] **Step 5: Implement app factory**

Create `backend/app.py` with:

```python
"""Aplicacion FastAPI del backend local."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers.dashboard import router as dashboard_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="F1 Time Series Dashboard API",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.include_router(dashboard_router)
    return app


app = create_app()
```

- [ ] **Step 6: Implement module entrypoint**

Create `backend/__main__.py` with:

```python
"""Entry point: uv run python -m backend."""

from __future__ import annotations

import uvicorn

from backend.config import settings


def main() -> None:
    uvicorn.run(
        "backend.app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Run API tests and verify pass**

Run:

```bash
uv run python -m unittest tests.test_backend_api
```

Expected: PASS with `Ran 5 tests`.

- [ ] **Step 8: Commit**

Run:

```bash
git add backend/schemas.py backend/routers/__init__.py backend/routers/dashboard.py backend/app.py backend/__main__.py tests/test_backend_api.py
git commit -m "feat: expose dashboard API routes"
```

## Task 4: Point React Data Layer At The API

**Files:**
- Modify: `frontend/src/data/types.ts`
- Modify: `frontend/src/data/dashboardData.ts`

- [ ] **Step 1: Add paginated response type**

Append this interface after `LapIndex` in `frontend/src/data/types.ts`:

```typescript
export interface PaginatedLaps {
  items: LapIndex[];
  total: number;
  page: number;
  limit: number;
}
```

- [ ] **Step 2: Replace dashboard data access**

Replace the full contents of `frontend/src/data/dashboardData.ts` with:

```typescript
import { GlobalState, LapIndex, LapDetail, PaginatedLaps } from './types';

const API_BASE = '/api';

// El Sidebar renderiza un <li> por vuelta y anomaly_by_lap tiene ~104k vueltas, asi
// que pedimos solo el top-N de las mas anomalas (renderable). El filtrado/paginacion
// sobre el dataset completo esta disponible server-side en /api/laps + /api/filters
// para una iteracion futura del Sidebar.
const SIDEBAR_LAP_LIMIT = 300;

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url}: ${response.status}`);
  }
  return response.json();
}

export async function fetchGlobalState(): Promise<GlobalState> {
  return fetchJson<GlobalState>(`${API_BASE}/global-state`);
}

export async function fetchLapsIndex(): Promise<LapIndex[]> {
  const payload = await fetchJson<PaginatedLaps>(
    `${API_BASE}/laps?sort=-max_anomaly_score&page=1&limit=${SIDEBAR_LAP_LIMIT}`
  );
  return payload.items;
}

export async function fetchLapDetail(lapUid: string): Promise<LapDetail> {
  return fetchJson<LapDetail>(`${API_BASE}/laps/${encodeURIComponent(lapUid)}`);
}
```

- [ ] **Step 3: Run TypeScript check**

Run:

```bash
cd frontend && npm run build
```

Expected: command exits with code `0` and Vite builds the dashboard.

- [ ] **Step 4: Commit**

Run:

```bash
git add frontend/src/data/types.ts frontend/src/data/dashboardData.ts
git commit -m "feat: read dashboard data from FastAPI"
```

## Task 5: Add Vite Proxy For Local Development

**Files:**
- Modify: `frontend/vite.config.ts`

- [ ] **Step 1: Replace Vite config**

Replace the full contents of `frontend/vite.config.ts` with:

```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
})
```

- [ ] **Step 2: Run frontend build**

Run:

```bash
cd frontend && npm run build
```

Expected: command exits with code `0`.

- [ ] **Step 3: Commit**

Run:

```bash
git add frontend/vite.config.ts
git commit -m "chore: proxy dashboard API in Vite"
```

## Task 6: Document The Backend MVP

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add README section**

Add this section after the current React dashboard/export explanation in `README.md`:

```markdown
## Backend local para el dashboard React

El dashboard React puede consumir los artefactos del pipeline mediante un backend FastAPI local de solo lectura.

Arranque del backend:

```bash
uv run python -m backend
```

Arranque del frontend en desarrollo:

```bash
cd frontend
npm run dev
```

Durante desarrollo, Vite redirige `/api` a `http://127.0.0.1:8000`.

Endpoints disponibles:

- `GET /api/health`
- `GET /api/global-state`
- `GET /api/laps?year=&gp=&driver=&severity=&sort=&page=&limit=`
- `GET /api/laps/{lap_uid}`
- `GET /api/filters`

El backend no entrena modelos, no recalcula anomalías y no modifica artefactos. Lee:

- `data/artifacts/anomaly/anomaly_by_lap.parquet`
- `data/artifacts/anomaly/anomaly_scores.parquet`
- `data/processed/final_dataset.parquet`
- `data/artifacts/explainability/shap_local.parquet`
- `frontend/public/data/global_state.json`

El listado lateral muestra el top-N de vueltas más anómalas (`/api/laps` ordena, filtra y pagina en servidor; `anomaly_by_lap` tiene ~104k vueltas). El detalle de cualquier vuelta se carga bajo demanda por `LapUID`.

La exportación estática sigue disponible con la fase `run_react_export` del pipeline.
```

- [ ] **Step 2: Check README formatting**

Run:

```bash
rg -n "Backend local para el dashboard React|uv run python -m backend|GET /api/laps" README.md
```

Expected: output includes the new heading, backend command, and laps endpoint.

- [ ] **Step 3: Commit**

Run:

```bash
git add README.md
git commit -m "docs: document FastAPI dashboard backend"
```

## Task 7: Final Verification

**Files:**
- No new files.

- [ ] **Step 1: Format touched Python files**

Run:

```bash
uv run black backend tests/test_backend_dashboard_service.py tests/test_backend_api.py
```

Expected: command exits with code `0`.

- [ ] **Step 2: Run backend and existing dashboard tests**

Run:

```bash
uv run python -m unittest tests.test_backend_dashboard_service tests.test_backend_api tests.test_dashboard_data
```

Expected: all tests pass.

- [ ] **Step 3: Run full current Python test suite**

Run:

```bash
uv run python -m unittest
```

Expected: the new backend tests pass. Nota: el discovery de `unittest` en la raíz ya arrastra fallos PREEXISTENTES y ajenos a este trabajo —los scripts sueltos `test_overlap.py` / `test_plot_data.py` de la raíz (errores de carga) y un error en `tests/test_detect_anomalies.py`—. No los provoca este plan; captura los nombres exactos y no afirmes éxito de la suite completa por ellos. Para una señal limpia del backend, ejecuta el subconjunto del paso 2.

- [ ] **Step 4: Build frontend**

Run:

```bash
cd frontend && npm run build
```

Expected: command exits with code `0`.

- [ ] **Step 5: Smoke test backend startup**

Run:

```bash
uv run python -m backend
```

Expected: Uvicorn starts on `http://127.0.0.1:8000`. In another terminal, request `http://127.0.0.1:8000/api/health` and expect:

```json
{"status":"ok"}
```

Stop the backend with `Ctrl+C` after the smoke test.

- [ ] **Step 6: Commit formatting changes if any**

Run:

```bash
git add backend tests/test_backend_dashboard_service.py tests/test_backend_api.py
git commit -m "style: format backend dashboard code"
```

If `git status --short` shows no changes after formatting, skip this commit.

## Self-Review

Spec coverage:

- Read endpoints from the original spec are covered for global state, laps, lap detail, and filters.
- Local one-command backend startup is covered by `uv run python -m backend`.
- React-to-API migration is covered by `frontend/src/data/dashboardData.ts` and the Vite proxy.
- Expensive mutation endpoints are not covered because they are intentionally outside the MVP for delivery safety.

Placeholder scan:

- The plan contains concrete file paths, commands, and code for each code-writing step.
- There are no `TBD`, `TODO`, "fill in details", or broad unspecified implementation steps.

Type consistency:

- `PaginatedLaps` matches the backend response shape: `items`, `total`, `page`, `limit`.
- Pydantic `LapSummary` (backend) cubre los 12 campos de la interfaz TS `LapIndex`; con `response_model_exclude_none=True` no rompe el test que mockea items parciales.
- Existing frontend functions keep their public names: `fetchGlobalState`, `fetchLapsIndex`, `fetchLapDetail`.
- Backend route function names call the exact service functions defined in `backend/services/dashboard_service.py`.

Best practices & robustness (revisión 2026-05-29):

- `_records` neutraliza `inf`/`NaN` a `None` (Starlette usa `allow_nan=False`); test cubre la última muestra sin score. Sin esto, `get_lap_detail` daría 500 en casi todas las vueltas.
- El frontend pide top-N (`SIDEBAR_LAP_LIMIT`), no 5000/104k; `/api/laps` filtra, ordena y pagina server-side, con allowlist de `sort`.
- `response_model` en `/health`, `/laps`, `/filters`; `dict` en los heterogéneos. `Annotated` en `Query`, `tags` en el router, endpoints `def` (E/S bloqueante en threadpool).
- `metadata` usa `_to_int`/`_to_float` en vez de `int()` directo (evita 500 si un campo viniera `NaN`).
- No-objetivos: sin repository/CQRS/ORM/circuit-breaker (sobreingeniería para leer parquets locales a una semana de entregar).
