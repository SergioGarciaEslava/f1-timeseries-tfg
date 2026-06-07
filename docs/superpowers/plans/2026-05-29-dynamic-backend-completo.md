# Dynamic Backend Completo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete FastAPI backend described in `docs/superpowers/specs/2026-05-24-dynamic-backend-design.md`: read APIs, live threshold changes, active model switching, full re-scoring, full re-training, background task status, SSE progress, and React integration.

**Architecture:** Keep parquets and persisted model artifacts as the source of truth. FastAPI owns runtime state, queues one long task at a time, emits progress through SSE, and writes generated artifacts through temporary files plus atomic promotion. The React dashboard switches from static JSON reads to REST/SSE while the existing CLI pipeline remains usable.

**Tech Stack:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, pandas, pyarrow, joblib, sklearn, existing `src/train/*`, unittest, React + Vite + TypeScript, EventSource.

---

## Delivery Risk Position

This is viable technically, but complicated for a one-week TFG deadline because it moves expensive training and scoring operations into runtime. The plan below is complete, but it must be executed with gates:

- Gate A: read-only API and frontend migration must pass before any mutation endpoint is enabled.
- Gate B: threshold changes must be verified on copied artifacts before touching real `data/artifacts/anomaly/`.
- Gate C: active model re-score must be verified on a tiny fixture dataset and one local real run.
- Gate D: full retraining endpoint must remain disabled in the UI until it completes once locally without corrupting artifacts.

If time gets tight, demo Gate A + B and keep re-score/retrain as documented backend capability under verification.

## File Structure

- Create `backend/__init__.py`: backend package marker.
- Create `backend/__main__.py`: `uv run python -m backend` entrypoint.
- Create `backend/app.py`: FastAPI app factory, CORS, static serving option.
- Create `backend/config.py`: server settings and feature flags.
- Create `backend/state.py`: runtime server state, task state, event subscribers.
- Create `backend/schemas/requests.py`: request bodies for threshold/model/rescore/retrain.
- Create `backend/schemas/responses.py`: response contracts for global state, laps, tasks, and filters.
- Create `backend/routers/data.py`: read endpoints.
- Create `backend/routers/control.py`: mutation endpoints.
- Create `backend/routers/events.py`: SSE endpoint.
- Create `backend/services/artifact_paths.py`: central artifact path helpers.
- Create `backend/services/data_service.py`: read parquets and build dashboard payloads.
- Create `backend/services/task_manager.py`: single-task guard, background execution, event queue.
- Create `backend/services/threshold_service.py`: threshold recalculation and severity reassignment.
- Create `backend/services/scoring_service.py`: active model switch and full re-score.
- Create `backend/services/training_service.py`: runtime training orchestration.
- Create `backend/services/static_frontend.py`: optional serving of `frontend/dist`.
- Modify `src/train/detect_anomalies.py`: split-aware scoring, progress callbacks, injectable output paths, atomic writes.
- Modify `src/train/train_baseline.py`: progress callbacks and runtime training options.
- Modify `src/train/explain_model.py`: progress callback entrypoint.
- Modify `src/export/export_react.py`: callable refresh after backend tasks complete.
- Modify `frontend/src/data/types.ts`: REST response and task types.
- Modify `frontend/src/data/dashboardData.ts`: API client.
- Modify `frontend/src/data/useSSE.ts`: EventSource hook.
- Modify `frontend/src/components/Header.tsx`: task progress indicator mount point.
- Create `frontend/src/components/ControlPanel.tsx`: model/threshold/re-score/re-train controls.
- Modify `frontend/src/components/DashboardLayout.tsx`: include control panel and refresh data on SSE.
- Modify `frontend/vite.config.ts`: dev proxy.
- Modify `README.md`: backend execution and safety model.
- Create tests under `tests/test_backend_*.py` and update relevant existing tests.

## Task 1: Backend Dependencies And Skeleton

**Files:**
- Modify: `pyproject.toml`
- Create: `backend/__init__.py`
- Create: `backend/config.py`
- Create: `backend/__main__.py`
- Create: `backend/app.py`
- Test: `tests/test_backend_app.py`

- [ ] **Step 1: Write failing app test**

Create `tests/test_backend_app.py` with tests for:

```python
from fastapi.testclient import TestClient

from backend.app import create_app


def test_health_endpoint_returns_ok():
    client = TestClient(create_app())
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
```

- [ ] **Step 2: Verify red**

Run:

```bash
uv run python -m unittest tests.test_backend_app
```

Expected: `ModuleNotFoundError` for `backend.app`.

- [ ] **Step 3: Add dependencies**

Add these dependencies to `pyproject.toml`:

```toml
"fastapi>=0.115",
"uvicorn[standard]>=0.30",
"pydantic>=2.0",
```

- [ ] **Step 4: Implement skeleton**

Create:

```python
# backend/config.py
from __future__ import annotations

from dataclasses import dataclass
import os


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
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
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

- [ ] **Step 5: Verify green**

Run:

```bash
uv run python -m unittest tests.test_backend_app
```

Expected: test passes.

## Task 2: Pydantic Contracts

**Files:**
- Create: `backend/schemas/requests.py`
- Create: `backend/schemas/responses.py`
- Test: `tests/test_backend_schemas.py`

- [ ] **Step 1: Write schema tests**

Create tests that instantiate:

```python
from backend.schemas.requests import ActiveModelRequest, RetrainRequest, ThresholdRequest


def test_threshold_request_rejects_invalid_order():
    with pytest.raises(ValueError):
        ThresholdRequest(threshold_quantile=0.90, warning_quantile=0.95)


def test_retrain_request_defaults_are_safe():
    request = RetrainRequest()
    assert request.run_cv is False
    assert request.run_optuna is False
    assert request.train_max_rows == 100_000


def test_active_model_request_strips_name():
    request = ActiveModelRequest(model_name=" RandomForest ")
    assert request.model_name == "RandomForest"
```

Use `unittest` style if `pytest` is not available in the environment.

- [ ] **Step 2: Implement request models**

Create request models:

```python
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


class ThresholdRequest(BaseModel):
    threshold_quantile: float = Field(ge=0.80, le=0.999)
    warning_quantile: float = Field(ge=0.50, le=0.998)

    @model_validator(mode="after")
    def validate_order(self):
        if self.warning_quantile >= self.threshold_quantile:
            raise ValueError("warning_quantile must be lower than threshold_quantile")
        return self


class ActiveModelRequest(BaseModel):
    model_name: str

    @field_validator("model_name")
    @classmethod
    def normalize_model_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("model_name cannot be empty")
        return normalized


class RescoreRequest(BaseModel):
    threshold_quantile: float | None = Field(default=None, ge=0.80, le=0.999)
    warning_quantile: float | None = Field(default=None, ge=0.50, le=0.998)


class RetrainRequest(BaseModel):
    run_cv: bool = False
    run_optuna: bool = False
    train_max_rows: int = Field(default=100_000, ge=1, le=2_000_000)
```

- [ ] **Step 3: Implement response models**

Define response contracts with these names:

```python
TaskRefResponse
TaskStatusResponse
TaskListResponse
GlobalStateResponse
LapIndexResponse
PaginatedLapsResponse
LapDetailResponse
FiltersResponse
```

Keep `extra="allow"` on dashboard data models because current artifacts evolve during the TFG.

- [ ] **Step 4: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_schemas
```

Expected: tests pass.

## Task 3: Runtime State And Task Manager

**Files:**
- Create: `backend/state.py`
- Create: `backend/services/task_manager.py`
- Test: `tests/test_backend_task_manager.py`

- [ ] **Step 1: Write task manager tests**

Cover these behaviors:

- creating a task sets `current_task`
- starting a second task while one is running raises `TaskAlreadyRunning`
- completing a task clears `current_task` and appends to history
- event subscribers receive `task_started`, `task_progress`, `task_completed`, and `data_refreshed`

- [ ] **Step 2: Implement state models**

Create:

```python
@dataclass
class Task:
    id: str
    type: str
    status: Literal["queued", "running", "completed", "failed"]
    percent: float
    message: str
    started_at: datetime
    completed_at: datetime | None = None
    error: str | None = None


@dataclass
class ServerState:
    active_model: str
    threshold: float
    warning_threshold: float
    available_models: list[str]
    current_task: Task | None = None
    task_history: list[Task] = field(default_factory=list)
    last_data_refresh: datetime | None = None
```

`ServerState.from_disk()` reads:

- `data/artifacts/anomaly/thresholds.json`
- `data/artifacts/models/model_metadata.json`
- `data/artifacts/models/*.joblib`

- [ ] **Step 3: Implement task manager**

Use `ThreadPoolExecutor(max_workers=1)` first. Only switch to `ProcessPoolExecutor` after scoring and training jobs are proven serializable.

Required API:

```python
class TaskManager:
    def submit(self, task_type: str, fn: Callable[[ProgressReporter], Any]) -> Task
    def list_tasks(self) -> dict[str, Any]
    def get_task(self, task_id: str) -> Task
    async def subscribe(self) -> AsyncIterator[dict[str, Any]]
```

Progress reporter contract:

```python
class ProgressReporter:
    def progress(self, percent: float, message: str) -> None
    def data_refreshed(self) -> None
```

- [ ] **Step 4: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_task_manager
```

Expected: tests pass.

## Task 4: Read-Only Data API

**Files:**
- Create: `backend/services/data_service.py`
- Create: `backend/routers/data.py`
- Modify: `backend/app.py`
- Test: `tests/test_backend_data_service.py`
- Test: `tests/test_backend_data_api.py`

- [ ] **Step 1: Write data service tests with temp parquets**

Fixtures must create:

- `anomaly_by_lap.parquet`
- `anomaly_scores.parquet`
- `final_dataset.parquet`
- `shap_local.parquet`
- `global_state.json`

Test:

- `get_global_state()` returns existing static global state when present.
- `list_laps()` filters by `year`, `gp`, `driver`, and `severity`.
- `get_lap_detail(lap_uid)` loads only the requested `LapUID`.
- `get_filters()` returns sorted distinct years, GPs, drivers, and severities.

- [ ] **Step 2: Implement data service**

Use pyarrow filters for detail endpoints:

```python
dataset.to_table(
    columns=columns,
    filter=pc.field("LapUID") == str(lap_uid),
)
```

Never load `final_dataset.parquet` completely in request handlers.

- [ ] **Step 3: Implement routes**

Routes:

```text
GET /api/global-state
GET /api/laps
GET /api/laps/{lap_uid}
GET /api/laps/{lap_uid}/shap?sample=
GET /api/filters
```

- [ ] **Step 4: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_data_service tests.test_backend_data_api
```

Expected: tests pass.

## Task 5: Split-Aware And Atomic Anomaly Scoring Refactor

**Files:**
- Modify: `src/train/detect_anomalies.py`
- Modify: `tests/test_detect_anomalies.py`

- [ ] **Step 1: Write failing tests**

Add tests for:

- `puntuar_dataset_completo(..., output_dir=tmp_path)` writes into a temporary output directory.
- scoring result includes `split="train"` or `split="test"` based on persisted `train_test_laps.json`.
- writer promotes `.tmp` files only after all summaries are complete.
- `progress_callback(percent, message)` is called at least once per batch and once at completion.

- [ ] **Step 2: Refactor scoring API**

Change `puntuar_dataset_completo` signature to:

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
```

Keep existing callers working by defaulting `output_dir` to `config.paths.anomaly_dir`.

- [ ] **Step 3: Add split mapping helper**

Add:

```python
def construir_split_por_lap(split_info_path: Path = SPLIT_INFO_FILE) -> dict[str, str]:
    ...
```

It reads `train_laps`, `test_laps`, `sampled_train_laps`, and `sampled_test_laps`; sampled values win when present.

- [ ] **Step 4: Verify**

Run:

```bash
uv run python -m unittest tests.test_detect_anomalies
```

Expected: existing and new anomaly tests pass.

## Task 6: Threshold Reassignment Endpoint

**Files:**
- Create: `backend/services/threshold_service.py`
- Create: `backend/routers/control.py`
- Modify: `backend/app.py`
- Test: `tests/test_backend_threshold_service.py`
- Test: `tests/test_backend_control_api.py`

- [ ] **Step 1: Write service tests**

Use a temp `anomaly_scores.parquet` with `anomaly_score` and `split`.

Expected behavior:

- quantiles are computed from `split == "train"` when train rows exist.
- if no train rows exist, service raises a clear `ValueError`.
- output `thresholds.json`, `anomaly_scores.parquet`, `top_anomalous_samples.parquet`, and `anomaly_by_lap.parquet` are written atomically.
- severity mapping uses existing `detect_anomalies.clasificar_severidad`.

- [ ] **Step 2: Implement threshold service**

Required API:

```python
def reassign_thresholds(
    threshold_quantile: float,
    warning_quantile: float,
    progress: ProgressReporter,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
```

Algorithm:

1. Read `anomaly_scores.parquet`.
2. Filter train scores.
3. Compute warning and high thresholds with `np.quantile`.
4. Recompute `threshold`, `visual_warning_threshold`, `is_anomaly`, and `severity`.
5. Write new parquet and summaries to a temp directory.
6. Promote files to `data/artifacts/anomaly/` with `Path.replace`.
7. Return updated threshold payload.

- [ ] **Step 3: Implement API route**

Route:

```text
POST /api/config/threshold
```

If a task is already running, return `409 Conflict`.

- [ ] **Step 4: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_threshold_service tests.test_backend_control_api
```

Expected: tests pass.

## Task 7: Active Model Switch And Full Re-Score

**Files:**
- Create: `backend/services/scoring_service.py`
- Modify: `backend/routers/control.py`
- Modify: `src/train/detect_anomalies.py`
- Test: `tests/test_backend_scoring_service.py`

- [ ] **Step 1: Write scoring tests**

Use tiny temp artifacts:

- `final_dataset.parquet`
- `feature_columns.json`
- `train_test_laps.json`
- one fake `.joblib` model that has `predict`
- `linear_scaler.joblib`

Test:

- unknown model raises `ValueError`.
- valid model writes all anomaly artifact outputs under temp dir.
- `thresholds.json["model_name"]` equals selected model.
- progress reaches `100`.

- [ ] **Step 2: Implement model loader**

Required function:

```python
def load_scoring_inputs(model_name: str) -> tuple[Any, dict, dict[str, str]]:
```

It loads:

- `data/artifacts/models/{model_name}.joblib`
- `data/artifacts/models/feature_columns.json`
- split mapping from Task 5.

- [ ] **Step 3: Implement rescore**

Required function:

```python
def rescore_with_model(
    model_name: str,
    threshold_quantile: float | None,
    warning_quantile: float | None,
    progress: ProgressReporter,
) -> dict[str, Any]:
```

Algorithm:

1. Load model and contract.
2. Load train laps only using `cargar_tabla_division`.
3. Predict train residuals and compute thresholds.
4. Call refactored `puntuar_dataset_completo` with progress callback and split map.
5. Write `thresholds.json` with model name, quantiles, thresholds, source split, scored samples, and scored years.
6. Refresh static React export by calling `src.export.export_react.ejecutar_export_react()`.

- [ ] **Step 4: Implement route**

Routes:

```text
POST /api/config/active-model
POST /api/train/rescore
```

Both submit background tasks through `TaskManager`.

- [ ] **Step 5: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_scoring_service tests.test_backend_control_api
```

Expected: tests pass.

## Task 8: Re-Training Service

**Files:**
- Create: `backend/services/training_service.py`
- Modify: `src/train/train_baseline.py`
- Modify: `src/train/explain_model.py`
- Modify: `backend/routers/control.py`
- Test: `tests/test_backend_training_service.py`

- [ ] **Step 1: Write training service tests**

Mock expensive functions and assert order:

1. training
2. anomaly scoring
3. explainability
4. React export
5. data refresh event

- [ ] **Step 2: Refactor training entrypoint**

Add runtime options without breaking CLI:

```python
@dataclass(frozen=True)
class RuntimeTrainingOptions:
    run_cv: bool
    run_optuna: bool
    train_max_rows: int
    progress_callback: Callable[[float, str], None] | None = None
```

Add:

```python
def ejecutar_entrenamiento_runtime(options: RuntimeTrainingOptions) -> None:
    ...
```

This function temporarily overrides `config.train.run_cv`, `config.train.run_optuna`, and `config.train.train_max_rows`, then restores original values in `finally`.

- [ ] **Step 3: Implement training service**

Required API:

```python
def retrain_pipeline(request: RetrainRequest, progress: ProgressReporter) -> dict[str, Any]:
```

It calls:

- `ejecutar_entrenamiento_runtime`
- `src.train.explain_model.ejecutar_explicabilidad`
- `src.export.export_react.ejecutar_export_react`

- [ ] **Step 4: Add guarded route**

Route:

```text
POST /api/train/retrain
```

Return `403` unless `settings.enable_training_endpoint` is true. This prevents accidental full retraining during defense.

- [ ] **Step 5: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_training_service tests.test_backend_control_api
```

Expected: tests pass.

## Task 9: SSE Events And Task API

**Files:**
- Create: `backend/routers/events.py`
- Modify: `backend/app.py`
- Test: `tests/test_backend_events_api.py`

- [ ] **Step 1: Write tests**

Test:

- `GET /api/tasks` returns active task and history.
- `GET /api/tasks/{task_id}` returns a known task.
- missing task returns `404`.
- SSE formatter emits `event:` and `data:` lines.

- [ ] **Step 2: Implement routes**

Routes:

```text
GET /api/events
GET /api/tasks
GET /api/tasks/{task_id}
```

SSE payload format:

```text
event: task_progress
data: {"task_id":"...","percent":50,"message":"..."}
```

- [ ] **Step 3: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_events_api tests.test_backend_task_manager
```

Expected: tests pass.

## Task 10: React API Client, SSE Hook, And Control Panel

**Files:**
- Modify: `frontend/src/data/types.ts`
- Modify: `frontend/src/data/dashboardData.ts`
- Create: `frontend/src/data/useSSE.ts`
- Create: `frontend/src/components/ControlPanel.tsx`
- Modify: `frontend/src/components/Header.tsx`
- Modify: `frontend/src/components/DashboardLayout.tsx`
- Modify: `frontend/vite.config.ts`

- [ ] **Step 1: Add TypeScript types**

Add:

```typescript
export interface TaskRef { task_id: string }
export interface TaskStatus {
  id: string
  type: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  percent: number
  message: string
  started_at: string
  completed_at?: string | null
  error?: string | null
}
export interface PaginatedLaps {
  items: LapIndex[]
  total: number
  page: number
  limit: number
}
```

- [ ] **Step 2: Replace data client**

`dashboardData.ts` must expose:

```typescript
fetchGlobalState()
fetchLapsIndex()
fetchLapDetail(lapUid)
fetchFilters()
changeThreshold(body)
changeActiveModel(body)
rescore(body)
retrain(body)
fetchTasks()
```

All functions use `/api`.

- [ ] **Step 3: Implement SSE hook**

`useSSE` opens:

```typescript
new EventSource('/api/events')
```

It listens for:

- `task_started`
- `task_progress`
- `task_completed`
- `task_failed`
- `data_refreshed`

- [ ] **Step 4: Implement ControlPanel**

Controls:

- threshold quantile slider
- warning quantile slider
- active model select from `globalState.model_selection` or metadata
- Re-score button
- Re-train button disabled unless backend exposes training as enabled

- [ ] **Step 5: Wire refresh**

On `data_refreshed`, call existing dashboard loading flow again:

```typescript
await Promise.all([loadGlobalState(), loadLapsIndex()])
```

- [ ] **Step 6: Verify frontend**

Run:

```bash
cd frontend && npm run build
```

Expected: TypeScript and Vite build pass.

## Task 11: Serve Built Frontend From FastAPI

**Files:**
- Create: `backend/services/static_frontend.py`
- Modify: `backend/app.py`
- Test: `tests/test_backend_static_frontend.py`

- [ ] **Step 1: Write tests**

Test:

- when `frontend/dist/index.html` exists and `serve_frontend=True`, `/` returns HTML.
- when dist is missing, API still starts and `/api/health` works.

- [ ] **Step 2: Implement static serving**

Mount `StaticFiles` only when `frontend/dist` exists.

- [ ] **Step 3: Verify**

Run:

```bash
uv run python -m unittest tests.test_backend_static_frontend
```

Expected: tests pass.

## Task 12: Documentation And Final Verification

**Files:**
- Modify: `README.md`
- Modify: `docs/react_dashboard_data_export.md`
- Create: `docs/backend_dynamic_dashboard.md`

- [ ] **Step 1: Document commands**

README must include:

```bash
uv run python -m backend
cd frontend && npm run dev
cd frontend && npm run build
F1_SERVE_FRONTEND=1 uv run python -m backend
F1_ENABLE_TRAINING_ENDPOINT=1 uv run python -m backend
```

- [ ] **Step 2: Document safety model**

`docs/backend_dynamic_dashboard.md` must explain:

- parquets are the source of truth
- one background task at a time
- temp-file promotion
- retrain endpoint disabled by default
- static export remains available

- [ ] **Step 3: Run Python verification**

Run:

```bash
uv run black backend src/train/detect_anomalies.py src/train/train_baseline.py src/train/explain_model.py tests
uv run python -m unittest
```

Expected: all Python tests pass.

- [ ] **Step 4: Run frontend verification**

Run:

```bash
cd frontend && npm run build
```

Expected: frontend build passes.

- [ ] **Step 5: Run backend smoke test**

Run:

```bash
uv run python -m backend
```

Manual checks:

```text
GET http://127.0.0.1:8000/api/health
GET http://127.0.0.1:8000/api/global-state
GET http://127.0.0.1:8000/api/laps?limit=5
GET http://127.0.0.1:8000/api/filters
```

Expected: all return `200`.

## Self-Review

Spec coverage:

- Read endpoints are covered in Task 4.
- Threshold changes are covered in Task 6.
- Active model switching and full re-score are covered in Task 7.
- Full retrain is covered in Task 8.
- SSE and task history are covered in Task 9.
- React migration, task indicator, and controls are covered in Task 10.
- Single-port production serving is covered in Task 11.
- CLI compatibility is preserved by keeping defaults in `src/train/*` and adding runtime wrappers instead of replacing `main.py`.

Known hard parts:

- Current `anomaly_scores.parquet` writes `split="scored"`, so Task 5 must land before threshold quantiles can honestly use train residuals.
- `ProcessPoolExecutor` is not selected in the first implementation because joblib/sklearn objects and callbacks make serialization risky. The plan uses a single worker thread first; moving to processes is a performance refinement after correctness.
- Full retraining remains feature-flagged by `F1_ENABLE_TRAINING_ENDPOINT=1` because accidental retraining during the defense is operationally risky.

Execution recommendation:

- Implement Tasks 1-4 first and verify.
- Implement Tasks 5-7 only if Tasks 1-4 are stable.
- Implement Tasks 8-11 only after one real re-score completes locally.
