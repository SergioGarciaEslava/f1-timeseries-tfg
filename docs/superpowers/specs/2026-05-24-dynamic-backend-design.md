# Dynamic Backend — FastAPI para Dashboard Interactivo

## Resumen

Reemplazar la arquitectura de JSONs estaticos pregenerados por un backend FastAPI que sirve
datos bajo demanda desde los parquets del pipeline. El frontend pasa de leer archivos a
consultar un API REST. Ademas de servir datos, el backend expone controles para:

- Cambiar umbrales de anomalia en vivo
- Cambiar el modelo activo (de los 6 entrenados)
- Re-puntuar el dataset completo con nuevos parametros
- Lanzar re-entrenamiento completo (CV + Optuna + fit + scoring)

Operaciones largas se ejecutan en background con reporte de progreso via SSE.

## Decisiones de arquitectura

| Decision | Eleccion | Motivo |
|----------|----------|--------|
| Framework | FastAPI | Async nativo, tipado Pydantic, OpenAPI gratis |
| Tareas largas | ProcessPoolExecutor + queue | Sin infraestructura extra (no Redis/Celery) |
| Progreso | Server-Sent Events (SSE) | Unidireccional servidor->cliente, sin WS complexity |
| Deploy | Solo local, un comando | Para defensa de TFG: `uv run python -m backend` |
| Frontend en prod | Servido por FastAPI como static files | Un solo puerto, zero-config |

## Estructura de archivos

```text
backend/
  __main__.py          # uvicorn entrypoint
  app.py               # FastAPI app, lifespan, middleware
  config.py            # Settings del servidor (puerto, CORS, paths)
  state.py             # ServerState dataclass (modelo activo, task, etc.)
  routers/
    data.py            # GET endpoints: global-state, laps, lap detail
    control.py         # POST endpoints: threshold, model, rescore, retrain
    events.py          # GET /api/events (SSE stream)
  services/
    data_service.py    # Lee parquets, filtra, pagina (reutiliza src/export/data.py)
    scoring_service.py # Re-scoring con modelo existente
    training_service.py# Re-entrenamiento completo (invoca src/train/)
    task_manager.py    # Gestiona background tasks y reporta progreso
  schemas/
    responses.py       # Pydantic models para respuestas API
    requests.py        # Pydantic models para body de POSTs
```

## Endpoints

### Datos (lectura)

```
GET /api/global-state
  -> GlobalStateResponse (modelo, metricas, umbrales, SHAP global, KPIs)

GET /api/laps?year=&gp=&driver=&severity=&sort=&page=1&limit=50
  -> PaginatedLapsResponse { items: LapIndex[], total: int, page: int }

GET /api/laps/{lap_uid}
  -> LapDetailResponse (metadata, telemetry, reference, shap_local)

GET /api/laps/{lap_uid}/shap?sample={sample_in_lap}
  -> ShapLocalResponse (features + values para muestra especifica)

GET /api/filters
  -> FiltersResponse { years: int[], gps: str[], drivers: str[], severities: str[] }
```

### Control (mutacion)

```
POST /api/config/threshold
  Body: { threshold_quantile: float, warning_quantile: float }
  -> 202 Accepted { task_id: str }
  Efecto: recalcula umbrales sobre residuales de train, re-asigna severidades

POST /api/config/active-model
  Body: { model_name: str }
  -> 202 Accepted { task_id: str }
  Efecto: cambia modelo activo, re-puntua dataset completo, recalcula umbrales

POST /api/train/rescore
  Body: { threshold_quantile?: float, warning_quantile?: float }
  -> 202 Accepted { task_id: str }
  Efecto: scoring completo del dataset con modelo activo + parametros dados

POST /api/train/retrain
  Body: { run_cv: bool, run_optuna: bool, train_max_rows?: int }
  -> 202 Accepted { task_id: str }
  Efecto: ciclo completo de entrenamiento -> scoring -> SHAP
```

### Progreso (SSE)

```
GET /api/events
  -> text/event-stream
  Eventos:
    event: task_started   data: { task_id, type, started_at }
    event: task_progress  data: { task_id, percent, message }
    event: task_completed data: { task_id, duration_s }
    event: task_failed    data: { task_id, error }
    event: data_refreshed data: { timestamp }
```

### Tareas

```
GET /api/tasks/{task_id}
  -> TaskStatusResponse { id, type, status, percent, message, started_at, completed_at }

GET /api/tasks
  -> TaskListResponse { active: Task | null, history: Task[] }
```

## Estado del servidor

```python
@dataclass
class ServerState:
    active_model: str
    threshold: float
    warning_threshold: float
    thresholds_raw: dict          # thresholds.json completo
    model_metadata: dict          # model_metadata.json completo
    available_models: list[str]   # modelos con .joblib en disco
    current_task: Task | None
    task_history: list[Task]      # ultimas 10
    last_data_refresh: datetime

    @classmethod
    def from_disk(cls) -> "ServerState":
        """Inicializa leyendo artefactos del pipeline."""
        ...
```

Se construye al arrancar leyendo `thresholds.json`, `model_metadata.json` y listando
`*.joblib`. Se actualiza en memoria cuando una tarea completa. No persiste estado propio
a disco — siempre se puede reconstruir desde artefactos.

## Gestion de tareas largas

```
Usuario lanza POST /api/train/retrain
  -> backend crea Task(id=uuid, type="retrain", status="running")
  -> guarda en ServerState.current_task
  -> lanza en ProcessPoolExecutor (proceso separado, no bloquea asyncio)
  -> el worker escribe progreso a multiprocessing.Queue
  -> un asyncio.Task lee la queue y emite SSE a todos los listeners
  -> al completar: actualiza ServerState, emite "data_refreshed"
  -> el frontend detecta "data_refreshed" y refresca datos automaticamente
```

Solo una tarea pesada a la vez. Si hay una corriendo, el POST devuelve `409 Conflict`.

## Flujo de re-scoring (POST /api/config/active-model)

1. Cargar modelo `.joblib` + scaler + feature_columns del modelo elegido
2. Leer `final_dataset.parquet` por lotes (filtro pyarrow por LapUID chunks)
3. Predecir y calcular residuales
4. Recalcular umbral (quantile sobre residuales de train)
5. Asignar severidades
6. Sobreescribir `anomaly_scores.parquet` y resúmenes
7. Actualizar ServerState
8. Emitir SSE `data_refreshed`

Tiempo estimado: ~30-90s para 535MB de scores.

## Flujo de re-entrenamiento (POST /api/train/retrain)

1. Reutiliza `src/train/train_baseline.py` con los parametros del body
2. Reporta progreso por fase: "CV fold 1/5", "Optuna trial 3/8", "Training LightGBM"
3. Al terminar: ejecuta scoring + SHAP automaticamente
4. Actualiza artefactos en disco
5. Refresca ServerState
6. Emite SSE `task_completed` + `data_refreshed`

Tiempo estimado: 5-60 min dependiendo de parametros.

## Cambios en el frontend

### Capa de datos (`dashboardData.ts`)

```typescript
const API_BASE = '/api';

export async function fetchGlobalState(): Promise<GlobalState> {
  const res = await fetch(`${API_BASE}/global-state`);
  return res.json();
}

export async function fetchLaps(filters: LapFilters): Promise<PaginatedLaps> {
  const params = new URLSearchParams(filters);
  const res = await fetch(`${API_BASE}/laps?${params}`);
  return res.json();
}

export async function fetchLapDetail(lapUid: string): Promise<LapDetail> {
  const res = await fetch(`${API_BASE}/laps/${lapUid}`);
  return res.json();
}

export async function changeThreshold(body: ThresholdConfig): Promise<TaskRef> {
  const res = await fetch(`${API_BASE}/config/threshold`, { method: 'POST', ... });
  return res.json();
}

// etc.
```

### Nuevo hook: `useSSE`

```typescript
function useSSE(onEvent: (event: SSEEvent) => void) {
  useEffect(() => {
    const source = new EventSource('/api/events');
    source.addEventListener('data_refreshed', () => onEvent({ type: 'refresh' }));
    source.addEventListener('task_progress', (e) => onEvent(JSON.parse(e.data)));
    return () => source.close();
  }, []);
}
```

### Nuevos componentes UI

- **ControlPanel** — panel colapsable con:
  - Slider de `threshold_quantile` (0.90 - 0.999)
  - Slider de `warning_quantile` (0.80 - 0.99)
  - Selector de modelo activo (dropdown de los 6)
  - Boton "Re-score" y "Re-train"
- **TaskIndicator** — barra de progreso fija en la parte superior cuando hay tarea activa
- **Paginacion** en la sidebar (infinite scroll o paginas)
- **Filtros dinamicos** — selects de year/GP/driver que se llenan desde `/api/filters`

### Proxy de Vite en desarrollo

```typescript
// vite.config.ts
export default defineConfig({
  server: {
    proxy: { '/api': 'http://localhost:8000' }
  }
});
```

## Lo que NO cambia

- `main.py` y el pipeline CLI siguen funcionando igual
- `src/train/`, `src/data/`, `src/export/data.py` se reutilizan tal cual
- Los parquets son la fuente de verdad
- El frontend sigue siendo React + Vite + TypeScript
- Los componentes visuales existentes no cambian (mapa, graficos, SHAP)
- La fase de export (`export_react.py`) sigue disponible para generar snapshot estatico

## Dependencias nuevas

```toml
# pyproject.toml
[project.optional-dependencies]
backend = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "sse-starlette>=2.0",
    "pydantic>=2.0",
]
```

## Ejecucion

```bash
# Desarrollo (2 terminales)
uv run python -m backend          # FastAPI en :8000
cd frontend && npm run dev        # Vite en :5173, proxy /api -> :8000

# Produccion (un comando)
cd frontend && npm run build      # genera dist/
uv run python -m backend --serve-frontend  # FastAPI sirve dist/ + API en :8000
```

## Riesgos y mitigaciones

| Riesgo | Mitigacion |
|--------|-----------|
| Re-training crashea y corrompe artefactos | Escribir a .tmp + rename atomico (patron existente) |
| Dataset de 3.7GB no cabe en RAM para re-score | Leer por lotes de LapUID con pyarrow filters |
| Multiples peticiones concurrentes durante re-score | Mutex: solo 1 tarea pesada a la vez (409 si busy) |
| Frontend queda stale tras re-score | SSE `data_refreshed` dispara refetch automatico |
| SSE se desconecta | Reconnect automatico con EventSource (nativo del browser) |

## Criterios de exito

1. `uv run python -m backend` levanta el servidor sin errores
2. El frontend puede navegar todas las vueltas (no solo top N)
3. Cambiar el modelo activo re-puntua y el frontend se actualiza automaticamente
4. Cambiar umbrales re-asigna severidades en <30s
5. Re-entrenamiento reporta progreso y actualiza datos al terminar
6. El pipeline CLI (`main.py`) sigue funcionando sin cambios
