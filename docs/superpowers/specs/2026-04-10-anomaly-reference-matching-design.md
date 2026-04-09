# Anomaly Reference Matching Design

## Context

Phase 8 (`src/inspect_anomalies.py`) picks a reference lap before it loads the telemetry needed for the plots.

The current selector uses this order:

- same `Driver` and same `GP`,
- fallback to same `Driver` and same `Year`.

That rule has two problems:

- it can pick a lap from another season for the same GP even when a more comparable lap exists in the same season;
- it ignores lap context that the project already stores, such as `Stint`, `Compound`, `TyreLife`, and `FreshTyre`.

The visual comparison itself already uses a good alignment rule: both laps are aligned by `Distance`. This change should keep that part intact and improve only the reference selection.

The memory constraint from the previous phase 8 work still matters. The selector must stay lightweight and must not load full telemetry from `final_dataset.parquet` just to rank reference candidates.

## Goal

Make phase 8 choose a more defensible reference lap for each anomalous lap, using same-season race context first and tyre or stint metadata next, without turning the inspection step into a heavy data-loading phase.

## Non-Goals

- No change to anomaly detection in phase 7.
- No change to alignment by `Distance`.
- No full rewrite of `src/inspect_anomalies.py`.
- No new dependency.
- No configurable reference mode in `src/config.py` for this change. Phase 8 will use the contextual selector as its only behavior.

## Constraints

- Keep the current phase 8 structure recognizable:
  - `cargar_tablas_entrada`
  - `construir_tabla_puntuacion_vueltas`
  - `resolver_pares_inspeccion`
  - `buscar_vuelta_referencia`
  - `inspeccionar_una_vuelta`
  - `ejecutar_inspeccion_anomalias`
- Keep memory use proportional to the inspected laps.
- Read from `final_dataset.parquet` only the metadata columns needed for matching, not full telemetry.
- Keep the summary CSV backward compatible by preserving current columns and appending new ones.
- Keep the code easy to justify in a TFG discussion.

## Options Considered

### Option A: Keep the current selector and only add same-year priority

Pros:

- Smallest code change.
- No extra metadata table.

Cons:

- Still ignores tyre and stint context.
- Leaves the summary with little evidence about why a reference won.
- Does not solve the methodological weakness that motivated the change.

### Option B: Build a lightweight lap metadata table and rank contextual candidates

Pros:

- Uses the metadata that already exists in the dataset.
- Keeps the matching logic explicit and easy to explain.
- Preserves the current phase 8 flow.
- Adds little memory cost because it reads few columns and deduplicates by `LapUID`.

Cons:

- Adds a small helper layer for metadata loading and scoring.
- Requires a few more tests than the current selector.

### Option C: Precompute references in a previous phase

Pros:

- Could make phase 8 simpler at runtime.

Cons:

- Spreads phase 8 concerns into other phases.
- Increases pipeline coupling for a local inspection feature.
- Goes against the request to keep the change narrow.

## Chosen Approach

Option B.

Phase 8 will build a lightweight metadata table per lap, score candidate references with explicit rules, and keep the rest of the visual workflow intact.

## Design

### 1. Build a lap metadata table for phase 8

`cargar_tablas_entrada()` will still load:

- `anomaly_scores.parquet`
- `anomaly_by_lap.parquet`

It will also prepare a lightweight lap-level table with:

- `LapUID`
- `Year`
- `GP`
- `Driver`
- `LapNumber`
- `Stint`
- `Compound`
- `TyreLife`
- `FreshTyre`
- `mean_anomaly_score`
- `max_anomaly_score`

`anomaly_by_lap.parquet` already provides:

- `LapUID`
- `Year`
- `GP`
- `Driver`
- `LapNumber`
- anomaly aggregates

`final_dataset.parquet` will only provide the missing metadata columns:

- `LapUID`
- `Stint`
- `Compound`
- `TyreLife`
- `FreshTyre`

Phase 8 will read only those columns, deduplicate by `LapUID`, and merge them into the lap-level table.

This keeps the metadata load cheap and avoids touching telemetry columns before the exact plot set is known.

### 2. Keep `buscar_vuelta_referencia()` as the public entry point

The module will keep `buscar_vuelta_referencia(...)` so the phase structure stays familiar.

Internally, the function will call a new contextual selector, for example:

- `construir_tabla_candidatos_referencia(...)`
- `puntuar_candidatos_referencia(...)`
- `buscar_vuelta_referencia_contextual(...)`

The exact helper names can stay flexible, but `buscar_vuelta_referencia(...)` will remain the single entry point used by `resolver_pares_inspeccion(...)`.

### 3. Candidate scopes

For a target lap, the selector will exclude the target `LapUID` and try candidate scopes in this order:

1. same `Driver`, same `Year`, same `GP`
2. same `Driver`, same `Year`
3. same `Driver`, same `GP`

If no candidates exist in any scope, the selector will return:

- `None`
- `"not_found"`

The chosen scope will also be stored in the output summary as `reference_match_scope`.

### 4. Candidate ranking inside each scope

Inside one scope, the selector will sort candidates with a stable lexicographic ranking:

1. same `Compound` first
2. same `FreshTyre` first
3. same `Stint` first when both laps have a valid stint value
4. smaller absolute `TyreLife` difference
5. smaller absolute `LapNumber` difference
6. smaller `mean_anomaly_score`
7. smaller `LapUID` as a stable final tie-breaker

This ranking avoids an opaque weighted formula. You can explain each comparison in plain language and you can show it in the final summary.

### 5. Missing metadata handling

The selector should stay usable when some metadata is missing:

- if `Compound` is missing on either lap, the candidate does not gain the `same Compound` preference;
- if `FreshTyre` is missing on either lap, the candidate does not gain that preference;
- if `Stint` is missing on either lap, the candidate does not gain the `same Stint` preference;
- if `TyreLife` is missing on either lap, its difference is treated as unknown and ranked after known differences;
- if `LapNumber` is missing, its difference is treated as unknown and ranked after known differences.

The selector should degrade gracefully instead of failing the whole phase.

### 6. Richer summary output

`inspeccionar_una_vuelta()` will keep the current summary fields and append:

- `reference_year`
- `reference_gp`
- `reference_lap_number`
- `reference_compound`
- `reference_tyre_life`
- `reference_fresh_tyre`
- `reference_stint`
- `reference_match_scope`
- `reference_match_score`

`reference_match_score` will store an explainable text summary of the winning ranking tuple, for example:

`compound=1|fresh=1|stint=0|tyre_life_diff=2|lap_diff=1|ref_mean=0.31`

This field gives the tutor a short audit trail for why the selector chose that lap.

If no reference exists, these new fields should be empty except:

- `reference_match_scope = "not_found"`

### 7. Plot titles

The figures should stay readable.

`guardar_figura_principal()` will update the title to include:

- target `Driver`
- target `GP`
- target `Year`
- `reference_match_scope`

If there is room, the title can also include a short reference context line with:

- `Compound`
- `FreshTyre`
- `Stint`
- `TyreLife`

No change is needed in the alignment logic or in the plotted channels.

## Data Flow

1. Load anomaly artifacts.
2. Build the lap score table.
3. Build the lightweight lap metadata table.
4. Select the top anomalous laps.
5. Resolve one contextual reference per target lap.
6. Collect required `LapUID` values for target and reference laps.
7. Read only the required telemetry rows and plotting columns from `final_dataset.parquet`.
8. Align target and reference by `Distance`.
9. Generate plots.
10. Write `inspected_anomalies_summary.csv` with the richer reference metadata.

## Testing Strategy

Add or extend unit tests in `tests/test_inspect_anomalies.py` for:

- metadata table creation from a small parquet sample with only required columns;
- preference for same `Driver` + same `Year` + same `GP` over same `Driver` + same `GP` from another year;
- ranking by `Compound`;
- ranking by `FreshTyre`;
- ranking by `Stint`;
- ranking by `TyreLife` difference;
- ranking by `LapNumber` difference;
- final tie-break by lower `mean_anomaly_score`;
- fallback to same `Driver` + same `Year`;
- fallback to same `Driver` + same `GP`;
- `not_found` when no valid candidate exists.

Keep existing tests for restricted telemetry loading.

## Documentation Updates

Update the phase 8 section in `README.md` to explain:

- the old selector weakness;
- the new same-driver, same-year, same-GP priority;
- the contextual ranking by tyre and stint metadata;
- the fact that phase 8 still reads telemetry only for the selected laps;
- the richer summary columns that describe the reference choice.

## Implementation Boundaries

This change should stay limited to:

- `src/inspect_anomalies.py`
- `README.md`
- `tests/test_inspect_anomalies.py`

`src/config.py` should only change to remove the now-unused `ANOMALY_REFERENCE_MODE` entry and any phase 8 message tied to that setting.
