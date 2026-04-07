# Anomaly Inspection Memory Design

## Context

The pipeline currently completes training, evaluation, and anomaly scoring on the reduced 3-year subset, but it still crashes during phase 8 (`src/inspect_anomalies.py`) on a 16 GB machine.

Root cause investigation showed:

- Phase 7 (`src/detect_anomalies.py`) now completes successfully and writes its artifacts.
- The OOM happens after those artifacts are written.
- Phase 8 still calls `pd.read_parquet(FINAL_DATASET_FILE)` on the full processed dataset.
- `data/processed/final_dataset.parquet` is roughly 5.1 GB on disk and expands significantly in memory.
- Phase 8 only needs telemetry for a small set of laps: the top anomalous laps and their chosen reference laps.

The current implementation is therefore loading orders of magnitude more data than it uses.

## Goal

Keep the current anomaly inspection functionality, but make memory use proportional to the number of inspected laps instead of the full dataset size.

## Non-Goals

- No change to anomaly ranking logic.
- No change to the visual content of the plots unless needed for robustness.
- No rewrite of phase 7 output format beyond what phase 8 already consumes.
- No full pipeline redesign in this change.

## Constraints

- The project must remain usable on a 16 GB machine.
- The existing phase ordering in `main.py` should continue to work.
- The inspection phase should still produce:
  - comparison plots,
  - delta plots,
  - optional track plots,
  - `inspected_anomalies_summary.csv`.
- The solution must not rely on rebuilding the dataset.

## Options Considered

### Option A: Use only `anomaly_scores.parquet`

Read only the anomaly artifacts and avoid the base parquet entirely.

Pros:

- Lowest memory footprint.
- Smallest implementation surface.

Cons:

- Inspection becomes limited to columns already preserved in phase 7.
- Future plot improvements would require expanding phase 7 outputs.
- Tighter coupling between anomaly detection output and inspection needs.

### Option B: Read only required laps from `final_dataset.parquet`

Resolve the target laps and reference laps first, then load only those `LapUID` values and only the telemetry columns required by the plots.

Pros:

- Preserves current inspection functionality.
- Keeps access to original telemetry columns.
- Memory cost scales with inspected laps, not dataset size.
- Future visual work remains flexible.

Cons:

- Slightly more code than Option A.
- Requires careful separation between metadata loading and telemetry loading.

## Chosen Approach

Option B.

This fixes the actual memory problem without reducing inspection capability.

## Design

### 1. Split lightweight artifact loading from telemetry loading

`src/inspect_anomalies.py` will stop loading the full final dataset in `load_input_tables()`.

Instead:

- `anomaly_scores.parquet` and `anomaly_by_lap.parquet` are loaded first.
- These artifact tables are used to:
  - rank anomalous laps,
  - build the lap score table,
  - find reference laps.

The base telemetry parquet is not touched until the exact `LapUID` set is known.

### 2. Resolve the exact lap set before reading telemetry

After selecting top anomalous laps and their references, phase 8 will build a deduplicated set of required `LapUID` values:

- target anomalous laps,
- selected reference laps.

This set is expected to stay small, roughly up to `2 * ANOMALY_PLOTS_TOP_LAPS`, minus duplicates.

### 3. Read only required columns and only required laps

Add a dedicated telemetry loader for inspection that reads from `final_dataset.parquet` using parquet filters on `LapUID`.

The loader should request only the columns needed by the current plots and alignment logic:

- `LapUID`
- `SampleInLap`
- `Distance`
- `Speed`
- `Throttle`
- `Brake`
- `RPM`
- `X`
- `Y`
- optional metadata columns already used in summaries if needed locally

If some optional plotting columns are missing, the phase should degrade gracefully and skip only the affected plot.

### 4. Keep plot generation logic mostly unchanged

The plotting functions should continue to operate on merged per-lap frames.

The main behavioral change is upstream:

- smaller telemetry input,
- no full-dataset frame in memory,
- no global scan of the full dataset per run.

### 5. Improve robustness for partial failures

The inspection phase should tolerate missing data at lap level:

- if a target lap has no telemetry rows, record it and continue;
- if a reference lap has no telemetry rows, record it and continue;
- if alignment fails, record it and continue;
- if track coordinates are missing, still generate the non-track plots.

This keeps the phase from failing the entire pipeline because one inspected lap is incomplete.

## Data Flow

1. Load `anomaly_scores.parquet`.
2. Load `anomaly_by_lap.parquet`.
3. Rank top anomalous laps.
4. Resolve a reference lap for each target lap.
5. Build the required `LapUID` set.
6. Read only those laps from `final_dataset.parquet` with a restricted column list.
7. Merge telemetry and anomaly scores per lap.
8. Generate plots and write `inspected_anomalies_summary.csv`.

## Error Handling

- Missing anomaly artifact files: skip phase 8 with a clear message.
- Missing mandatory columns in anomaly artifacts: skip phase 8 with a clear message.
- Missing telemetry columns required for all plots: skip the phase with a clear message.
- Missing telemetry for a specific lap: record failure for that lap and continue.
- Reference not found: record failure for that lap and continue.

## Testing Strategy

Minimum verification for implementation:

- Run phase 8 against existing anomaly artifacts without loading the full dataset.
- Confirm `inspected_anomalies_summary.csv` is regenerated.
- Confirm at least one comparison plot is produced.
- Confirm memory behavior is improved enough that VS Code is not killed on the 16 GB machine.
- Confirm the phase still works when a track plot cannot be created.

## README Updates

The README should gain a short section documenting the memory-related operational issues found during experimentation:

- training had to be reduced by years and sampled by full laps;
- anomaly detection originally loaded too much data before being aligned with training filters;
- anomaly inspection was a separate memory bottleneck because it loaded the entire final parquet even though it only visualized a few laps;
- the final approach reads only the specific laps required for inspection;
- users on 16 GB machines should expect to tune configuration conservatively.

The README text should explain why each change was made, not just what changed.

## Implementation Boundaries

This change should be limited to:

- `src/inspect_anomalies.py`
- `README.md`

Only add config changes if implementation proves they are necessary.
