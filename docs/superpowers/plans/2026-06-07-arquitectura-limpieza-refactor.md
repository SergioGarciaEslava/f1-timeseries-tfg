# Architecture Cleanup And Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Apply the architecture audit findings in small, testable changes without breaking the F1 telemetry anomaly pipeline.

**Architecture:** Treat the audit as a sequence of independent PR-sized waves: repository hygiene, low-risk cleanup, test coverage, shared training/export helpers, coupling fixes, then large module decomposition. Keep pipeline contracts stable: `LapUID` split by full lap, `y_delta_d_1s` target, TSFEL features, persisted artifacts, and 1 Hz sampling. Do not merge large modules just to reduce file count; extract only when the change makes the code easier to test or explain.

**Tech Stack:** Python, pandas, numpy, scikit-learn, TSFEL, pyarrow, joblib, unittest, uv, Git.

---

## Scope Check

The audit covers several independent subsystems: repository hygiene, data extraction/building, training, anomaly scoring, explainability, React export, documentation, and tests. Execute this as a task sequence with one commit per task. If time is tight, finish Tasks 1-8 first; those give the best risk/reward before the TFG deadline.

Do not run expensive pipeline phases unless a task explicitly asks for them. Use `uv run python -m unittest` for verification and smaller targeted tests during development.

## File Structure

- Modify `.gitignore`: stop hiding project docs and decide lockfile tracking; ignore local dumps and root one-shot scripts.
- Modify `docs/2026-06-07-auditoria-arquitectura.md`: keep it aligned after implementation.
- Modify `docs/conceptos_a_dominar.md`: remove outdated `bfill` statement.
- Modify `docs/2026-05-06-auditoria-bugs-proyecto.md`: correct stale test coverage notes.
- Move obsolete Streamlit docs into `docs/historico/`.
- Modify `src/config/config.py`: remove unused anomaly field and optionally move rosters.
- Create `src/config/rosters.py`: static F1 GP/driver data if Task 13 is executed.
- Create `src/data/splitting.py`: shared lap split function currently living in `src/train/data_loading.py`.
- Modify `src/data/feature_selection.py`: import split from `src.data.splitting`.
- Modify `src/train/data_loading.py`: import split from `src.data.splitting`; keep train-specific loading there.
- Verify `src/data/cleaning.py`: the "duplicated numeric fill" from the audit is a false positive; only confirm leakage-safe filling, do not edit.
- Modify `src/data/features.py`: make TSFEL helper names private and cache TSFEL statistical config.
- Modify `src/data/extraction.py`: compute resampling rule once per driver loop.
- Modify `src/data/parquet_io.py`: make cross-module parquet writer/iterator public.
- Modify `src/data/build_base_dataset.py`, `src/data/build_final_dataset.py`, `src/train/detect_anomalies.py`: update parquet IO imports.
- Create `src/train/artifact_paths.py`: shared paths for model/evaluation/anomaly artifacts.
- Modify `src/train/train_baseline.py`, `src/train/evaluate_models.py`, `src/train/detect_anomalies.py`, `src/train/inspect_anomalies.py`, `src/train/explain_model.py`: use shared paths and helpers.
- Modify `src/train/models.py`: add reusable fit/evaluate helper and optional scaler parameter for prediction.
- Modify `src/export/data.py`, `src/export/export_react.py`: unify telemetry loading and rely on score normalization.
- Modify `src/train/inspect_anomalies.py`: first extract Procrustes math; only later split into submodules.
- Create or modify tests under `tests/`: `test_cleaning.py`, `test_features.py`, `test_models.py`, `test_dashboard_data.py`, `test_inspect_anomalies_reference.py`, `test_data_loading.py`, `test_explain_model.py`, `test_train_baseline.py`, `test_model_contract.py`.

## Global Rules For Every Task

- [ ] **Step 0.0: Work on a dedicated branch, never on `main`**

This plan produces ~18 commits. Do not commit them directly to `main`.

```bash
git switch -c feature/arquitectura-limpieza
git branch --show-current
```

Expected: prints `feature/arquitectura-limpieza`. If you prefer isolation from the current workspace, create a worktree instead and run the plan there. Open a PR at the end; do not push or merge without explicit user approval.

- [ ] **Step 0.1: Check flags before running pipeline phases**

Read `src/config/config.py` and confirm no expensive phase is enabled by accident:

```bash
rg -n "run_.*phase|run_react_export|run_explainability|run_mode" src/config/config.py
```

Expected: command prints `PipelineConfig` and `ExtractConfig`. Do not run `uv run python main.py` in this plan unless a later task explicitly asks for it.

- [ ] **Step 0.2: Run baseline tests once**

```bash
uv run python -m unittest
```

Expected: either PASS, or known pre-existing failures recorded before edits. If this fails, capture the failing test names in the task commit message or session notes.

- [ ] **Step 0.3: Use one commit per task**

Commit format:

```bash
git add <paths touched by current task>
git commit -m "chore: <short task summary>"
```

Expected: one commit per completed task. Do not mix cleanup, tests, and refactors in the same commit.

---

### Task 1: Fix Repository Hygiene

**Files:**
- Modify: `.gitignore`
- No tests required

- [ ] **Step 1: Edit `.gitignore`**

Remove these lines if present:

```gitignore
uv.lock
docs/
```

Add this block near the project-specific ignores:

```gitignore
# Local one-shot debug scripts and LLM context dumps
repomix-output.xml
TFG.zip
fix_*.py
test_*.py
```

Keep `/data/`, `/cache/`, `.worktrees/`, `.superpowers/`, `AGENTS.md`, `GEMINI.md`, `.codex`, and `node_modules/` ignored.

**Scope decision before committing:** today `docs/` is ignored *in full*. Removing that line surfaces the entire `docs/` tree (dozens of `.md`: audits, plans, specs) as untracked. Decide what to version:

- Option A (recommended): track all of `docs/` now and let Task 3 archive the obsolete ones. Run `git add docs/` in Step 3 instead of only the audit file.
- Option B: track only selected docs; add them explicitly and leave the rest untracked.

Note: `*.log` stays in `.gitignore`, so `docs/memoria_tfg.log` remains ignored. Leave it ignored unless you decide otherwise.

- [ ] **Step 2: Verify docs and lockfile are visible to Git**

```bash
git status --short --ignored docs/2026-06-07-auditoria-arquitectura.md uv.lock
```

Expected: the audit file and `uv.lock` no longer appear with `!!`.

- [ ] **Step 3: Commit**

With Option A (track all docs):

```bash
git add .gitignore docs uv.lock
git commit -m "chore: track docs and lockfile"
```

With Option B (selected docs only), replace `docs` with the explicit paths you chose.

Expected: commit succeeds. If `uv.lock` does not exist, omit it from `git add` and mention that in the commit message body.

---

### Task 2: Remove Root One-Shot Scripts And Local Dumps

**Files:**
- Delete: `fix_inspect.py`
- Delete: `fix_inspect_2.py`
- Delete: `test_inspect.py`
- Delete: `test_json.py`
- Delete: `test_json2.py`
- Delete: `test_overlap.py`
- Delete: `test_plot_data.py`
- Delete: `test_samples.py`
- Delete if not needed locally: `repomix-output.xml`
- Keep local backup only outside repo: `TFG.zip`

- [ ] **Step 1: List files before deleting**

```bash
find . -maxdepth 1 -type f \( -name 'fix_inspect*.py' -o -name 'test_*.py' -o -name 'repomix-output.xml' -o -name 'TFG.zip' \) -printf '%p %s\n'
```

Expected: prints the root debug scripts and local dump files.

- [ ] **Step 2: Delete only disposable scripts and context dump**

```bash
rm fix_inspect.py fix_inspect_2.py test_inspect.py test_json.py test_json2.py test_overlap.py test_plot_data.py test_samples.py repomix-output.xml
```

Expected: command succeeds. If a file is already absent, remove that filename from the command and rerun.

- [ ] **Step 3: Leave `TFG.zip` ignored unless the user asks to delete it**

```bash
git status --short --ignored TFG.zip
```

Expected: `TFG.zip` appears ignored with `!!` or is absent. Do not delete it without explicit user approval because it may be a personal backup.

- [ ] **Step 4: Commit**

```bash
git add -u
git commit -m "chore: remove root debug scripts"
```

Expected: commit contains only deleted root scripts and `repomix-output.xml`.

---

### Task 3: Archive Obsolete Streamlit Documentation

**Files:**
- Create: `docs/historico/`
- Move: `docs/auditoria_dashboard.md`
- Move: `docs/2026-05-03-plan-mejoras-dashboard.md`
- Move: `docs/2026-05-03-plan-mejoras-charts.md`
- Review: `docs/auditoria_ml_dashboard.md`
- Modify: `docs/conceptos_a_dominar.md`
- Modify: `docs/2026-05-06-auditoria-bugs-proyecto.md`

- [ ] **Step 1: Create archive directory**

```bash
mkdir -p docs/historico
```

Expected: `docs/historico/` exists.

- [ ] **Step 2: Move fully obsolete Streamlit docs**

```bash
git mv docs/auditoria_dashboard.md docs/historico/auditoria_dashboard.md
git mv docs/2026-05-03-plan-mejoras-dashboard.md docs/historico/2026-05-03-plan-mejoras-dashboard.md
git mv docs/2026-05-03-plan-mejoras-charts.md docs/historico/2026-05-03-plan-mejoras-charts.md
```

Expected: files move under `docs/historico/`.

- [ ] **Step 3: Update `docs/conceptos_a_dominar.md` leakage text**

Find:

```markdown
Los canales discretos (`Brake`, `DRS`, `nGear`) se rellenan con `ffill` + `bfill`
```

Replace with:

```markdown
Los canales discretos (`Brake`, `DRS`, `nGear`) se rellenan sin mirar al futuro: primero se propaga el último valor conocido cuando aplica y después los huecos restantes se llevan a `0`.
```

Find any statement that says `bfill` is still used as a normal strategy for discrete telemetry. Replace it with:

```markdown
`bfill` no debe usarse en canales discretos de telemetría porque trae información futura dentro de la vuelta.
```

- [ ] **Step 4: Correct stale test statement in `docs/2026-05-06-auditoria-bugs-proyecto.md`**

Find the line that says:

```markdown
- `inspect_anomalies.py`: sin tests
```

Replace with:

```markdown
- `inspect_anomalies.py`: tiene cobertura parcial en `tests/test_inspect_anomalies_reference.py`; faltan tests de plots, carga incremental y casos sin referencia.
```

- [ ] **Step 5: Verify documentation references**

```bash
rg -n "src/dashboard|bfill|inspect_anomalies.py.*sin tests" docs README.md
```

Expected: remaining `src/dashboard` references only appear in archived docs or historical plans/specs. Remaining `bfill` references describe a removed problem or explicitly say it must not be used.

- [ ] **Step 6: Commit**

```bash
git add docs
git commit -m "docs: archive obsolete dashboard notes"
```

Expected: commit contains docs moves and targeted text updates.

---

### Task 4: Add Direct Tests For Cleaning And Feature Basics

**Files:**
- Create: `tests/test_cleaning.py`
- Create or Modify: `tests/test_features.py`
- Verify only: `src/data/cleaning.py` (Task 5)
- Modify: `src/data/features.py` in later tasks

**These are characterization tests.** The exact numeric assertions below (`AngleChange`, `Speed_mean`, target wrapping, etc.) were written from the audit, not observed at runtime. The function signatures are confirmed to exist, so imports will resolve, but before treating any assertion as truth: run the test, observe the real output, and adjust the expected values to match current behavior. Their purpose is to freeze existing behavior before refactors, not to impose new behavior. (`es_vuelta_limpia` uses `.get(..., False)`, so the missing-`IsAccurate` test returns `False` cleanly — that one is safe as written.)

- [ ] **Step 1: Create `tests/test_cleaning.py`**

```python
"""Tests for data cleaning rules."""

import unittest

import numpy as np
import pandas as pd

from src.data.cleaning import (
    es_vuelta_limpia,
    normalizar_tipos_y_valores_faltantes,
    unir_meteorologia_en_vuelta,
)


class TestCleaning(unittest.TestCase):
    def test_es_vuelta_limpia_rejects_missing_accuracy(self):
        lap = pd.Series(
            {
                "TrackStatus": "1",
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
                "Deleted": False,
            }
        )

        self.assertFalse(es_vuelta_limpia(lap, clean_track_status="1"))

    def test_es_vuelta_limpia_accepts_green_accurate_no_pit(self):
        lap = pd.Series(
            {
                "IsAccurate": True,
                "TrackStatus": "1",
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
                "Deleted": False,
            }
        )

        self.assertTrue(es_vuelta_limpia(lap, clean_track_status="1"))

    def test_normalizar_tipos_rellena_continuas_sin_bfill(self):
        data = pd.DataFrame(
            {
                "Speed": [np.nan, 200.0, np.nan],
                "RPM": [10000.0, np.nan, 11000.0],
                "Brake": [False, True, False],
                "Rainfall": ["false", "true", ""],
                "Compound": [None, "SOFT", None],
            }
        )

        result = normalizar_tipos_y_valores_faltantes(data)

        self.assertEqual(result["Speed"].tolist(), [0.0, 200.0, 200.0])
        self.assertEqual(result["RPM"].tolist(), [10000.0, 10000.0, 11000.0])
        self.assertEqual(result["Brake"].tolist(), [0, 1, 0])
        self.assertEqual(result["Rainfall"].tolist(), [0, 1, 0])
        self.assertEqual(result["Compound"].tolist(), ["Unknown", "SOFT", "Unknown"])

    def test_unir_meteorologia_en_vuelta_usa_ultimo_dato_pasado(self):
        lap = pd.DataFrame(
            {
                "Time": pd.to_timedelta([1, 3, 5], unit="s"),
                "Speed": [100.0, 110.0, 120.0],
            }
        )
        weather = pd.DataFrame(
            {
                "Time": pd.to_timedelta([0, 4], unit="s"),
                "TrackTemp": [20.0, 25.0],
            }
        )

        result = unir_meteorologia_en_vuelta(lap, weather)

        self.assertEqual(result["TrackTemp"].tolist(), [20.0, 20.0, 25.0])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Create `tests/test_features.py`**

```python
"""Tests for basic feature engineering."""

import unittest

import numpy as np
import pandas as pd

from src.data.features import (
    anadir_columna_objetivo,
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
)


class TestFeatures(unittest.TestCase):
    def test_anadir_columna_objetivo_usa_distancia_futura(self):
        lap = pd.DataFrame({"Distance": [0.0, 10.0, 25.0, 40.0]})

        result = anadir_columna_objetivo(lap, sample_rate_hz=1, target_seconds=1)

        self.assertEqual(result["y_delta_d_1s"].iloc[:3].tolist(), [10.0, 15.0, 15.0])
        self.assertTrue(pd.isna(result["y_delta_d_1s"].iloc[3]))

    def test_anadir_variables_fisicas_envuelve_cambio_de_angulo(self):
        lap = pd.DataFrame(
            {
                "Speed": [36.0, 72.0, 36.0],
                "X": [0.0, -1.0, -2.0],
                "Y": [0.0, -0.01, 0.01],
            }
        )

        result = anadir_variables_fisicas(lap, sample_rate_hz=1)

        self.assertEqual(result["Acceleration"].round(3).tolist(), [0.0, 10.0, -10.0])
        self.assertLess(float(result["AngleChange"].iloc[2]), np.pi / 2)

    def test_anadir_variables_ventana_movil_conserva_filas(self):
        lap = pd.DataFrame(
            {
                "Speed": [100.0, 120.0],
                "Throttle": [10.0, 20.0],
                "RPM": [9000.0, 9500.0],
                "Acceleration": [0.0, 5.0],
                "AngleChange": [0.0, 0.1],
                "Brake": [0, 1],
            }
        )

        result = anadir_variables_ventana_movil(
            lap, sample_rate_hz=1, window_seconds=2
        )

        self.assertEqual(len(result), 2)
        self.assertIn("Speed_mean", result.columns)
        self.assertEqual(result["Speed_mean"].round(1).tolist(), [100.0, 110.0])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 3: Run new tests**

```bash
uv run python -m unittest tests.test_cleaning tests.test_features
```

Expected: tests pass before implementation except the duplicated `fillna(0)` cleanup will not produce a failure because it is behavior-preserving. Keep these tests as regression coverage before Task 5.

- [ ] **Step 4: Commit**

```bash
git add tests/test_cleaning.py tests/test_features.py
git commit -m "test: cover cleaning and feature basics"
```

Expected: commit contains only tests.

---

### Task 5: Apply Low-Risk Cleaning And Config Cleanup

**Files:**
- Verify only (no edit): `src/data/cleaning.py`
- Modify: `src/config/config.py`
- Modify: `src/train/detect_anomalies.py`

- [ ] **Step 1: Verify there is no duplicated numeric fill (audit false positive)**

The audit claimed two consecutive identical `fillna(0)` lines in `src/data/cleaning.py`. Verified against the code: there is only one (around line 120). The other `fillna(0)` matches are unrelated (binary fallback at ~line 80, a docstring at ~line 86). Confirm and move on:

```bash
rg -n "fillna\(0\)" src/data/cleaning.py
```

Expected: a single `normalized_data[numeric_columns].fillna(0)` assignment. Do not edit; there is nothing to deduplicate.

- [ ] **Step 2: Remove unused anomaly model config**

In `src/config/config.py`, remove this field from `AnomalyConfig`:

```python
    model_name: str = "best"
```

- [ ] **Step 3: Remove unused JSON scalar helper**

In `src/train/detect_anomalies.py`, delete this function:

```python
def _a_valor_json(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        if np.isnan(number):
            return None
        return number
    if pd.isna(value):
        return None
    return value
```

Keep the `Any` import because `puntuar_dataset_completo` still uses it.

- [ ] **Step 4: Run targeted tests**

```bash
uv run python -m unittest tests.test_cleaning tests.test_detect_anomalies
```

Expected: PASS.

- [ ] **Step 5: Format touched Python**

```bash
uv run black src/config/config.py src/train/detect_anomalies.py tests/test_cleaning.py
```

Expected: files formatted with no syntax errors.

- [ ] **Step 6: Commit**

```bash
git add src/config/config.py src/train/detect_anomalies.py tests/test_cleaning.py
git commit -m "chore: remove unused anomaly config and json helper"
```

Expected: commit contains only low-risk cleanup. `src/data/cleaning.py` is not modified in this task (Step 1 was verification only), so do not add it.

---

### Task 6: Remove Or Reuse Dead Export And Inspection Helpers

**Files:**
- Modify: `src/data/feature_selection.py`
- Modify: `src/train/inspect_anomalies.py`
- Modify: `src/export/data.py`
- Modify: `src/export/export_react.py` in Task 11 if `cargar_telemetria_vuelta` is reused

- [ ] **Step 1: Remove unused `muestrear_vueltas`**

In `src/data/feature_selection.py`, delete:

```python
def muestrear_vueltas(base_data: pd.DataFrame, max_laps: int) -> pd.DataFrame:
    """Toma una muestra aleatoria controlada de vueltas para limitar el uso de RAM.

    Recibe:
        base_data: DataFrame base sobre el que se hace el muestreo.
        max_laps: Numero maximo de vueltas que se quiere conservar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    selected_laps = seleccionar_laps_muestra(base_data["LapUID"], max_laps)
    return base_data[base_data["LapUID"].isin(selected_laps)].copy()
```

- [ ] **Step 2: Remove unused missing reference row builder**

In `src/train/inspect_anomalies.py`, delete:

```python
def construir_fila_referencia_faltante(target_lap: pd.Series) -> dict[str, object]:
```

Delete the complete function body under that definition.

- [ ] **Step 3: Remove unused SHAP/top sample loaders**

In `src/export/data.py`, delete:

```python
def cargar_top_anomalous_samples() -> pd.DataFrame:
    samples = _leer_parquet(config.paths.anomaly_dir / "top_anomalous_samples.parquet")
    return normalizar_anomaly_scores(samples, cargar_thresholds())
```

Delete:

```python
def cargar_shap_local(lap_uid: str, sample_in_lap: int) -> pd.DataFrame:
    """Carga y filtra el SHAP local de una muestra. Recarga el parquet en cada llamada;
    en bucles usa cargar_shap_local_completo + filtrar_shap_local."""
    return filtrar_shap_local(cargar_shap_local_completo(), lap_uid, sample_in_lap)
```

Do not delete `cargar_telemetria_vuelta` in this task; Task 11 will reuse it.

- [ ] **Step 4: Verify no references remain**

```bash
rg -n "muestrear_vueltas|construir_fila_referencia_faltante|cargar_top_anomalous_samples|cargar_shap_local\\(" src tests
```

Expected: no matches except comments in docs if docs are included by accident. The command above searches only `src tests`.

- [ ] **Step 5: Run tests**

```bash
uv run python -m unittest tests.test_feature_selection tests.test_inspect_anomalies_reference tests.test_dashboard_data
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/data/feature_selection.py src/train/inspect_anomalies.py src/export/data.py
git commit -m "chore: remove unused helper functions"
```

Expected: commit contains dead code deletion only.

---

### Task 7: Add Shared Artifact Paths

**Files:**
- Create: `src/train/artifact_paths.py`
- Modify: `src/train/data_loading.py`
- Modify: `src/train/train_baseline.py`
- Modify: `src/train/evaluate_models.py`
- Modify: `src/train/detect_anomalies.py`
- Modify: `src/train/inspect_anomalies.py`
- Modify: `src/train/explain_model.py`

- [ ] **Step 1: Create `src/train/artifact_paths.py`**

```python
"""Shared artifact paths for training, scoring, and evaluation."""

from src.config import config

FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SPLIT_INFO_FILE = config.paths.artifacts_dir / "train_test_laps.json"

METRICS_CSV_FILE = config.paths.artifacts_dir / "model_results.csv"
METRICS_JSON_FILE = config.paths.artifacts_dir / "model_results.json"
PREDICTIONS_FILE = config.paths.artifacts_dir / "test_predictions.parquet"
CV_RESULTS_FILE = config.paths.artifacts_dir / "cv_results.csv"

ANOMALY_SCORES_FILE = config.paths.anomaly_dir / "anomaly_scores.parquet"
THRESHOLDS_FILE = config.paths.anomaly_dir / "thresholds.json"
SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_summary.json"
TOP_SAMPLES_FILE = config.paths.anomaly_dir / "top_anomalous_samples.parquet"
LAP_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_lap.parquet"
DRIVER_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_driver.parquet"
GP_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_gp.parquet"
```

- [ ] **Step 2: Replace local path constants**

Use these import patterns:

```python
from src.train.artifact_paths import FINAL_DATASET_FILE, SPLIT_INFO_FILE
```

and:

```python
from src.train.artifact_paths import (
    ANOMALY_SCORES_FILE,
    DRIVER_SUMMARY_FILE,
    FINAL_DATASET_FILE,
    GP_SUMMARY_FILE,
    LAP_SUMMARY_FILE,
    SUMMARY_FILE,
    THRESHOLDS_FILE,
    TOP_SAMPLES_FILE,
)
```

Remove duplicate local definitions of the same constants from the touched modules.

- [ ] **Step 3: Verify duplicates are gone**

```bash
rg -n "FINAL_DATASET_FILE =|METRICS_CSV_FILE =|PREDICTIONS_FILE =|ANOMALY_SCORES_FILE =" src/train
```

Expected: matches only in `src/train/artifact_paths.py`.

- [ ] **Step 4: Run tests**

```bash
uv run python -m unittest tests.test_data_loading tests.test_train_baseline tests.test_detect_anomalies tests.test_model_contract
```

Expected: PASS or `test_model_contract` skips only when artifacts are absent.

- [ ] **Step 5: Commit**

```bash
git add src/train/artifact_paths.py src/train/data_loading.py src/train/train_baseline.py src/train/evaluate_models.py src/train/detect_anomalies.py src/train/inspect_anomalies.py src/train/explain_model.py
git commit -m "refactor: centralize train artifact paths"
```

Expected: one commit with imports and path constants only.

---

### Task 8: Make Parquet IO Public API

**Files:**
- Modify: `src/data/parquet_io.py`
- Modify: `src/data/build_base_dataset.py`
- Modify: `src/data/build_final_dataset.py`
- Modify: `src/train/detect_anomalies.py`

- [ ] **Step 1: Rename class and iterator in `src/data/parquet_io.py`**

Change:

```python
class _EscritorParquetPorBloques:
```

to:

```python
class EscritorParquetPorBloques:
```

Change:

```python
def _iterar_vueltas_desde_parquet(parquet_file: Path):
```

to:

```python
def iterar_vueltas_desde_parquet(parquet_file: Path):
```

- [ ] **Step 2: Update imports and references**

Replace all occurrences:

```python
_EscritorParquetPorBloques
```

with:

```python
EscritorParquetPorBloques
```

Replace all occurrences:

```python
_iterar_vueltas_desde_parquet
```

with:

```python
iterar_vueltas_desde_parquet
```

- [ ] **Step 3: Verify old private names are gone**

```bash
rg -n "_EscritorParquetPorBloques|_iterar_vueltas_desde_parquet" src tests
```

Expected: no matches.

- [ ] **Step 4: Run tests**

```bash
uv run python -m unittest tests.test_build_final_dataset tests.test_detect_anomalies
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/parquet_io.py src/data/build_base_dataset.py src/data/build_final_dataset.py src/train/detect_anomalies.py
git commit -m "refactor: expose parquet IO helpers"
```

Expected: commit contains rename-only API cleanup.

---

### Task 9: Move Lap Split Logic Out Of `train`

**Files:**
- Create: `src/data/splitting.py`
- Modify: `src/train/data_loading.py`
- Modify: `src/data/feature_selection.py`
- Test: `tests/test_data_loading.py`
- Test: `tests/test_feature_selection.py`

- [ ] **Step 1: Create `src/data/splitting.py`**

Copy the current `split_lap_ids` implementation from `src/train/data_loading.py` into this file:

```python
"""Lap-level train/test splitting shared by data and train phases."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import config


def split_lap_ids(lap_metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split complete laps, never individual rows."""
    lap_ids = lap_metadata["LapUID"].drop_duplicates().tolist()
    if len(lap_ids) < 2:
        return lap_ids, []

    train_laps, test_laps = train_test_split(
        lap_ids,
        test_size=config.train.test_lap_ratio,
        random_state=config.train.random_state,
        shuffle=True,
    )
    return list(train_laps), list(test_laps)
```

- [ ] **Step 2: Update imports**

In `src/train/data_loading.py`, remove its local `split_lap_ids` function and add:

```python
from src.data.splitting import split_lap_ids
```

In `src/data/feature_selection.py`, replace:

```python
from src.train.data_loading import split_lap_ids
```

with:

```python
from src.data.splitting import split_lap_ids
```

- [ ] **Step 3: Verify no data module imports train**

```bash
rg -n "from src\\.train|import src\\.train" src/data
```

Expected: no matches.

- [ ] **Step 4: Run tests**

```bash
uv run python -m unittest tests.test_data_loading tests.test_feature_selection
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/data/splitting.py src/train/data_loading.py src/data/feature_selection.py tests/test_data_loading.py tests/test_feature_selection.py
git commit -m "refactor: move lap split logic to data"
```

Expected: dependency direction `data -> train` is removed.

---

### Task 10: Add Training Helper And Avoid Repeated Scaler Loads

**Files:**
- Modify: `src/train/models.py`
- Modify: `src/train/cross_validation.py`
- Modify: `src/train/hyperparameter_search.py`
- Modify: `src/train/train_baseline.py`
- Modify: `src/train/detect_anomalies.py`
- Create or Modify: `tests/test_models.py`

- [ ] **Step 1: Add tests in `tests/test_models.py`**

```python
"""Tests for model helpers."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from src.train.models import entrenar_y_evaluar_modelo, predecir_features_modelo


class TestModels(unittest.TestCase):
    def test_entrenar_y_evaluar_modelo_returns_metrics_and_scaler(self):
        x_train = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 1.0, 1.0]})
        y_train = pd.Series([0.0, 1.0, 2.0])
        x_val = pd.DataFrame({"a": [3.0], "b": [1.0]})
        y_val = pd.Series([3.0])

        model, scaler, metrics, y_pred = entrenar_y_evaluar_modelo(
            model_name="LinearRegression",
            params={},
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
        )

        self.assertIsInstance(model, LinearRegression)
        self.assertIsInstance(scaler, StandardScaler)
        self.assertIn("RMSE", metrics)
        np.testing.assert_allclose(y_pred, np.array([3.0]), atol=1e-6)

    def test_predecir_features_modelo_accepts_scaler_parameter(self):
        x_train = pd.DataFrame({"a": [0.0, 1.0, 2.0]})
        y_train = pd.Series([0.0, 1.0, 2.0])
        scaler = StandardScaler().fit(x_train)
        model = LinearRegression().fit(scaler.transform(x_train), y_train)

        pred = predecir_features_modelo(model, pd.DataFrame({"a": [3.0]}), scaler=scaler)

        np.testing.assert_allclose(pred, np.array([3.0]), atol=1e-6)

    def test_predecir_features_modelo_loads_scaler_only_when_not_provided(self):
        with tempfile.TemporaryDirectory() as tempdir:
            scaler_path = Path(tempdir) / "linear_scaler.joblib"
            scaler = StandardScaler().fit(pd.DataFrame({"a": [0.0, 1.0]}))
            joblib.dump(scaler, scaler_path)
            model = LinearRegression().fit(
                scaler.transform(pd.DataFrame({"a": [0.0, 1.0]})),
                pd.Series([0.0, 1.0]),
            )

            with patch("src.train.models.config.paths.models_dir", Path(tempdir)):
                pred = predecir_features_modelo(model, pd.DataFrame({"a": [2.0]}))

            np.testing.assert_allclose(pred, np.array([2.0]), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify failure**

```bash
uv run python -m unittest tests.test_models
```

Expected: FAIL because `entrenar_y_evaluar_modelo` does not exist and `predecir_features_modelo` has no `scaler` parameter.

- [ ] **Step 3: Add helper and scaler parameter in `src/train/models.py`**

```python
from sklearn.preprocessing import StandardScaler
```

Add:

```python
def entrenar_y_evaluar_modelo(
    model_name: str,
    params: dict | None,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    train_rows: int | None = None,
) -> tuple[object, StandardScaler, dict, np.ndarray]:
    """Scale, train, predict and calculate metrics for one model."""
    scaler = StandardScaler(copy=False)
    x_train_sc = scaler.fit_transform(x_train)
    x_val_sc = scaler.transform(x_val)
    model = construir_modelo_por_nombre(
        model_name,
        params=params,
        train_rows=len(x_train) if train_rows is None else train_rows,
    )
    model.fit(x_train_sc, y_train)
    y_pred = np.asarray(model.predict(x_val_sc), dtype=float)
    metrics = calcular_metricas(y_val, y_pred)
    return model, scaler, metrics, y_pred
```

Change `predecir_features_modelo` to:

```python
def predecir_features_modelo(
    model,
    features: pd.DataFrame,
    scaler=None,
) -> np.ndarray:
    """Aplica el scaler guardado o recibido y genera predicciones."""
    if scaler is None:
        scaler_path = config.paths.models_dir / "linear_scaler.joblib"
        if scaler_path.exists():
            scaler = joblib.load(scaler_path)

    if scaler is not None:
        model_input = scaler.transform(features)
    else:
        print("Scaler no encontrado. Prediciendo sin escalar.")
        model_input = features
    return np.asarray(model.predict(model_input), dtype=float)
```

- [ ] **Step 4: Update `detect_anomalies.py` to load scaler once**

At the top:

```python
import joblib
```

Inside `puntuar_dataset_completo`, before the loop:

```python
    scaler_path = config.paths.models_dir / "linear_scaler.joblib"
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
```

Replace:

```python
            y_hat_score = predecir_features_modelo(model, x_score)
```

with:

```python
            y_hat_score = predecir_features_modelo(model, x_score, scaler=scaler)
```

- [ ] **Step 5: Update training callers gradually**

In `cross_validation.py` and `hyperparameter_search.py`, replace local scaler/model/metric blocks with `entrenar_y_evaluar_modelo`. In `train_baseline.py`, keep its single final scaler for now because it persists one scaler for all final models. This avoids changing artifact contracts in the same task.

- [ ] **Step 6: Run tests**

```bash
uv run python -m unittest tests.test_models tests.test_detect_anomalies tests.test_train_baseline
```

Expected: PASS.

- [ ] **Step 7: Format**

```bash
uv run black src/train/models.py src/train/detect_anomalies.py src/train/cross_validation.py src/train/hyperparameter_search.py tests/test_models.py
```

Expected: formatting succeeds.

- [ ] **Step 8: Commit**

```bash
git add src/train/models.py src/train/detect_anomalies.py src/train/cross_validation.py src/train/hyperparameter_search.py tests/test_models.py
git commit -m "refactor: share training evaluation helper"
```

Expected: commit includes tests and helper.

---

### Task 11: Unify React Telemetry Loading And Score Normalization

**Files:**
- Modify: `src/export/data.py`
- Modify: `src/export/export_react.py`
- Create or Modify: `tests/test_dashboard_data.py`

- [ ] **Step 1: Extend `cargar_telemetria_vuelta`**

In `src/export/data.py`, change signature:

```python
def cargar_telemetria_vuelta(
    lap_uid: str,
    columns: list[str] | None = None,
) -> pd.DataFrame:
```

Inside the function, replace column selection with:

```python
    requested_columns = TELEMETRY_COLUMNS if columns is None else columns
    columns = [column for column in requested_columns if column in available]
```

- [ ] **Step 2: Remove `get_telemetry_for_react`**

In `src/export/export_react.py`, delete:

```python
def get_telemetry_for_react(lap_uid: str) -> pd.DataFrame:
```

Delete its complete function body.

Replace calls:

```python
telemetry = get_telemetry_for_react(lap_uid)
```

with:

```python
telemetry = export_data.cargar_telemetria_vuelta(
    lap_uid, columns=REACT_TELEMETRY_COLUMNS
)
```

Replace:

```python
get_telemetry_for_react(ref_metadata["LapUID"])
```

with:

```python
export_data.cargar_telemetria_vuelta(
    ref_metadata["LapUID"], columns=REACT_TELEMETRY_COLUMNS
)
```

- [ ] **Step 3: Remove duplicate score normalization from export**

In `src/export/export_react.py`, delete the block:

```python
    # Resolver prediction_error si no existe (convención: y_hat - y_true)
    if "prediction_error" not in scores.columns and "signed_residual" in scores.columns:
        scores["prediction_error"] = scores["signed_residual"]
    elif "prediction_error" not in scores.columns and {"y_true", "y_hat"} <= set(
        scores.columns
    ):
        scores["prediction_error"] = scores["y_hat"] - scores["y_true"]

    if "anomaly_score" not in scores.columns and "prediction_error" in scores.columns:
        scores["anomaly_score"] = scores["prediction_error"].abs()
```

Rationale: `export_data.cargar_anomaly_scores()` already calls `normalizar_anomaly_scores`.

- [ ] **Step 4: Verify no old function remains**

```bash
rg -n "get_telemetry_for_react|Resolver prediction_error" src/export
```

Expected: no matches.

- [ ] **Step 5: Run tests**

```bash
uv run python -m unittest tests.test_dashboard_data
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/export/data.py src/export/export_react.py tests/test_dashboard_data.py
git commit -m "refactor: reuse export telemetry loader"
```

Expected: commit removes duplicate export logic.

---

### Task 12: Extract Procrustes Math In Inspection

**Files:**
- Modify: `src/train/inspect_anomalies.py`
- Modify: `tests/test_inspect_anomalies_reference.py`

- [ ] **Step 1: Add focused tests**

Append to `tests/test_inspect_anomalies_reference.py`:

```python
class TestProcrustesAlignment(unittest.TestCase):
    def test_transformar_traza_referencia_aligns_translated_scaled_trace(self):
        from src.train.inspect_anomalies import transformar_traza_referencia

        anomaly = np.array([[10.0, 10.0], [12.0, 10.0], [12.0, 12.0]])
        reference = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

        transformed = transformar_traza_referencia(anomaly, reference, reference)

        self.assertIsNotNone(transformed)
        np.testing.assert_allclose(transformed, anomaly, atol=1e-6)
```

Make sure the file imports `numpy as np` and `unittest`. If they already exist, do not duplicate imports.

- [ ] **Step 2: Run test before refactor**

```bash
uv run python -m unittest tests.test_inspect_anomalies_reference
```

Expected: PASS before refactor. This is a characterization test.

- [ ] **Step 3: Add private helper in `src/train/inspect_anomalies.py`**

Place before `alinear_trazado_referencia`:

```python
def _calcular_transformacion_procrustes(
    anomaly_points: np.ndarray,
    reference_points: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """Calcula rotacion, escala y centros para alinear referencia contra anomalia."""
    if len(anomaly_points) < 2 or len(reference_points) < 2:
        return None

    anomaly_center = anomaly_points.mean(axis=0)
    reference_center = reference_points.mean(axis=0)
    anomaly_centered = anomaly_points - anomaly_center
    reference_centered = reference_points - reference_center

    anomaly_norm = float(np.linalg.norm(anomaly_centered))
    reference_norm = float(np.linalg.norm(reference_centered))
    if anomaly_norm == 0.0 or reference_norm == 0.0:
        return None

    anomaly_normalized = anomaly_centered / anomaly_norm
    reference_normalized = reference_centered / reference_norm
    u_matrix, _, vt_matrix = np.linalg.svd(reference_normalized.T @ anomaly_normalized)
    rotation_matrix = u_matrix @ vt_matrix
    scale = anomaly_norm / reference_norm
    return rotation_matrix, scale, reference_center, anomaly_center
```

Add:

```python
def _aplicar_transformacion_procrustes(
    points: np.ndarray,
    rotation_matrix: np.ndarray,
    scale: float,
    reference_center: np.ndarray,
    anomaly_center: np.ndarray,
) -> np.ndarray:
    centered = points - reference_center
    return centered @ rotation_matrix * scale + anomaly_center
```

- [ ] **Step 4: Replace duplicated math**

In `alinear_trazado_referencia`, replace the center/norm/SVD block with:

```python
    transform = _calcular_transformacion_procrustes(
        anomaly_points=anomaly_points,
        reference_points=reference_points,
    )
    if transform is None:
        return plot_frame
    rotation_matrix, scale, reference_center, anomaly_center = transform
```

Replace final transformation with:

```python
    transformed_reference = _aplicar_transformacion_procrustes(
        all_reference[valid_mask],
        rotation_matrix,
        scale,
        reference_center,
        anomaly_center,
    )
```

In `transformar_traza_referencia`, replace the center/norm/SVD block with the same helper call and final transformation:

```python
    transform = _calcular_transformacion_procrustes(
        anomaly_points=anomaly_points,
        reference_points=reference_points,
    )
    if transform is None:
        return None
    rotation_matrix, scale, reference_center, anomaly_center = transform
    return _aplicar_transformacion_procrustes(
        full_reference_points,
        rotation_matrix,
        scale,
        reference_center,
        anomaly_center,
    )
```

- [ ] **Step 5: Run tests**

```bash
uv run python -m unittest tests.test_inspect_anomalies_reference
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/train/inspect_anomalies.py tests/test_inspect_anomalies_reference.py
git commit -m "refactor: extract procrustes alignment math"
```

Expected: commit changes only alignment internals and tests.

---

### Task 13: Move Static Rosters Out Of Config

**Files:**
- Create: `src/config/rosters.py`
- Modify: `src/config/config.py`

- [ ] **Step 1: Create `src/config/rosters.py`**

Move these dictionaries from `src/config/config.py` into `src/config/rosters.py` without changing their contents:

```python
FULL_GPS_BY_YEAR = {...}
TEST_GPS_BY_YEAR = {...}
FULL_DRIVERS_BY_YEAR = {...}
```

Keep the exact keys and values from the current file.

- [ ] **Step 2: Import rosters in config**

At the top of `src/config/config.py`, add:

```python
from src.config.rosters import FULL_DRIVERS_BY_YEAR, FULL_GPS_BY_YEAR, TEST_GPS_BY_YEAR
```

Delete the three dictionary definitions from `config.py`.

- [ ] **Step 3: Verify config still imports**

```bash
uv run python -c "from src.config import config; print(config.extract.gps_by_year[2021][0]); print(config.extract.drivers_by_year[2021][0])"
```

Expected output contains:

```text
Bahrain
HAM
```

- [ ] **Step 4: Run tests**

```bash
uv run python -m unittest tests.test_extraction tests.test_feature_selection tests.test_train_baseline
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/config/config.py src/config/rosters.py
git commit -m "refactor: move static rosters out of config"
```

Expected: commit reduces `config.py` size without behavior changes.

---

### Task 14: Add Package Initializers

**Files:**
- Create: `src/data/__init__.py`
- Create: `src/train/__init__.py`
- Create: `src/config/__init__.py`

Note: `src/__init__.py` and `src/export/__init__.py` already exist; only these three subpackages lack an initializer. Imports already work today via namespace packages, so this is a cosmetic consistency change with low value and low risk. Keep it last and do not expect it to fix any import behavior.

- [ ] **Step 1: Create package files**

`src/data/__init__.py`:

```python
"""Data extraction and dataset-building package."""
```

`src/train/__init__.py`:

```python
"""Training, scoring, explainability, and inspection package."""
```

`src/config/__init__.py`:

```python
"""Project configuration package."""
```

- [ ] **Step 2: Verify imports**

```bash
uv run python -c "from src.config import config; from src.data import cleaning; from src.train import models; print(config.pipeline.flow_version)"
```

Expected: prints `1.0.0`.

- [ ] **Step 3: Run tests**

```bash
uv run python -m unittest
```

Expected: PASS or only known artifact-dependent skips.

- [ ] **Step 4: Commit**

```bash
git add src/data/__init__.py src/train/__init__.py src/config/__init__.py
git commit -m "chore: add package initializers"
```

Expected: commit contains only three files.

---

### Task 15: Remove Explainability Background Return Waste

**Files:**
- Modify: `src/train/explain_model.py`
- Modify: `tests/test_explain_model.py`

- [ ] **Step 1: Refactor SHAP ranking code into pure helpers**

In `src/train/explain_model.py`, add helpers for local and global SHAP formatting so tests can call real code:

```python
def construir_shap_local_top(
    shap_values: np.ndarray,
    top_samples: pd.DataFrame,
    feature_names: list[str],
    max_features: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for i in range(len(top_samples)):
        row = top_samples.iloc[i]
        for j, feature in enumerate(feature_names):
            shap_value = float(shap_values[i, j])
            rows.append(
                {
                    "LapUID": row["LapUID"],
                    "SampleInLap": row["SampleInLap"],
                    "Year": row.get("Year"),
                    "GP": row.get("GP"),
                    "Driver": row.get("Driver"),
                    "LapNumber": row.get("LapNumber"),
                    "feature": feature,
                    "shap_value": shap_value,
                    "abs_shap_value": abs(shap_value),
                }
            )
    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["LapUID", "SampleInLap", "abs_shap_value"],
        ascending=[True, True, False],
    )
    result = result.groupby(["LapUID", "SampleInLap"]).head(max_features).copy()
    result["rank"] = result.groupby(["LapUID", "SampleInLap"]).cumcount() + 1
    return result
```

Add:

```python
def construir_shap_global(
    shap_values: np.ndarray,
    feature_names: list[str],
    model_name: str,
    sample_size: int,
) -> pd.DataFrame:
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    mean_shap = np.mean(shap_values, axis=0)
    result = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
            "mean_shap": mean_shap,
            "model": model_name,
            "sample_size": sample_size,
        }
    )
    result["rank"] = result["mean_abs_shap"].rank(ascending=False).astype(int)
    return result.sort_values("rank").reset_index(drop=True)
```

- [ ] **Step 2: Rewrite `tests/test_explain_model.py` to call helpers**

Replace duplicated local/global SHAP processing blocks with calls to:

```python
from src.train.explain_model import construir_shap_global, construir_shap_local_top
```

Use the same assertions already present in the test file.

- [ ] **Step 3: Change `_obtener_background_train` return**

In `src/train/explain_model.py`, change:

```python
def _obtener_background_train(contrato: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
```

to:

```python
def _obtener_background_train(contrato: dict) -> pd.DataFrame:
```

Change:

```python
    return raw_train, raw_train_sample
```

to:

```python
    return raw_train_sample
```

Change caller:

```python
    raw_train, raw_train_sample = _obtener_background_train(contrato)
```

to:

```python
    raw_train_sample = _obtener_background_train(contrato)
```

- [ ] **Step 4: Run tests**

```bash
uv run python -m unittest tests.test_explain_model
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/train/explain_model.py tests/test_explain_model.py
git commit -m "refactor: expose shap formatting helpers"
```

Expected: test now verifies real helper functions.

---

### Task 16: Make Model Contract Test Independent Of Existing Artifacts

**Files:**
- Modify: `tests/test_model_contract.py`
- Modify: `src/train/train_baseline.py` only if `train_data.copy()` is removed in the same task

- [ ] **Step 1: Add synthetic contract test (keep the artifact test as guarded integration)**

Do not delete the existing artifact-based test. Instead, wrap its real-data setup so it skips cleanly when artifacts are absent, and add the synthetic test below alongside it. This keeps CI green without losing the round-trip check against real `data/` artifacts.

Guard the existing test, e.g.:

```python
import unittest
from pathlib import Path

from src.config import config

_ARTIFACTS_PRESENT = (config.paths.models_dir / "model_metadata.json").exists()


@unittest.skipUnless(_ARTIFACTS_PRESENT, "Model artifacts not present; run the pipeline first.")
class TestModelContractIntegration(unittest.TestCase):
    ...  # keep the current artifact-based assertions here
```

Add the synthetic test (no files under `data/` required):

```python
"""Tests for feature contract reconstruction."""

import unittest

import pandas as pd

from src.train.preprocessing import (
    construir_contrato_features,
    preparar_variables,
    reconstruir_matriz_features,
)


class TestModelContract(unittest.TestCase):
    def test_reconstruir_matriz_features_recreates_training_columns(self):
        train = pd.DataFrame(
            {
                "LapUID": ["L1", "L2", "L3"],
                "Year": [2021, 2021, 2022],
                "GP": ["Bahrain", "Monaco", "Bahrain"],
                "Driver": ["VER", "HAM", "VER"],
                "LapNumber": [1, 2, 3],
                "SampleInLap": [0, 0, 0],
                "Speed": [100.0, 110.0, 120.0],
                "FreshTyre": [True, False, True],
                "y_delta_d_1s": [10.0, 11.0, 12.0],
            }
        )
        test = pd.DataFrame(
            {
                "LapUID": ["L4"],
                "Year": [2023],
                "GP": ["Silverstone"],
                "Driver": ["ALO"],
                "LapNumber": [4],
                "SampleInLap": [0],
                "Speed": [130.0],
                "FreshTyre": [False],
                "y_delta_d_1s": [13.0],
            }
        )

        x_train, _, _, _, _ = preparar_variables(train.copy(), test.copy())
        contrato = construir_contrato_features(train, x_train)

        reconstructed = reconstruir_matriz_features(test, contrato)

        self.assertEqual(reconstructed.columns.tolist(), contrato["encoded_feature_order"])
        self.assertIn("Speed", reconstructed.columns)
        self.assertEqual(len(reconstructed), 1)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test**

```bash
uv run python -m unittest tests.test_model_contract
```

Expected: PASS without requiring files under `data/`.

- [ ] **Step 3: Remove `train_data.copy()` with contract protection**

In `src/train/train_baseline.py`, replace:

```python
    raw_train_data = train_data.copy()
```

with no assignment.

Replace:

```python
    contrato = construir_contrato_features(raw_train_data, x_train)
```

with:

```python
    contrato = construir_contrato_features(train_data, x_train)
```

Delete:

```python
    del raw_train_data
```

- [ ] **Step 4: Run tests**

```bash
uv run python -m unittest tests.test_model_contract tests.test_train_baseline tests.test_preprocessing
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/test_model_contract.py src/train/train_baseline.py
git commit -m "test: add synthetic model contract test"
```

Expected: the synthetic test runs without `data/` artifacts; the integration test remains but skips cleanly when artifacts are absent.

---

### Task 17: Decompose Large Orchestrators After Tests Are Stable

**Files:**
- Modify: `src/export/export_react.py`
- Modify: `src/train/train_baseline.py`
- Modify: `src/train/inspect_anomalies.py`
- Optional Create: `src/train/inspection_reference.py`
- Optional Create: `src/train/inspection_alignment.py`
- Optional Create: `src/train/inspection_plots.py`

- [ ] **Step 1: Verify full test suite before large refactor**

```bash
uv run python -m unittest
```

Expected: PASS or only known skips. Do not start this task with failing tests.

- [ ] **Step 2: Split `ejecutar_export_react` inside the same file first**

Extract these private functions in `src/export/export_react.py`:

```python
def _validar_prerrequisitos_export() -> list[str]:
    anomaly_scores_path = config.paths.anomaly_dir / "anomaly_scores.parquet"
    anomaly_by_lap_path = config.paths.anomaly_dir / "anomaly_by_lap.parquet"
    final_dataset_path = config.paths.processed_data_dir / "final_dataset.parquet"
    missing = []
    if not anomaly_scores_path.exists():
        missing.append("anomaly_scores.parquet")
    if not anomaly_by_lap_path.exists():
        missing.append("anomaly_by_lap.parquet")
    if not final_dataset_path.exists():
        missing.append("final_dataset.parquet")
    return missing
```

```python
def _cargar_inspected_summary() -> pd.DataFrame:
    inspected_path = config.paths.anomaly_dir / "inspected_anomalies_summary.csv"
    return pd.read_csv(inspected_path) if inspected_path.exists() else pd.DataFrame()
```

Keep behavior unchanged. Run `tests.test_dashboard_data` after each extraction.

- [ ] **Step 3: Split `ejecutar_entrenamiento` inside the same file first**

Extract private functions in `src/train/train_baseline.py`:

```python
def _preparar_split_entrenamiento(training_columns: list[str]):
    train_laps, test_laps = dividir_por_vuelta()
    train_meta = cargar_metadatos_division(train_laps)
    test_meta = cargar_metadatos_division(test_laps)
    sampled_train_laps, sampled_train_rows = muestrear_vueltas_por_ano(
        train_meta, config.train.train_max_rows, "train"
    )
    sampled_test_laps, sampled_test_rows = muestrear_vueltas_por_ano(
        test_meta, config.train.test_max_rows, "test"
    )
    return (
        train_laps,
        test_laps,
        train_meta,
        test_meta,
        sampled_train_laps,
        sampled_train_rows,
        sampled_test_laps,
        sampled_test_rows,
    )
```

Keep the final training loop in `ejecutar_entrenamiento` until tests cover the extracted function.

- [ ] **Step 4: Split `inspect_anomalies.py` only after characterization tests**

Move functions by responsibility without changing bodies:

`src/train/inspection_alignment.py`:

```python
preparar_tabla_distancia
interpolar_serie_referencia
construir_tabla_alineada
_calcular_transformacion_procrustes
_aplicar_transformacion_procrustes
alinear_trazado_referencia
muestrear_trazado
transformar_traza_referencia
calcular_error_trazado
construir_trazas_trazado
```

`src/train/inspection_reference.py`:

```python
valor_disponible
calcular_coincidencia
calcular_diferencia_absoluta
formatear_valor_score
enriquecer_candidatos_referencia
ordenar_candidatos_referencia
construir_score_matching
buscar_mejor_candidato_en_ambito
buscar_vuelta_referencia
buscar_vuelta_referencia_trazado
resolver_pares_inspeccion
```

`src/train/inspection_plots.py`:

```python
guardar_figura_principal
guardar_figura_delta
guardar_figura_trazado
```

Import moved functions back into `src/train/inspect_anomalies.py`. Preserve public entry points `inspeccionar_una_vuelta` and `ejecutar_inspeccion_anomalias`.

- [ ] **Step 5: Run tests after each file split**

```bash
uv run python -m unittest tests.test_inspect_anomalies_reference
uv run python -m unittest tests.test_dashboard_data
uv run python -m unittest tests.test_train_baseline
```

Expected: PASS after each extraction.

- [ ] **Step 6: Commit**

```bash
git add src/export/export_react.py src/train/train_baseline.py src/train/inspect_anomalies.py src/train/inspection_alignment.py src/train/inspection_reference.py src/train/inspection_plots.py tests
git commit -m "refactor: split large orchestration modules"
```

Expected: commit only after all splits pass tests. If this becomes too large, split into three commits: export, train, inspection.

---

## Final Verification

- [ ] **Step 1: Run full unit suite**

```bash
uv run python -m unittest
```

Expected: PASS. The model-contract integration test skips when `data/` artifacts are absent (by design after Task 16); that skip is expected, not a failure.

- [ ] **Step 2: Search for stale names and duplicate constants**

```bash
rg -n "config\\.anomaly\\.model_name|_a_valor_json|muestrear_vueltas|construir_fila_referencia_faltante|get_telemetry_for_react|_EscritorParquetPorBloques|_iterar_vueltas_desde_parquet" src tests
```

Expected: no matches.

- [ ] **Step 3: Check dependency direction**

```bash
rg -n "from src\\.train|import src\\.train" src/data
```

Expected: no matches.

- [ ] **Step 4: Format touched Python files**

```bash
uv run black src tests
```

Expected: formatting succeeds.

- [ ] **Step 4b: Update README if pipeline-facing details changed**

Several tasks change things the `README.md` may describe: removing `AnomalyConfig.model_name`, moving rosters to `src/config/rosters.py`, renaming the parquet IO helpers, and centralizing artifact paths. Per project rules, README must stay aligned with the pipeline, artifacts, and config parameters.

```bash
rg -n "model_name|FULL_GPS_BY_YEAR|FULL_DRIVERS_BY_YEAR|EscritorParquetPorBloques|iterar_vueltas_desde_parquet|model_results|anomaly_scores" README.md
```

Expected: any match that describes a renamed/removed/moved item is updated. If nothing matches, state that README needed no changes.

- [ ] **Step 5: Update audit status**

In `docs/2026-06-07-auditoria-arquitectura.md`, add a short implementation status table near the top:

```markdown
## Estado de implementación

| Fase | Estado | Notas |
|---|---|---|
| Limpieza e higiene Git | Completada | `.gitignore`, scripts temporales y docs obsoletos revisados. |
| Tests base | Completada | Añadidos tests directos para limpieza, features, modelos y contrato. |
| Refactors compartidos | Completada | Paths, split por vuelta, parquet IO, export y scaler revisados. |
| Descomposición grande | Completada | Ejecutada solo después de tests de regresión. |
```

If any phase is intentionally skipped, write `Pendiente` and state the exact reason in `Notas`.

- [ ] **Step 6: Commit final docs update**

```bash
git add docs/2026-06-07-auditoria-arquitectura.md
git commit -m "docs: update architecture audit status"
```

Expected: audit reflects implementation status.

## Self-Review

Spec coverage:

- A.1-A.7 covered by Tasks 1-6 and 3.
- B.1-B.11 covered by Tasks 5, 7, 8, 10, 11, 12.
- C.1-C.6 covered by Tasks 10, 12, 17 and by explicit decisions not to inline too early.
- D.1-D.4 covered by Tasks 8, 12, 17.
- E.1-E.7 covered by Tasks 10, 13, 15, 16, 17.
- F.1-F.2 covered by Tasks 7, 9.
- G.1-G.2 covered by Tasks 14 and the documented convention in Task 17/final docs.
- H.1-H.3 covered by Tasks 4, 10, 15, 16.

Placeholder scan:

- No task uses unspecified file paths.
- No task asks for generic tests without concrete code.
- Large move-only refactors list exact functions to move and exact tests to run.

Type consistency:

- `entrenar_y_evaluar_modelo` returns `(model, scaler, metrics, y_pred)` consistently in tests and implementation.
- `predecir_features_modelo(model, features, scaler=None)` is used consistently by anomaly scoring.
- `split_lap_ids(lap_metadata)` remains the same public signature after moving modules.
