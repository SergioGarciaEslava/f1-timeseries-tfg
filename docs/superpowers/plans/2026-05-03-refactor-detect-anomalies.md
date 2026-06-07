# Refactor `detect_anomalies.py` — eliminar sobreingenieria Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reducir `src/train/detect_anomalies.py` de 615 a ~280 lineas eliminando codigo muerto (drift detection), un duplicado (`_EscritorParquetIncremental`), una agregacion incremental sobredimensionada (`_ResumenPuntuacionAnomalias`) y una reimplementacion manual de OHE — sin tocar contratos de salida que el dashboard ya consume.

**Architecture:** Cuatro refactors independientes con commits separados. Cada uno preserva los artefactos de `data/artifacts/anomaly/` (parquet de scores, top samples, agregados por vuelta/piloto/GP, thresholds.json) salvo el archivo de drift que se elimina por completo. La severidad (`severity`, `max_severity`, `visual_warning_threshold`) NO se toca: el dashboard la consume.

**Tech Stack:** Python 3.11, pandas, pyarrow, unittest. Comando de tests: `uv run python -m unittest`. Formato: `uv run black <paths>`.

**Fuera de alcance:** Mover funciones de plot a `plots.py` (descartado por el usuario).

---

## File Structure

| Archivo | Tipo | Que pasa |
|---|---|---|
| `src/train/detect_anomalies.py` | Modificar | Quitar drift, sustituir `_EscritorParquetIncremental` por import, sustituir `_ResumenPuntuacionAnomalias` por groupby post-hoc, llamar a `reconstruir_matriz_features` para scoring |
| `src/train/train_baseline.py` | Modificar | Eliminar guardado de `drift_events.json` y `print` de eventos; cargar contrato y pasarlo a `puntuar_dataset_completo` |
| `src/config/config.py` | Modificar | Borrar campos `use_adwin`, `adwin_*`, `use_kswin`, `kswin_*`, `use_pagehinkley`, `pagehinkley_*` de `AnomalyConfig` |
| `pyproject.toml` | Modificar | Borrar `river>=0.22.0` |
| `uv.lock` | Regenerar | Tras cambio en pyproject, `uv sync` actualiza el lock |
| `tests/test_detect_anomalies.py` | Modificar | Anadir tests para el nuevo flujo de scoring con contrato y para la agregacion post-hoc; quitar dependencias muertas si las hay |
| `README.md` | Modificar | Quitar todas las referencias a drift / ADWIN / KSWIN / PageHinkley / `drift_events.json` |
| `docs/analisis-overengineering-detect-anomalies.md` | Modificar | Marcar la seccion 2.5 (severidad) como descartada con justificacion |

---

## Task 1: Eliminar drift detection

**Por que primero:** es el cambio mas limpio (codigo sin consumidor), elimina una dependencia externa (`river`) y reduce ~115 lineas. Cero impacto en artefactos consumidos por el dashboard o `inspect_anomalies.py`.

**Files:**
- Modificar: `src/train/detect_anomalies.py:20-26, 32, 450-557, 575-601, 615`
- Modificar: `src/train/train_baseline.py:64-95`
- Modificar: `src/config/config.py:400-411`
- Modificar: `pyproject.toml` (linea con `river`)
- Modificar: `README.md:21, 103, 158, 163, 289-307, 342, 507-522, 597-598`
- Modificar: `tests/test_detect_anomalies.py` (no hay tests de drift hoy, verificar)

- [ ] **Step 1: Verificar que no hay tests de drift que se rompan**

Run: `grep -n "drift\|adwin\|kswin\|pagehinkley\|river" tests/`

Expected: sin coincidencias en `tests/test_detect_anomalies.py`. Si aparecen, tratar caso a caso.

- [ ] **Step 2: Quitar el bloque de import de `river` y la flag `RIVER_IMPORT_ERROR`**

En `src/train/detect_anomalies.py`, eliminar lineas 20-26:

```python
try:
    from river import drift as river_drift
except Exception as error:  # pragma: no cover - depends on local env.
    river_drift = None
    RIVER_IMPORT_ERROR = str(error)
else:
    RIVER_IMPORT_ERROR = ""
```

- [ ] **Step 3: Quitar la constante `DRIFT_EVENTS_FILE`**

En `src/train/detect_anomalies.py:32`, eliminar:

```python
DRIFT_EVENTS_FILE = config.paths.anomaly_dir / "drift_events.json"
```

- [ ] **Step 4: Eliminar las tres funciones de drift**

En `src/train/detect_anomalies.py`, borrar `construir_detectores_drift` (450-498), `detectar_eventos_drift` (501-517) y `actualizar_eventos_drift` (520-557). Son ~108 lineas contiguas.

- [ ] **Step 5: Cambiar la firma y cuerpo de `puntuar_dataset_completo`**

`puntuar_dataset_completo` ya no devuelve `drift_events`. En `src/train/detect_anomalies.py`, sustituir el cuerpo actual (560-615) por:

```python
def puntuar_dataset_completo(
    model_name: str,
    model: Any,
    reference_columns: pd.Index,
    training_columns: list[str],
    threshold: float,
    visual_warning_threshold: float | None = None,
) -> _ResumenPuntuacionAnomalias:
    """Puntua todo el dataset (train + test) por lotes para que el dashboard
    pueda filtrar por split sin recarga."""
    if visual_warning_threshold is None:
        visual_warning_threshold = threshold

    writer = _EscritorParquetIncremental(ANOMALY_SCORES_FILE)
    summary = _ResumenPuntuacionAnomalias()

    try:
        for score_data in iterar_tablas_puntuacion_completa(training_columns):
            x_score, y_score, score_info = construir_entradas_puntuacion(
                score_data, reference_columns
            )
            y_hat_score = predecir_features_modelo(model, x_score)
            score_results = construir_resultados_puntuacion(
                score_info,
                y_score,
                y_hat_score,
                threshold=threshold,
                visual_warning_threshold=visual_warning_threshold,
            )

            summary.actualizar(score_results)
            writer.escribir(score_results)

            del score_data, x_score, y_score, score_info, y_hat_score, score_results
            gc.collect()

        writer.finalizar()
    except Exception:
        writer.descartar()
        raise

    summary.guardar_resumenes()
    return summary
```

- [ ] **Step 6: Actualizar el caller en `train_baseline.py`**

En `src/train/train_baseline.py:63-95`, eliminar el guardado de drift y ajustar el unpacking:

```python
    try:
        summary = _da.puntuar_dataset_completo(
            model_name=model_name,
            model=model,
            reference_columns=x_train.columns,
            training_columns=training_columns,
            threshold=threshold,
            visual_warning_threshold=visual_warning_threshold,
        )
    except Exception as error:
        print(f"No se pudo puntuar el dataset: {error}")
        return

    _da._guardar_json(
        _da.THRESHOLDS_FILE,
        {
            "model_name": model_name,
            "score_type": config.anomaly.score_type,
            "threshold_method": config.anomaly.threshold_method,
            "threshold_quantile": float(config.anomaly.threshold_quantile),
            "warning_quantile": float(config.anomaly.warning_quantile),
            "threshold": float(threshold),
            "visual_warning_threshold": float(visual_warning_threshold),
            "source_split": "train",
            "scored_samples": int(summary.total_samples),
            "scored_years": sorted(summary.scored_years),
        },
    )
    print(f"Anomalias totales: {summary.total_anomalies} / {summary.total_samples}")
    print(f"Umbral warning visual: {visual_warning_threshold:.6f}")
    print(f"Umbral anomalia: {threshold:.6f}")
```

Es decir: la linea 76 (`_da._guardar_json(_da.DRIFT_EVENTS_FILE, drift_events)`) y la linea 95 (`print(f"Eventos de drift...")`) desaparecen. El return de `puntuar_dataset_completo` deja de ser tupla.

- [ ] **Step 7: Eliminar campos de drift en `AnomalyConfig`**

En `src/config/config.py:400-411`, borrar:

```python
    # ADWIN activo por defecto; KSWIN y PageHinkley quedan para ajuste posterior.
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
```

- [ ] **Step 8: Eliminar `river` de `pyproject.toml`**

En `pyproject.toml`, borrar la linea `"river>=0.22.0",`.

- [ ] **Step 9: Sincronizar el lockfile**

Run: `uv sync`

Expected: `uv.lock` se regenera sin `river`. Sin errores.

- [ ] **Step 10: Verificar que los tests siguen pasando**

Run: `uv run python -m unittest`

Expected: la suite completa pasa (27 tests o el numero actualizado).

- [ ] **Step 11: Verificar que no quedan referencias huerfanas**

Run: `grep -rn "drift_events\|DRIFT_EVENTS\|use_adwin\|construir_detectores_drift\|river_drift\|RIVER_IMPORT_ERROR\|adwin_\|kswin_\|pagehinkley_" src/ tests/ main.py 2>/dev/null | grep -v __pycache__`

Expected: cero coincidencias.

- [ ] **Step 12: Limpiar README de menciones a drift**

En `README.md`, ediciones puntuales:
- Linea 21: cambiar `7. detecte anomalías por residual y drift sobre la serie de scores,` por `7. detecte anomalías por residual sobre las predicciones del modelo,`.
- Linea 103: cambiar `E3 --> E4[Anomaly scoring + drift]` por `E3 --> E4[Anomaly scoring]`.
- Linea 158: cambiar `Llama a detect_anomalies.py para puntuar anomalías y drift.` por `Llama a detect_anomalies.py para puntuar anomalías.`.
- Linea 163: cambiar `Escribe scores de anomalía, resúmenes y eventos de drift.` por `Escribe scores de anomalía y resúmenes.`.
- Lineas 289-307: bloque `AnomalyConfig` — quitar `anomaly.use_adwin`, `anomaly.adwin_delta`, `anomaly.adwin_clock`, `anomaly.use_kswin`, `anomaly.use_pagehinkley`. Cambiar el titulo de la subseccion: `AnomalyConfig controla scoring y drift:` -> `AnomalyConfig controla scoring de anomalias:`.
- Linea 342: borrar `data/artifacts/anomaly/drift_events.json` de la lista de artefactos.
- Lineas 507-522 (seccion `## Drift`): borrar la seccion entera.
- Linea 597-598: borrar las dos viñetas finales sobre KSWIN/PageHinkley/ADWIN en `Limitaciones`.
- Linea 606: `Comparar ADWIN con KSWIN y PageHinkley.` — borrar este punto de "Siguientes pasos".

- [ ] **Step 13: Borrar el artefacto residual en disco si existe**

Run: `rm -f data/artifacts/anomaly/drift_events.json`

Expected: comando termina sin error (con `-f` no falla si no existe).

- [ ] **Step 14: Formatear los archivos tocados**

Run: `uv run black src/train/detect_anomalies.py src/train/train_baseline.py src/config/config.py`

- [ ] **Step 15: Commit**

```bash
git add src/train/detect_anomalies.py src/train/train_baseline.py src/config/config.py pyproject.toml uv.lock README.md
git commit -m "refactor(anomalies): eliminar drift detection (ADWIN/KSWIN/PageHinkley)

Codigo sin consumidor: drift_events.json se escribia pero ningun modulo
lo lee. Conceptualmente redundante con anomaly_score. Elimina dependencia
externa river."
```

---

## Task 2: Reutilizar `_EscritorParquetPorBloques`

**Por que:** `_EscritorParquetIncremental` (71 LOC en `detect_anomalies.py`) y `_EscritorParquetPorBloques` (~110 LOC en `parquet_io.py`) implementan el mismo patron buffer + temp-rename atomico. Mantener dos copias divergentes invita a bugs sutiles.

**Diferencia funcional a preservar:** `_EscritorParquetIncremental.finalizar()` devuelve `int` (filas escritas) y borra el archivo final si no hubo writes; `_EscritorParquetPorBloques.finalizar()` devuelve `bool`. El caller (`puntuar_dataset_completo`) no usa el retorno hoy, asi que el cambio de tipo es seguro.

**Files:**
- Modificar: `src/train/detect_anomalies.py:65-136, 573`
- Test: `tests/test_detect_anomalies.py`

- [ ] **Step 1: Anadir test que verifica el tracking de filas escritas via `summary.total_samples`**

El reemplazo cambia el tipo de retorno de `finalizar()` (int -> bool). Como el caller usa `summary.total_samples` para reportar filas, este test garantiza que la metrica externa sigue intacta.

En `tests/test_detect_anomalies.py`, anadir al final de la clase:

```python
    def test_resumen_total_samples_acumula_lotes(self):
        summary = detect_anomalies._ResumenPuntuacionAnomalias()
        lote_1 = pd.DataFrame(
            {
                "LapUID": ["lap_1", "lap_1"],
                "Year": [2025, 2025],
                "GP": ["Spain", "Spain"],
                "Driver": ["ALO", "ALO"],
                "LapNumber": [4, 4],
                "SampleInLap": [1, 2],
                "anomaly_score": [0.5, 1.5],
                "is_anomaly": [False, True],
                "severity": ["normal", "warning"],
            }
        )
        lote_2 = lote_1.assign(
            SampleInLap=[3, 4], anomaly_score=[2.5, 3.5], is_anomaly=[True, True]
        )

        summary.actualizar(lote_1)
        summary.actualizar(lote_2)

        self.assertEqual(summary.total_samples, 4)
        self.assertEqual(summary.total_anomalies, 3)
```

- [ ] **Step 2: Run test, debe pasar con la implementacion actual (es un baseline)**

Run: `uv run python -m unittest tests.test_detect_anomalies.DetectAnomaliesTests.test_resumen_total_samples_acumula_lotes -v`

Expected: PASS. Sirve como red de seguridad para el reemplazo.

- [ ] **Step 3: Importar `_EscritorParquetPorBloques` en `detect_anomalies.py`**

En `src/train/detect_anomalies.py`, anadir junto a los demas imports de `src.*`:

```python
from src.data.parquet_io import _EscritorParquetPorBloques
```

- [ ] **Step 4: Eliminar la clase `_EscritorParquetIncremental`**

En `src/train/detect_anomalies.py`, borrar las lineas 65-136 (toda la clase y su docstring).

- [ ] **Step 5: Sustituir el uso en `puntuar_dataset_completo`**

En `src/train/detect_anomalies.py`, cambiar:

```python
    writer = _EscritorParquetIncremental(ANOMALY_SCORES_FILE)
```

por:

```python
    writer = _EscritorParquetPorBloques(
        ANOMALY_SCORES_FILE, target_rows=ANOMALY_SCORE_WRITE_ROWS
    )
```

`_EscritorParquetPorBloques` ya expone `escribir`, `finalizar` y `descartar` con la misma semantica de buffer + temp/rename, asi que el resto del cuerpo no cambia.

- [ ] **Step 6: Verificar que no quedan referencias a `_EscritorParquetIncremental`**

Run: `grep -rn "_EscritorParquetIncremental" src/ tests/ 2>/dev/null | grep -v __pycache__`

Expected: cero coincidencias.

- [ ] **Step 7: Tests completos**

Run: `uv run python -m unittest`

Expected: todos los tests pasan.

- [ ] **Step 8: Smoke test — puntuar y leer el parquet generado**

Si hay artefactos previos del pipeline disponibles, ejecutar el bloque de anomalias aislado o un test ad-hoc en consola:

Run:
```bash
uv run python -c "
from pathlib import Path
import pandas as pd
import tempfile
from src.data.parquet_io import _EscritorParquetPorBloques

with tempfile.TemporaryDirectory() as t:
    out = Path(t) / 'x.parquet'
    w = _EscritorParquetPorBloques(out, target_rows=2)
    w.escribir(pd.DataFrame({'a': [1, 2, 3]}))
    w.finalizar()
    print(pd.read_parquet(out))
"
```

Expected: imprime un DataFrame con la columna `a` y valores 1, 2, 3.

- [ ] **Step 9: Formato y commit**

Run: `uv run black src/train/detect_anomalies.py tests/test_detect_anomalies.py`

```bash
git add src/train/detect_anomalies.py tests/test_detect_anomalies.py
git commit -m "refactor(anomalies): reutilizar _EscritorParquetPorBloques

Elimina duplicado de logica de escritura parquet incremental."
```

---

## Task 3: Simplificar `_ResumenPuntuacionAnomalias` con groupby post-hoc

**Por que:** la agregacion incremental por lote (160 LOC) se justifica solo si no se puede cargar el parquet en RAM. Con muestreo activo el parquet de scores rara vez supera 2-3M filas; las 8 columnas necesarias caben en ~150 MB. La agregacion post-hoc con `pd.read_parquet(columns=...) + groupby().agg()` es trivial, tiene los mismos resultados y es mas facil de revisar.

**Contrato a preservar:** los cuatro parquets de salida deben mantener exactamente las mismas columnas que hoy:
- `top_anomalous_samples.parquet`: las columnas de `anomaly_scores.parquet` filtradas a los top N por `anomaly_score`.
- `anomaly_by_lap.parquet`: `LapUID, Year, GP, Driver, LapNumber, max_anomaly_score, anomaly_count, sample_count, mean_anomaly_score, anomaly_rate, top_sample_in_lap, max_severity`.
- `anomaly_by_driver.parquet`: `Driver, Year, max_anomaly_score, anomaly_count, sample_count, mean_anomaly_score, anomaly_rate`.
- `anomaly_by_gp.parquet`: `Year, GP, max_anomaly_score, anomaly_count, sample_count, mean_anomaly_score, anomaly_rate`.

El dashboard (`src/dashboard/data.py:47-48, 143-172`) consume `max_severity` y `top_sample_in_lap` desde `anomaly_by_lap.parquet`. Estas columnas NO se pueden quitar.

**Tambien debe preservarse** la API publica: `puntuar_dataset_completo` sigue devolviendo un objeto con atributos `total_samples`, `total_anomalies`, `scored_years` (los lee `train_baseline.py` para `thresholds.json`).

**Files:**
- Modificar: `src/train/detect_anomalies.py:138-297, 614`
- Test: `tests/test_detect_anomalies.py`

- [ ] **Step 1: Test que congela la forma de los agregados de salida**

En `tests/test_detect_anomalies.py`, anadir test que escribe un parquet de scores sintetico y verifica que la nueva funcion produce las mismas columnas y valores que el comportamiento actual:

```python
    def test_agregar_resumenes_desde_parquet_genera_columnas_esperadas(self):
        scores = pd.DataFrame(
            {
                "LapUID": ["lap_1", "lap_1", "lap_2", "lap_2"],
                "Year": [2025, 2025, 2025, 2025],
                "GP": ["Spain", "Spain", "Spain", "Spain"],
                "Driver": ["ALO", "ALO", "SAI", "SAI"],
                "LapNumber": [4, 4, 5, 5],
                "SampleInLap": [1, 2, 1, 2],
                "anomaly_score": [0.5, 3.0, 1.5, 0.2],
                "is_anomaly": [False, True, False, False],
                "severity": ["normal", "high", "warning", "normal"],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            scores_file = Path(temp_dir) / "anomaly_scores.parquet"
            scores.to_parquet(scores_file, index=False)

            top_file = Path(temp_dir) / "top.parquet"
            lap_file = Path(temp_dir) / "lap.parquet"
            driver_file = Path(temp_dir) / "driver.parquet"
            gp_file = Path(temp_dir) / "gp.parquet"

            total_samples, total_anomalies, scored_years = (
                detect_anomalies.agregar_resumenes_desde_parquet(
                    scores_file=scores_file,
                    top_file=top_file,
                    lap_file=lap_file,
                    driver_file=driver_file,
                    gp_file=gp_file,
                    top_n=2,
                )
            )

        self.assertEqual(total_samples, 4)
        self.assertEqual(total_anomalies, 1)
        self.assertEqual(scored_years, [2025])

        lap_summary = pd.read_parquet(lap_file)
        self.assertEqual(
            sorted(lap_summary.columns),
            sorted(
                [
                    "LapUID", "Year", "GP", "Driver", "LapNumber",
                    "max_anomaly_score", "anomaly_count", "sample_count",
                    "mean_anomaly_score", "anomaly_rate",
                    "top_sample_in_lap", "max_severity",
                ]
            ),
        )
        lap_1 = lap_summary.loc[lap_summary["LapUID"] == "lap_1"].iloc[0]
        self.assertEqual(lap_1["max_severity"], "high")
        self.assertEqual(lap_1["top_sample_in_lap"], 2)
        self.assertAlmostEqual(lap_1["mean_anomaly_score"], 1.75)

        top = pd.read_parquet(top_file)
        self.assertEqual(len(top), 2)
        self.assertEqual(top.iloc[0]["anomaly_score"], 3.0)

        driver_summary = pd.read_parquet(driver_file)
        self.assertIn("mean_anomaly_score", driver_summary.columns)

        gp_summary = pd.read_parquet(gp_file)
        self.assertIn("mean_anomaly_score", gp_summary.columns)
```

- [ ] **Step 2: Verificar que falla porque la funcion no existe**

Run: `uv run python -m unittest tests.test_detect_anomalies.DetectAnomaliesTests.test_agregar_resumenes_desde_parquet_genera_columnas_esperadas -v`

Expected: FAIL con `AttributeError: module 'src.train.detect_anomalies' has no attribute 'agregar_resumenes_desde_parquet'`.

- [ ] **Step 3: Implementar `agregar_resumenes_desde_parquet`**

En `src/train/detect_anomalies.py`, anadir esta funcion (cerca de `puntuar_dataset_completo`):

```python
SUMMARY_COLUMNS = [
    "LapUID",
    "Year",
    "GP",
    "Driver",
    "LapNumber",
    "SampleInLap",
    "anomaly_score",
    "is_anomaly",
    "severity",
]


def agregar_resumenes_desde_parquet(
    scores_file: Path,
    top_file: Path,
    lap_file: Path,
    driver_file: Path,
    gp_file: Path,
    top_n: int,
) -> tuple[int, int, list[int]]:
    """Lee anomaly_scores.parquet y genera top + agregados por vuelta/piloto/GP.

    Devuelve (total_samples, total_anomalies, scored_years) para que el caller
    los persista en thresholds.json sin volver a tocar el parquet.
    """
    scores = pd.read_parquet(scores_file, columns=SUMMARY_COLUMNS)

    total_samples = int(len(scores))
    total_anomalies = int(scores["is_anomaly"].sum())
    scored_years = sorted(int(year) for year in scores["Year"].dropna().unique())

    top = scores.sort_values("anomaly_score", ascending=False).head(top_n)
    top.to_parquet(top_file, index=False)

    lap_summary = _agregar_por_vuelta(scores)
    lap_summary.to_parquet(lap_file, index=False)

    driver_summary = _agregar_simple(scores, ["Driver", "Year"], "mean_anomaly_score")
    driver_summary.to_parquet(driver_file, index=False)

    gp_summary = _agregar_simple(scores, ["Year", "GP"], "mean_anomaly_score")
    gp_summary.to_parquet(gp_file, index=False)

    return total_samples, total_anomalies, scored_years


def _agregar_por_vuelta(scores: pd.DataFrame) -> pd.DataFrame:
    """Agrega por LapUID con max_severity y top_sample_in_lap."""
    keys = ["LapUID", "Year", "GP", "Driver", "LapNumber"]
    base = (
        scores.groupby(keys, dropna=False)
        .agg(
            max_anomaly_score=("anomaly_score", "max"),
            anomaly_count=("is_anomaly", "sum"),
            sample_count=("anomaly_score", "size"),
            mean_anomaly_score=("anomaly_score", "mean"),
        )
        .reset_index()
    )
    base["anomaly_rate"] = base["anomaly_count"] / base["sample_count"]

    top_idx = scores.groupby(keys, dropna=False)["anomaly_score"].idxmax()
    top_rows = scores.loc[top_idx, keys + ["SampleInLap"]].rename(
        columns={"SampleInLap": "top_sample_in_lap"}
    )

    severity_rank = scores.assign(
        _rank=scores["severity"].map(SEVERITY_RANK).fillna(0)
    )
    max_severity = (
        severity_rank.groupby(keys, dropna=False)["_rank"]
        .max()
        .reset_index()
    )
    max_severity["max_severity"] = (
        max_severity["_rank"].fillna(0).astype(int).map(RANK_SEVERITY)
    )
    max_severity = max_severity.drop(columns=["_rank"])

    summary = base.merge(top_rows, on=keys, how="left").merge(
        max_severity, on=keys, how="left"
    )
    return summary.sort_values("max_anomaly_score", ascending=False).reset_index(
        drop=True
    )


def _agregar_simple(
    scores: pd.DataFrame,
    keys: list[str],
    sort_column: str,
) -> pd.DataFrame:
    """Agregacion plana por piloto o GP (sin severidad)."""
    summary = (
        scores.groupby(keys, dropna=False)
        .agg(
            max_anomaly_score=("anomaly_score", "max"),
            anomaly_count=("is_anomaly", "sum"),
            sample_count=("anomaly_score", "size"),
            mean_anomaly_score=("anomaly_score", "mean"),
        )
        .reset_index()
    )
    summary["anomaly_rate"] = summary["anomaly_count"] / summary["sample_count"]
    return summary.sort_values(sort_column, ascending=False).reset_index(drop=True)
```

- [ ] **Step 4: Verificar que el test pasa**

Run: `uv run python -m unittest tests.test_detect_anomalies.DetectAnomaliesTests.test_agregar_resumenes_desde_parquet_genera_columnas_esperadas -v`

Expected: PASS.

- [ ] **Step 5: Reemplazar `_ResumenPuntuacionAnomalias` por una clase minima de contadores**

`puntuar_dataset_completo` y `train_baseline.py` necesitan un objeto con `total_samples`, `total_anomalies`, `scored_years`. Sustituir las lineas 138-297 de `src/train/detect_anomalies.py` por:

```python
class _ResumenPuntuacionAnomalias:
    """Contadores ligeros calculados durante la puntuacion incremental.

    Los agregados por vuelta/piloto/GP se generan con `agregar_resumenes_desde_parquet`
    leyendo el parquet final, no en linea.
    """

    def __init__(self) -> None:
        self.total_samples = 0
        self.total_anomalies = 0
        self.scored_years: set[int] = set()

    def actualizar(self, scores: pd.DataFrame) -> None:
        if scores.empty:
            return
        self.total_samples += len(scores)
        self.total_anomalies += int(scores["is_anomaly"].sum())
        if "Year" in scores.columns:
            self.scored_years.update(
                int(year) for year in scores["Year"].dropna().unique()
            )
```

- [ ] **Step 6: Cambiar `puntuar_dataset_completo` para llamar a la nueva funcion**

En `src/train/detect_anomalies.py`, sustituir la linea final del `try` (`writer.finalizar()`) y el `summary.guardar_resumenes()` posterior por:

```python
        writer.finalizar()
    except Exception:
        writer.descartar()
        raise

    total, anomalies, years = agregar_resumenes_desde_parquet(
        scores_file=ANOMALY_SCORES_FILE,
        top_file=TOP_SAMPLES_FILE,
        lap_file=LAP_SUMMARY_FILE,
        driver_file=DRIVER_SUMMARY_FILE,
        gp_file=GP_SUMMARY_FILE,
        top_n=config.anomaly.top_n,
    )
    # Sobreescribimos con los valores autoritativos del parquet final por si la
    # contabilidad incremental se desincronizo (ej. lotes vacios filtrados).
    summary.total_samples = total
    summary.total_anomalies = anomalies
    summary.scored_years = set(years)
    return summary
```

- [ ] **Step 7: Tests completos**

Run: `uv run python -m unittest`

Expected: pasa todo. El test antiguo `test_resumen_por_vuelta_incluye_max_severity_y_top_sample_in_lap` apunta a metodos que ya no existen (`_combinar_grupos`, `lap_partials`). Adaptarlo:

Sustituir el cuerpo de ese test (lineas 121-150) por uno que valide la misma propiedad sobre `_agregar_por_vuelta`:

```python
    def test_agregar_por_vuelta_incluye_max_severity_y_top_sample_in_lap(self):
        scores = pd.DataFrame(
            {
                "LapUID": ["lap_1", "lap_1", "lap_2"],
                "Year": [2025, 2025, 2025],
                "GP": ["Spain", "Spain", "Spain"],
                "Driver": ["ALO", "ALO", "SAI"],
                "LapNumber": [4, 4, 5],
                "SampleInLap": [1, 2, 1],
                "anomaly_score": [0.5, 3.0, 1.5],
                "is_anomaly": [False, True, False],
                "severity": ["normal", "high", "warning"],
            }
        )

        result = detect_anomalies._agregar_por_vuelta(scores)
        lap_1 = result.loc[result["LapUID"] == "lap_1"].iloc[0]
        lap_2 = result.loc[result["LapUID"] == "lap_2"].iloc[0]

        self.assertEqual(lap_1["max_severity"], "high")
        self.assertEqual(lap_1["top_sample_in_lap"], 2)
        self.assertEqual(lap_2["max_severity"], "warning")
        self.assertEqual(lap_2["top_sample_in_lap"], 1)
```

Run de nuevo: `uv run python -m unittest`

Expected: PASS.

- [ ] **Step 8: Verificar que no quedan referencias a metodos eliminados**

Run: `grep -rn "lap_partials\|driver_partials\|gp_partials\|_combinar_grupos\|_acumular_grupo\|guardar_resumenes" src/ tests/ 2>/dev/null | grep -v __pycache__`

Expected: cero coincidencias.

- [ ] **Step 9: Formato y commit**

Run: `uv run black src/train/detect_anomalies.py tests/test_detect_anomalies.py`

```bash
git add src/train/detect_anomalies.py tests/test_detect_anomalies.py
git commit -m "refactor(anomalies): agregar resumenes con groupby post-hoc

Sustituye 160 LOC de agregacion incremental por lectura del parquet final
con groupby().agg(). Mismo contrato de columnas en todos los artefactos
(max_severity y top_sample_in_lap se preservan en anomaly_by_lap)."
```

---

## Task 4: Reutilizar `reconstruir_matriz_features` para scoring (eliminar OHE manual)

**Por que:** `construir_entradas_puntuacion` (lineas 327-353) reimplementa OHE a mano. `src/train/preprocessing.py:120-143` ya tiene `reconstruir_matriz_features(raw, contrato)` que aplica el contrato `feature_columns.json` (categorias congeladas + reindex), esta cubierta por tests y la usan otros caminos del pipeline. Centralizar el scoring en esa funcion elimina la divergencia silenciosa.

**Files:**
- Modificar: `src/train/detect_anomalies.py:327-353, 560-615`
- Modificar: `src/train/train_baseline.py:50-75`
- Test: `tests/test_detect_anomalies.py`

- [ ] **Step 1: Test del nuevo flujo basado en contrato**

En `tests/test_detect_anomalies.py`, anadir:

```python
    def test_construir_entradas_puntuacion_con_contrato_aplica_categorias_congeladas(
        self,
    ):
        contrato = {
            "target_column": "y_delta_d_1s",
            "training_columns": [
                "Year", "GP", "Driver", "LapNumber", "SampleInLap", "Speed", "LapUID",
            ],
            "categorical_columns": ["GP", "Driver"],
            "categorical_categories": {
                "GP": ["Spain"],
                "Driver": ["HAM"],
            },
            "encoded_feature_order": [
                "Year", "LapNumber", "SampleInLap", "Speed", "GP_Spain", "Driver_HAM",
            ],
            "drop_columns": ["LapUID", "y_delta_d_1s"],
            "preprocessing_drop_columns": ["Time", "SessionTime", "Date"],
        }

        score_data = pd.DataFrame(
            {
                "LapUID": ["lap_2025"],
                "Year": [2025],
                "GP": ["Australia"],  # categoria nueva, debe colapsar a 0
                "Driver": ["NOR"],    # categoria nueva, debe colapsar a 0
                "LapNumber": [7],
                "SampleInLap": [3],
                "Speed": [250.0],
                "y_delta_d_1s": [70.0],
            }
        )

        features, target, info = (
            detect_anomalies.construir_entradas_puntuacion_con_contrato(
                score_data, contrato
            )
        )

        self.assertEqual(features.columns.tolist(), contrato["encoded_feature_order"])
        self.assertEqual(features.loc[0, "GP_Spain"], 0)
        self.assertEqual(features.loc[0, "Driver_HAM"], 0)
        self.assertEqual(target.tolist(), [70.0])
        self.assertEqual(info.loc[0, "LapUID"], "lap_2025")
```

- [ ] **Step 2: Run test, debe fallar**

Run: `uv run python -m unittest tests.test_detect_anomalies.DetectAnomaliesTests.test_construir_entradas_puntuacion_con_contrato_aplica_categorias_congeladas -v`

Expected: FAIL con `AttributeError: ... 'construir_entradas_puntuacion_con_contrato'`.

- [ ] **Step 3: Implementar la nueva funcion**

En `src/train/detect_anomalies.py`, anadir junto a `construir_entradas_puntuacion`:

```python
from src.train.preprocessing import reconstruir_matriz_features


def construir_entradas_puntuacion_con_contrato(
    score_data: pd.DataFrame,
    contrato: dict,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Como construir_entradas_puntuacion pero usando el contrato persistido.

    Reutiliza reconstruir_matriz_features para garantizar que el OHE de scoring
    coincide exactamente con el de train (categorias congeladas, columnas
    reindexadas).
    """
    target_col = contrato["target_column"]
    y_score = score_data[target_col].astype("float32").reset_index(drop=True)
    score_features = reconstruir_matriz_features(score_data, contrato)
    score_info = construir_info_puntuacion(score_data)
    return score_features, y_score, score_info
```

`reconstruir_matriz_features` ya filtra `training_columns` (excluyendo `LapUID` y `target`), aplica las categorias congeladas y reindexa a `encoded_feature_order`. Es exactamente la misma logica que la version manual pero usando la fuente de verdad del pipeline.

- [ ] **Step 4: Verificar que el test pasa**

Run: `uv run python -m unittest tests.test_detect_anomalies.DetectAnomaliesTests.test_construir_entradas_puntuacion_con_contrato_aplica_categorias_congeladas -v`

Expected: PASS.

- [ ] **Step 5: Cambiar `puntuar_dataset_completo` para aceptar contrato**

En `src/train/detect_anomalies.py`, sustituir la firma y el cuerpo del bucle:

```python
def puntuar_dataset_completo(
    model_name: str,
    model: Any,
    contrato: dict,
    threshold: float,
    visual_warning_threshold: float | None = None,
) -> _ResumenPuntuacionAnomalias:
    """Puntua todo el dataset (train + test) por lotes para que el dashboard
    pueda filtrar por split sin recarga."""
    if visual_warning_threshold is None:
        visual_warning_threshold = threshold

    writer = _EscritorParquetPorBloques(
        ANOMALY_SCORES_FILE, target_rows=ANOMALY_SCORE_WRITE_ROWS
    )
    summary = _ResumenPuntuacionAnomalias()
    training_columns = contrato["training_columns"]

    try:
        for score_data in iterar_tablas_puntuacion_completa(training_columns):
            x_score, y_score, score_info = (
                construir_entradas_puntuacion_con_contrato(score_data, contrato)
            )
            y_hat_score = predecir_features_modelo(model, x_score)
            score_results = construir_resultados_puntuacion(
                score_info,
                y_score,
                y_hat_score,
                threshold=threshold,
                visual_warning_threshold=visual_warning_threshold,
            )

            summary.actualizar(score_results)
            writer.escribir(score_results)

            del score_data, x_score, y_score, score_info, y_hat_score, score_results
            gc.collect()

        writer.finalizar()
    except Exception:
        writer.descartar()
        raise

    total, anomalies, years = agregar_resumenes_desde_parquet(
        scores_file=ANOMALY_SCORES_FILE,
        top_file=TOP_SAMPLES_FILE,
        lap_file=LAP_SUMMARY_FILE,
        driver_file=DRIVER_SUMMARY_FILE,
        gp_file=GP_SUMMARY_FILE,
        top_n=config.anomaly.top_n,
    )
    summary.total_samples = total
    summary.total_anomalies = anomalies
    summary.scored_years = set(years)
    return summary
```

Cambios respecto a Task 3: `reference_columns` y `training_columns` desaparecen de la firma; entra `contrato`; el bucle usa `construir_entradas_puntuacion_con_contrato`.

- [ ] **Step 6: Eliminar `construir_entradas_puntuacion` antigua**

En `src/train/detect_anomalies.py`, borrar la version manual (lineas 327-353 originales). El test antiguo `test_construir_entradas_puntuacion_reindexa_a_columnas_entrenadas` apunta a esa funcion: convertirlo en un test que use el contrato. Sustituir su cuerpo por:

```python
    def test_construir_entradas_puntuacion_reindexa_a_columnas_entrenadas(self):
        contrato = {
            "target_column": "y_delta_d_1s",
            "training_columns": [
                "LapUID", "Year", "GP", "Driver", "LapNumber", "SampleInLap", "Speed",
            ],
            "categorical_columns": ["GP", "Driver"],
            "categorical_categories": {
                "GP": ["Spain"],
                "Driver": ["HAM"],
            },
            "encoded_feature_order": [
                "Year", "LapNumber", "SampleInLap", "Speed", "GP_Spain", "Driver_HAM",
            ],
            "drop_columns": ["LapUID", "y_delta_d_1s"],
            "preprocessing_drop_columns": ["Time", "SessionTime", "Date"],
        }
        score_data = pd.DataFrame(
            {
                "LapUID": ["lap_2025"],
                "Year": [2025],
                "GP": ["Australia"],
                "Driver": ["NOR"],
                "LapNumber": [7],
                "SampleInLap": [3],
                "Speed": [250.0],
                "y_delta_d_1s": [70.0],
            }
        )

        features, target, info = (
            detect_anomalies.construir_entradas_puntuacion_con_contrato(
                score_data, contrato
            )
        )

        self.assertEqual(features.columns.tolist(), contrato["encoded_feature_order"])
        self.assertEqual(features.loc[0, "GP_Spain"], 0)
        self.assertEqual(features.loc[0, "Driver_HAM"], 0)
        self.assertEqual(target.tolist(), [70.0])
        self.assertEqual(info.loc[0, "LapUID"], "lap_2025")
```

(Es duplicado del test del Step 1 — borra uno de los dos para no tenerlos repetidos. Conserva el del Step 1 con el nombre nuevo y borra este.)

- [ ] **Step 7: Cambiar `train_baseline.py` para cargar el contrato y pasarlo**

En `src/train/train_baseline.py`, en `_ejecutar_deteccion_anomalias` (lineas ~42-95), sustituir:

```python
def _ejecutar_deteccion_anomalias(
    model_name: str,
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    training_columns: list[str],
) -> None:
```

por:

```python
def _ejecutar_deteccion_anomalias(
    model_name: str,
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    contrato: dict,
) -> None:
```

Y la llamada interna:

```python
    try:
        summary = _da.puntuar_dataset_completo(
            model_name=model_name,
            model=model,
            contrato=contrato,
            threshold=threshold,
            visual_warning_threshold=visual_warning_threshold,
        )
```

- [ ] **Step 8: Pasar el contrato desde `ejecutar_entrenamiento`**

En `src/train/train_baseline.py:270-275`, ya tenemos `contrato` en memoria (linea 200) — pero se hace `del raw_train_data` y luego se vuelve a leer del fichero. La forma mas robusta es leerlo del JSON persistido para reflejar exactamente lo que el dashboard veria:

```python
    if config.train.run_anomaly_detection:
        best_model = cargar_modelo(best_model_name)
        if best_model is not None:
            with open(contrato_file, "r") as f:
                contrato = json.load(f)
            _ejecutar_deteccion_anomalias(
                best_model_name, best_model, x_train, y_train, contrato
            )
```

`contrato_file` ya esta definido en linea 201. Este `contrato = json.load(f)` re-lee el JSON; reutiliza el nombre local sin problema.

- [ ] **Step 9: Tests completos**

Run: `uv run python -m unittest`

Expected: todos los tests pasan.

- [ ] **Step 10: Verificar que no quedan referencias a la firma antigua**

Run: `grep -rn "reference_columns" src/ tests/ 2>/dev/null | grep -v __pycache__`

Expected: cero coincidencias en `detect_anomalies.py` y `train_baseline.py`. Si aparecen en otros sitios, revisar caso a caso.

- [ ] **Step 11: Formato y commit**

Run: `uv run black src/train/detect_anomalies.py src/train/train_baseline.py tests/test_detect_anomalies.py`

```bash
git add src/train/detect_anomalies.py src/train/train_baseline.py tests/test_detect_anomalies.py
git commit -m "refactor(anomalies): scoring usa reconstruir_matriz_features con contrato

Elimina reimplementacion manual de OHE en detect_anomalies. Garantiza que
scoring y train usan exactamente el mismo encoder via feature_columns.json."
```

---

## Task 5: Marcar la seccion 2.5 del documento de analisis como descartada

**Por que:** mi revision encontro que la severidad de 3 niveles SI tiene consumidor (dashboard: `charts.py:80-92`, `data.py:47-48`, `components.py:96-97`, `copy.py:64-82`). El analisis original concluia lo contrario. El documento debe reflejar la realidad.

**Files:**
- Modificar: `docs/analisis-overengineering-detect-anomalies.md:256-292, 294-308, 354-364`

- [ ] **Step 1: Anadir nota de descarte al inicio de la seccion 2.5**

En `docs/analisis-overengineering-detect-anomalies.md`, sustituir el header `### 2.5 Severidad de 3 niveles -- COMPLEJIDAD SIN CONSUMIDOR` por:

```markdown
### 2.5 Severidad de 3 niveles -- DESCARTADA

> **Revision 2026-05-03**: el analisis original era incorrecto. La severidad
> SI tiene consumidor en el dashboard. Se conserva tal cual.
>
> Evidencia:
> - `src/dashboard/charts.py:80-92`: mapea `severity` a color (`color_by_severity`)
>   y dibuja zonas sombreadas usando `warning_threshold`.
> - `src/dashboard/charts.py:189-220`: dibuja markers diferenciados para
>   `warning` vs `high` con `SEVERITY_COLORS`.
> - `src/dashboard/components.py:96-97`: lee `visual_warning_threshold` para
>   el panel de muestra anomala.
> - `src/dashboard/data.py:47-48`: declara `max_severity` y `top_sample_in_lap`
>   como columnas esperadas en `anomaly_by_lap`.
> - `src/dashboard/copy.py:64-82`: documenta los tres niveles en el glosario.
>
> El argumento del analisis ("nadie consume warning") era falso. Si en el
> futuro se demuestra que algun nivel es ruido, la simplificacion debera
> ir acompanada del cambio en el dashboard, no antes.

(Contenido original del analisis preservado abajo solo como referencia
historica de la propuesta inicial.)
```

- [ ] **Step 2: Quitar la fila de severidad de la tabla resumen**

En la tabla `### Resumen de ahorro estimado` (lineas ~294-308), eliminar la fila:

```markdown
| Severidad 3 niveles | 30 | 5 | -25 |
```

Y ajustar la fila `**Total**`: pasa de `**436** | **70** | **-366**` a `**406** | **65** | **-341**`.

Tambien actualizar la frase final de la seccion: `El archivo pasaria de **645 a ~280 lineas**.` -> `El archivo pasaria de **645 a ~305 lineas**.`

- [ ] **Step 3: Quitar la fila de severidad del orden de prioridad**

En la tabla final `## Orden de prioridad recomendado` (lineas ~354-364), eliminar:

```markdown
| 6 | Simplificar severidad a booleano | Bajo | Bajo |
```

- [ ] **Step 4: Commit**

```bash
git add docs/analisis-overengineering-detect-anomalies.md
git commit -m "docs: descartar seccion 2.5 del analisis de anomalias

La severidad de 3 niveles SI tiene consumidor (dashboard). Se preserva."
```

---

## Verificacion final tras los cuatro refactors

- [ ] **Step 1: Suite completa**

Run: `uv run python -m unittest`

Expected: todos los tests pasan.

- [ ] **Step 2: Confirmar reduccion de LOC**

Run: `wc -l src/train/detect_anomalies.py`

Expected: ~280-310 lineas (desde 615). Si es claramente mas, revisar que no quedo codigo muerto sin borrar.

- [ ] **Step 3: Sanity check del pipeline (opcional, caro)**

Si hay artefactos previos disponibles en `data/processed/final_dataset.parquet` y un modelo en `data/artifacts/models/`, ejecutar solo la fase de anomalias con un subset pequeno y verificar que los parquets de salida tienen las columnas esperadas. Si el coste es alto, indicarlo y dejarlo como verificacion manual del usuario.

- [ ] **Step 4: Confirmar que no se rompio el dashboard**

Run: `uv run streamlit run app.py` (manual, requiere artefactos)

Verificar que el panel de anomalias carga, que `max_severity` aparece coloreado, y que `top_sample_in_lap` resalta la muestra correcta.

---

**Plan listo.** Cuatro refactors independientes con commits separados. Cada tarea preserva los contratos de salida que el dashboard consume. La severidad NO se simplifica (correccion del analisis).
