# TSFEL Greedy MI-Guided Feature Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reemplazar el flujo actual (correlación → MI) por selección greedy guiada por MI: ordena candidatas por MI y añade cada una solo si no está muy correlada con las ya seleccionadas.

**Architecture:** Se reemplaza `filtrar_por_correlacion` + `clasificar_y_seleccionar_variables` por una sola función `seleccionar_por_mi_y_correlacion` que implementa forward selection greedy. La función recibe la matriz limpia, calcula MI, ordena por él, y recorre las candidatas descartando las que superen el umbral de correlación con cualquier feature ya elegida.

**Tech Stack:** Python, pandas, scikit-learn (`mutual_info_regression`), numpy.

---

## Contexto: por qué cambia el flujo

El flujo actual aplica primero un filtro de correlación par-a-par (sin información del target) y luego puntúa por MI. El problema es que la correlación inicial puede descartar features con alta MI solo porque comparten un vecino altamente correlado, aunque ese vecino no haya sido elegido.

El nuevo flujo invierte el orden: primero se sabe cuánto aporta cada feature al target (MI), y la correlación actúa solo como guardia de redundancia durante la selección. De esta forma, la feature con mayor MI siempre entra, y solo se descarta una feature si ya hay una más informativa en el conjunto elegido con la que esté muy correlada.

---

## Nota previa: accesos a config rotos

`feature_selection_tsfel.py` usa `config.TSFEL_MAX_NAN_RATIO`, `config.RANDOM_STATE`, etc. (constantes planas). Pero el `config.py` actual usa dataclasses: `config.tsfel.tsfel_max_nan_ratio`, `config.train.random_state`, etc. Esto significa que la fase 3 ya está rota antes de este cambio. La Tarea 1 también corrige esta inconsistencia.

Tabla de equivalencias:

| Acceso antiguo (roto) | Acceso nuevo (correcto) |
|---|---|
| `config.RANDOM_STATE` | `config.train.random_state` |
| `config.TARGET_COLUMN` | `config.train.target_column` |
| `config.TSFEL_SELECTION_MAX_LAPS` | `config.tsfel.tsfel_selection_max_laps` |
| `config.TSFEL_MAX_NAN_RATIO` | `config.tsfel.tsfel_max_nan_ratio` |
| `config.TSFEL_CORRELATION_THRESHOLD` | `config.tsfel.tsfel_correlation_threshold` |
| `config.TSFEL_MAX_FEATURES` | `config.tsfel.tsfel_max_features` |
| `config.TSFEL_MIN_MUTUAL_INFO` | `config.tsfel.tsfel_min_mutual_info` |

---

## Archivos implicados

| Archivo | Acción |
|---|---|
| `src/data/feature_selection_tsfel.py` | Modificar: añadir `seleccionar_por_mi_y_correlacion`, eliminar `filtrar_por_correlacion` y `clasificar_y_seleccionar_variables`, corregir accesos a config, actualizar `ejecutar_seleccion_tsfel` |
| `README.md` | Modificar: actualizar descripción de la Fase 3 |

---

## Task 1: Reescribir `feature_selection_tsfel.py`

**Files:**
- Modify: `src/data/feature_selection_tsfel.py`

- [ ] **Step 1: Reemplazar el contenido completo del fichero**

El cambio tiene tres partes:
1. Corregir todos los accesos a config (ver tabla en la nota previa).
2. Eliminar `filtrar_por_correlacion` y `clasificar_y_seleccionar_variables`.
3. Añadir `seleccionar_por_mi_y_correlacion` y actualizar `ejecutar_seleccion_tsfel`.

```python
"""Fase 3: selecciona variables TSFEL con selección greedy guiada por MI."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import tsfel
from sklearn.feature_selection import mutual_info_regression

from src import config
from src.data.data_pipeline import extraer_variables_tsfel_por_vuelta
from src.utils import imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
RANKING_FILE = config.paths.feature_selection_dir / "tsfel_feature_ranking.csv"
SELECTED_FEATURES_FILE = config.paths.feature_selection_dir / "selected_tsfel_features.json"
SUMMARY_FILE = config.paths.feature_selection_dir / "feature_selection_summary.json"


def muestrear_vueltas(base_data: pd.DataFrame, max_laps: int) -> pd.DataFrame:
    """Toma una muestra aleatoria controlada de vueltas para limitar el uso de RAM.

    Recibe:
        base_data: DataFrame base sobre el que se hace el muestreo.
        max_laps: Numero maximo de vueltas que se quiere conservar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    lap_ids = base_data["LapUID"].drop_duplicates()

    if len(lap_ids) <= max_laps:
        selected_laps = lap_ids
    else:
        selected_laps = lap_ids.sample(max_laps, random_state=config.train.random_state)

    return base_data[base_data["LapUID"].isin(selected_laps)].copy()


def construir_matriz_tsfel(sample_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extrae variables TSFEL vuelta a vuelta y devuelve matriz de variables y target.

    Recibe:
        sample_data: DataFrame muestreado para la seleccion de variables.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    tsfel_cfg = tsfel.get_features_by_domain("statistical")

    feature_chunks: list[pd.DataFrame] = []
    target_chunks: list[pd.Series] = []

    total_laps = sample_data["LapUID"].nunique()
    for idx, (lap_uid, lap_data) in enumerate(
        sample_data.groupby("LapUID", sort=False), start=1
    ):
        lap_data = lap_data.sort_values("SampleInLap")

        try:
            tsfel_data = extraer_variables_tsfel_por_vuelta(
                lap_data,
                selected_features=None,
                feature_config=tsfel_cfg,
            )
        except Exception as error:
            print(f"  Lap {lap_uid} skipped in phase 3 (TSFEL error: {error})")
            continue

        if tsfel_data.empty:
            continue

        y = lap_data.loc[tsfel_data.index, config.train.target_column]
        valid_mask = y.notna()

        tsfel_data = tsfel_data.loc[valid_mask]
        y = y.loc[valid_mask]

        if tsfel_data.empty:
            continue

        feature_chunks.append(tsfel_data)
        target_chunks.append(y)

        if idx % 20 == 0 or idx == total_laps:
            print(f"  TSFEL laps processed: {idx}/{total_laps}")

    if not feature_chunks:
        return pd.DataFrame(), pd.Series(dtype=float)

    features = pd.concat(feature_chunks, axis=0)
    target = pd.concat(target_chunks, axis=0)
    return features, target


def limpiar_matriz_variables(features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Elimina columnas con demasiados NaN o constantes y rellena los NaN restantes.

    Recibe:
        features: Matriz de variables sobre la que se aplican filtros o rankings.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    initial_columns = len(features.columns)

    nan_ratio = features.isna().mean()
    keep_nan = nan_ratio[nan_ratio <= config.tsfel.tsfel_max_nan_ratio].index
    features = features[keep_nan]

    nunique = features.nunique(dropna=False)
    keep_non_constant = nunique[nunique > 1].index
    features = features[keep_non_constant]

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True))
    features = features.fillna(0)

    summary = {
        "initial_tsfel_columns": initial_columns,
        "after_nan_filter": len(keep_nan),
        "after_constant_filter": len(features.columns),
    }
    return features, summary


def seleccionar_por_mi_y_correlacion(
    features: pd.DataFrame,
    target: pd.Series,
    max_features: int,
    corr_threshold: float,
    min_mi: float = 0.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Selección greedy guiada por MI: ordena candidatas por MI y añade cada una
    solo si no supera el umbral de correlación con ninguna ya seleccionada.

    El orden de MI garantiza que la feature más informativa siempre entra primero.
    La correlación actúa solo como guardia de redundancia, nunca como preselección ciega.

    Recibe:
        features: Matriz de variables ya limpiada.
        target: Serie objetivo alineada con la matriz.
        max_features: Máximo de features a seleccionar.
        corr_threshold: Umbral de correlación absoluta para descartar por redundancia.
        min_mi: Umbral mínimo de MI; candidatas por debajo se descartan antes del greedy.

    Devuelve:
        ranking: DataFrame con todas las features ordenadas por MI descendente.
        selected: Lista de features elegidas, en orden de entrada al conjunto.
    """
    if features.empty:
        return pd.DataFrame(columns=["feature", "mutual_information"]), []

    mi_scores = mutual_info_regression(
        features, target, random_state=config.train.random_state
    )

    ranking = pd.DataFrame(
        {
            "feature": features.columns,
            "mutual_information": mi_scores,
        }
    ).sort_values("mutual_information", ascending=False, ignore_index=True)

    # Descartar features con MI insignificante antes del greedy; si todas caen
    # por debajo del umbral, se ignora el filtro para no devolver lista vacía.
    candidates = ranking[ranking["mutual_information"] >= min_mi]["feature"].tolist()
    if not candidates:
        candidates = ranking["feature"].tolist()

    # Calcular la matriz de correlación una vez sobre el conjunto de candidatas
    # para evitar recalcularla en cada iteración del greedy.
    corr_matrix = features[candidates].corr().abs()

    selected: list[str] = []
    for feature in candidates:
        if len(selected) >= max_features:
            break
        if not selected:
            selected.append(feature)
            continue
        # Descarta si está demasiado correlada con alguna feature ya elegida
        max_corr_with_selected = corr_matrix.loc[feature, selected].max()
        if max_corr_with_selected < corr_threshold:
            selected.append(feature)

    return ranking, selected


def ejecutar_seleccion_tsfel() -> None:
    """Ejecuta la seleccion de variables TSFEL y guarda ranking y seleccion final.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 3 - TSFEL FEATURE SELECTION")

    if not BASE_DATASET_FILE.exists():
        print(f"Base dataset not found: {BASE_DATASET_FILE}")
        return

    base_data = pd.read_parquet(BASE_DATASET_FILE)
    sample_data = muestrear_vueltas(base_data, config.tsfel.tsfel_selection_max_laps)

    print(f"Sample rows: {len(sample_data):,}")
    print(f"Sample laps: {sample_data['LapUID'].nunique()}")

    tsfel_features, target = construir_matriz_tsfel(sample_data)
    if tsfel_features.empty:
        print("TSFEL extraction returned no data.")
        return

    tsfel_features, clean_summary = limpiar_matriz_variables(tsfel_features)
    if tsfel_features.empty:
        print("No TSFEL features left after NaN/constant filtering.")
        return

    ranking, selected = seleccionar_por_mi_y_correlacion(
        tsfel_features,
        target.loc[tsfel_features.index],
        max_features=config.tsfel.tsfel_max_features,
        corr_threshold=config.tsfel.tsfel_correlation_threshold,
        min_mi=config.tsfel.tsfel_min_mutual_info,
    )

    ranking.to_csv(RANKING_FILE, index=False)
    with open(SELECTED_FEATURES_FILE, "w", encoding="utf-8") as file:
        json.dump(selected, file, indent=2)

    candidates_count = len(
        ranking[ranking["mutual_information"] >= config.tsfel.tsfel_min_mutual_info]
    )
    summary = {
        "sample_rows": int(len(sample_data)),
        "sample_laps": int(sample_data["LapUID"].nunique()),
        "clean_summary": clean_summary,
        "candidates_after_min_mi": candidates_count,
        "selected_features": int(len(selected)),
        "selected_feature_names": selected,
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Saved ranking: {RANKING_FILE}")
    print(f"Saved selected features: {SELECTED_FEATURES_FILE}")
    print(f"Saved summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    ejecutar_seleccion_tsfel()
```

- [ ] **Step 2: Formatear el fichero modificado**

```bash
cd /home/sergio/TFG/f1-timeseries-tfg && uv run black src/data/feature_selection_tsfel.py
```

Esperado: `reformatted src/data/feature_selection_tsfel.py` o `1 file left unchanged`.

- [ ] **Step 3: Ejecutar la suite de tests existente para verificar que no se rompió nada**

```bash
cd /home/sergio/TFG/f1-timeseries-tfg && uv run python -m unittest -v 2>&1 | tail -20
```

Esperado: `OK` o solo fallos en tests preexistentes.

- [ ] **Step 4: Commit**

```bash
git add src/data/feature_selection_tsfel.py
git commit -m "feat: reemplazar correlación previa por selección greedy guiada por MI en fase 3 TSFEL"
```

---

## Task 2: Actualizar README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Actualizar la sección "Decisiones metodológicas (fijas)"**

Localizar y reemplazar:

```markdown
- Selección de TSFEL con filtros simples:
  - limpieza de columnas problemáticas,
  - correlación,
  - mutual information.
```

Por:

```markdown
- Selección de TSFEL con selección greedy guiada por MI:
  - limpieza de columnas problemáticas (NaN y constantes),
  - mutual information para ordenar candidatas por relevancia con el target,
  - correlación como guardia de redundancia en el bucle greedy (se descarta una
    feature si ya hay una más informativa con correlación alta en el conjunto elegido).
```

- [ ] **Step 2: Actualizar la descripción de `feature_selection_tsfel.py` en "Scripts y qué hace cada uno"**

Localizar y reemplazar:

```markdown
- `src/feature_selection_tsfel.py`
  - Toma muestra controlada de vueltas.
  - Extrae TSFEL estadístico.
  - Limpia columnas constantes/NaN.
  - Filtra correlación alta.
  - Calcula mutual information.
  - Guarda ranking y lista final de features TSFEL.
```

Por:

```markdown
- `src/feature_selection_tsfel.py`
  - Toma muestra controlada de vueltas.
  - Extrae TSFEL estadístico.
  - Limpia columnas constantes/NaN.
  - Calcula MI con el target para todas las candidatas y las ordena por relevancia.
  - Selección greedy: añade cada feature solo si no supera el umbral de correlación
    con ninguna ya seleccionada.
  - Guarda ranking y lista final de features TSFEL.
```

- [ ] **Step 3: Formatear y verificar que el README no tiene errores de sintaxis Markdown**

Revisar visualmente que los bloques de lista están bien indentados y no hay texto cortado.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: actualizar README con nuevo flujo greedy MI en fase 3 TSFEL"
```

---

## Self-review

**Cobertura del spec:**

| Requisito del usuario | Tarea |
|---|---|
| Primero MI, luego correlación como filtro | Task 1 — `seleccionar_por_mi_y_correlacion` |
| Greedy: entra si no está correlada con las ya elegidas | Task 1 — bucle greedy con `corr_matrix.loc[feature, selected].max()` |
| Comentarios de intención, no de repetición de código | Task 1 — comentarios en la función nueva |
| Actualizar README | Task 2 |

**Placeholder scan:** Ningún "TBD" ni paso sin código.

**Consistencia de tipos:** La función devuelve `tuple[pd.DataFrame, list[str]]` en todos los caminos (incluyendo el caso vacío). `ejecutar_seleccion_tsfel` usa `ranking` y `selected` directamente de esa tupla.

**Riesgo detectado:** La importación en `feature_selection_tsfel.py` apunta a `src.data.data_pipeline`. Verificar que ese path es correcto antes de ejecutar la fase completa (la fase 3 no se puede probar sin el dataset base).
