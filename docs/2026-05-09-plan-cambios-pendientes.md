# Plan: cambios pendientes tras selección de modelo CV post-Optuna

## Estado de partida

El plan `docs/2026-05-05-readme-cambio-seleccion-modelo-post-optuna.md` tenía 6
secciones + 4 apéndices. De ellas ya están hechas:

- **Cambio mínimo de código (sección 1):** `_seleccionar_mejor_modelo()` en
  `src/train/train_baseline.py:43` prioriza Optuna CV > GroupKFold manual >
  test set. Correcto.
- **Sustituir selección actual (sección 2):** `ejecutar_entrenamiento` llama a
  `_seleccionar_mejor_modelo` en `train_baseline.py:326`. Correcto.
- **Corrección borde inicial de vuelta:** `report_min_sample_in_lap = 10` ya
  aplicado en `src/train/detect_anomalies.py`.

Quedan pendientes 3 bloques que este plan detalla.

---

## Errores detectados en revisión propia y corregidos

1. **`PitInTime`/`PitOutTime` no existen en `final_dataset.parquet`:** se usan
   en `es_vuelta_limpia` durante extracción pero no se persisten. Eliminados
   del filtro del ámbito 0 y de `REFERENCE_METADATA_COLUMNS`. Documentado que
   el filtrado de pit ya ocurre upstream.
2. **`pd.read_csv(cv_results.csv)` sin `header=[0,1]`:** las columnas son
   multi-nivel (`MAE.mean`, `MAE.std`, etc). Corregido.
3. **Función fantasma `cargar_feature_columns`:** no existe en `data.py`.
   Eliminada de la lista de funciones a conservar.
4. **`ejecutar_export_react()` sin parámetros:** ahora toma `top_n` de
   `config.anomaly.top_n` y `output_dir` de `config.paths.react_data_dir`.
5. **`app.py` y `test_dashboard_charts.py` huérfanos:** incluidos en la lista
   de archivos a eliminar junto con `src/dashboard/`.
6. **`frontend/README.md` referencia el CLI antiguo:** añadido a la lista de
   archivos a actualizar.
7. **Orden de fases en `main.py`:** documentado que `run_react_export` debe ir
   después de `run_inspect_anomaly_phase`.

---

## Bloque 1: Referencia de vueltas por vecindad de stint (Phase 8)

### Diagnóstico

`buscar_vuelta_referencia()` en `src/train/inspect_anomalies.py:494` tiene solo
dos ámbitos:

1. `same_driver_same_year_gp`
2. `same_driver_same_gp`

Esto provoca que para una vuelta anómala como `2023_Netherlands_RUS_lap_33`
(stint 4, HARD) se elija `lap 13` (stint 2, HARD), veinte vueltas atrás. Existe
una vuelta vecina `lap 32` (mismo stint, mismo compuesto, severidad normal) que
sería mucho mejor referencia pero no se prioriza porque el ranking actual no
prioriza vecindad temporal.

### Criterio nuevo

Añadir un ámbito 0 antes de los existentes:

> Para una vuelta anómala `lap N`, preferir la vuelta vecina más cercana del
> mismo `(Driver, Year, GP, Stint)` y mismo `Compound`, con severidad normal
> (`max_severity == "normal"`). Las vueltas pit-in/pit-out ya están excluidas
> del dataset por `es_vuelta_limpia` en extracción.

Orden de búsqueda dentro del stint: `N-1, N+1, N-2, N+2, ...`

### Cambios necesarios

#### 1.1 `REFERENCE_METADATA_COLUMNS` — sin cambios

**Archivo:** `src/train/inspect_anomalies.py:32`

NO se añaden `PitInTime`/`PitOutTime`. Motivo: `es_vuelta_limpia` en
`src/data/cleaning.py` ya filtra pit-in/pit-out durante la extracción, por lo
que `final_dataset.parquet` solo contiene vueltas limpias. El filtro de pit en
el ámbito 0 del punto 1.5 es redundante y no se incluye.

#### 1.2 `construir_tabla_metadata_vueltas` — propagar `max_severity`

**Archivo:** `src/train/inspect_anomalies.py:158`

Añadir `max_severity` a `ordered_columns` para que sea explícita (ya está en
`remaining_columns` porque `anomaly_by_lap` la tiene, pero hacerla explícita
evita sorpresas):

```python
ordered_columns = [
    "LapUID",
    "Year",
    "GP",
    "Driver",
    "LapNumber",
    "mean_anomaly_score",
    "max_anomaly_score",
    "max_severity",        # añadir
    "Stint",
    "Compound",
    "TyreLife",
    "FreshTyre",
]
```

#### 1.3 `ejecutar_inspeccion_anomalias` — incluir `max_severity` en el merge

**Archivo:** `src/train/inspect_anomalies.py:1201-1219`

Añadir `max_severity` a las columnas del merge (es la única columna nueva
necesaria; `PitInTime`/`PitOutTime` no se necesitan porque `es_vuelta_limpia`
ya filtra upstream):

```python
lap_scores = lap_scores.drop(
    columns=["Year", "GP", "Driver", "LapNumber"], errors="ignore"
).merge(
    lap_metadata[
        [
            "LapUID",
            "Year",
            "GP",
            "Driver",
            "LapNumber",
            "Stint",
            "Compound",
            "TyreLife",
            "FreshTyre",
            "max_severity",     # nuevo
        ]
    ],
    on="LapUID",
    how="left",
)
```

#### 1.4 `enriquecer_candidatos_referencia` — añadir `lap_number_signed_diff`

**Archivo:** `src/train/inspect_anomalies.py:404`

Añadir:

```python
enriched["lap_number_signed_diff"] = enriched["LapNumber"].apply(
    lambda value: (
        float(value) - float(target_lap["LapNumber"])
        if valor_disponible(value) and valor_disponible(target_lap.get("LapNumber"))
        else 0.0
    )
)
```

#### 1.5 `buscar_vuelta_referencia` — nuevo ámbito `same_driver_same_stint_adjacent`

**Archivo:** `src/train/inspect_anomalies.py:494`

Añadir antes de `scope_filters` un ámbito nuevo:

```python
# Ambito 0: vecindad temporal dentro del mismo stint
# Nota: no filtramos PitInTime/PitOutTime porque es_vuelta_limpia ya
# descarta esas vueltas en la extraccion. El final_dataset solo tiene
# vueltas limpias.
same_stint_filter = (
    same_driver_filter
    & (lap_scores["Year"] == target_lap["Year"])
    & (lap_scores["GP"] == target_lap["GP"])
    & (lap_scores["Stint"] == target_lap.get("Stint"))
    & (lap_scores["Compound"] == target_lap.get("Compound"))
    & (lap_scores["max_severity"] == "normal")
)

if target_lap.get("FreshTyre") is not None and pd.notna(target_lap.get("FreshTyre")):
    same_stint_filter = same_stint_filter & (
        lap_scores["FreshTyre"] == target_lap["FreshTyre"]
    )

reference_lap, match_details = buscar_mejor_candidato_en_ambito(
    target_lap=target_lap,
    lap_scores=lap_scores,
    scope_name="same_driver_same_stint_adjacent",
    scope_filter=same_stint_filter,
)
if reference_lap is not None:
    return reference_lap, match_details
```

Los ámbitos existentes quedan como fallback.

IMPORTANTE: el filtro usa `lap_scores["Stint"]` y `lap_scores["Compound"]`.
Ambas columnas pueden ser `NaN` para vueltas donde el parquet no tiene esos
datos. Si la vuelta objetivo no tiene `Stint` definido, el ámbito 0 se salta
automáticamente (porque `target_lap.get("Stint")` será `NaN` y no habrá match).
Hay que comprobar que `pd.isna(target_lap.get("Stint"))` no rompa la comparación
— en pandas, `NaN == NaN` es `False`, así que el filtro `lap_scores["Stint"] ==
NaN` devolverá `False` para todas las filas, y `same_stint_filter` dará 0
candidatos. Eso es correcto: si no hay stint, no se aplica este ámbito.

#### 1.6 `ordenar_candidatos_referencia` — distinto orden para el ámbito 0

**Archivo:** `src/train/inspect_anomalies.py:441`

La función actual tiene un solo criterio de ordenación. Para el ámbito
`same_driver_same_stint_adjacent`, el ranking debe priorizar vecindad:

```python
def ordenar_candidatos_referencia(
    candidates: pd.DataFrame,
    scope: str = "",
) -> pd.DataFrame:
    """Ordena candidatos con un ranking explicable y estable."""
    if scope == "same_driver_same_stint_adjacent":
        # Prioridad: vecindad temporal (abs diff, luego N-1 antes que N+1)
        candidates["_abs_lap_diff"] = candidates["lap_number_signed_diff"].abs()
        sort_columns = [
            "_abs_lap_diff",             # más cerca primero
            "lap_number_signed_diff",    # N-1 antes que N+1 (negativo primero)
            "mean_anomaly_score_rank",
            "lap_uid_rank",
        ]
        ascending = [True, True, True, True]
    else:
        sort_columns = [
            "same_compound",
            "same_fresh_tyre",
            "same_stint",
            "has_tyre_life_diff",
            "tyre_life_diff",
            "has_lap_number_diff",
            "lap_number_diff",
            "mean_anomaly_score_rank",
            "lap_uid_rank",
        ]
        ascending = [False, False, False, False, True, False, True, True, True]

    return candidates.sort_values(
        sort_columns, ascending=ascending, kind="mergesort"
    ).reset_index(drop=True)
```

Actualizar la llamada en `buscar_mejor_candidato_en_ambito` (línea 484) para
pasar `scope_name`:

```python
ranked_candidates = ordenar_candidatos_referencia(
    enriquecer_candidatos_referencia(target_lap, candidates),
    scope=scope_name,
)
```

#### 1.7 `buscar_mejor_candidato_en_ambito` — aceptar y propagar `scope_name`

**Archivo:** `src/train/inspect_anomalies.py:473`

La función ya recibe `scope_name` pero no la usa para el ranking. Añadir su uso
en la ordenación (punto 1.6).

#### 1.8 (movido al Bloque 2.1.2)

Los cambios del exportador React se documentan en el Bloque 2, porque
`src/dashboard/export_react_data.py` se mueve a `src/export/export_react.py` y
se elimina `src/dashboard/`. Aplicar todos los cambios de exportación sobre el
archivo ya movido.

#### 1.9 `reference_match_score` — añadir `lap_signed_diff`

**Archivo:** `src/train/inspect_anomalies.py:460`

Añadir al string de score (etiqueta coherente con el nombre de columna):

```python
parts = [
    ...
    f"lap_number_signed_diff={formatear_valor_score(reference_lap.get('lap_number_signed_diff', float('inf')))}",
    ...
]
```

#### 1.10 Tests unitarios

Crear `tests/test_inspect_anomalies_reference.py` con estos casos:

1. `test_prefiere_vuelta_vecina_mismo_stint` — target lap 33 stint 4 HARD,
   candidatas lap 32 (mismo stint, normal) y lap 13 (otro stint). Esperado: 32.
2. `test_descarta_compound_distinto` — target 30 HARD, lap 29 SOFT, lap 31
   HARD. Esperado: 31.
3. `test_descarta_severidad_no_normal` — target 20, vecina lap 19 con
   max_severity "high", lap 21 con max_severity "normal". Esperado: 21.
4. `test_fallback_si_no_hay_vecina` — target 5 stint 1, lap 4 y 6 no válidas.
   Esperado: ranking contextual por mismo piloto/GP/año.
5. `test_vecindad_N_menos_1_antes_que_N_mas_1` — target 33, candidatas 32
   (d=-1) y 34 (d=+1), ambas válidas. Esperado: 32 (mismo abs diff pero
   negativo primero).
6. `test_sin_stint_no_aplica_ambito_0` — target sin stint definido, candidatas
   con stint. Esperado: salta ámbito 0, usa fallback.

Nota: no se testea pit-in/pit-out porque esas vueltas no llegan a Phase 8
(`es_vuelta_limpia` las descarta en extracción).

### README

Actualizar `README.md` en la sección de Phase 8: describir los tres ámbitos de
búsqueda en orden de prioridad y documentar las nuevas columnas en
`inspected_anomalies_summary.csv`.

---

## Bloque 2: Exportación integrada en el pipeline y eliminación de `src/dashboard`

### Motivación

Actualmente:

- `src/dashboard/` contiene ~1500 líneas de Streamlit (`app.py`,
  `components.py`, `charts.py`, `selectors.py`, `styles.py`, `copy.py`) que ya
  no se usan porque el frontend React las reemplaza.
- `src/dashboard/export_react_data.py` se ejecuta como CLI separado, no desde
  `main.py`.
- `src/dashboard/data.py` (391 líneas) es un módulo de carga de datos
  compartido entre Streamlit y React. Sin Streamlit, puede moverse fuera de
  `src/dashboard/`.

### 2.1 Crear `src/export/` — nuevo paquete

```
src/export/
  __init__.py
  data.py          # Movido desde src/dashboard/data.py
  export_react.py  # Movido desde src/dashboard/export_react_data.py
```

#### 2.1.1 `src/export/data.py`

Copiar `src/dashboard/data.py` con estos cambios:

- Cambiar `from src.dashboard import data as st_data` → `from src.export import
  data as export_data` (solo en quienes lo importen, no en data.py mismo).
- Eliminar `cargar_telemetria_vuelta_referencia()` y
  `seleccionar_vuelta_por_defecto()` — son funciones solo usadas por Streamlit.
- El resto de funciones (`cargar_thresholds`, `cargar_anomaly_scores`,
  `cargar_anomaly_by_lap`, `cargar_model_metrics`, `cargar_model_metadata`,
  `cargar_shap_summary`, `cargar_shap_global`, `cargar_shap_local`,
  `calcular_kpis_globales`, `unir_telemetria_con_scores`,
  `normalizar_anomaly_scores`, `normalizar_anomaly_by_lap`) se mantienen.

#### 2.1.2 `src/export/export_react.py`

Copiar `src/dashboard/export_react_data.py` con estos cambios:

- Import: `from src.export import data as export_data` en vez de
  `from src.dashboard import data as st_data`.
- Sustituir `st_data.*` → `export_data.*`.
- Implementar los cambios del Bloque 1.8 (consumir
  `inspected_anomalies_summary.csv` en vez de recalcular referencia).
- Añadir exportación de los artefactos nuevos a `global_state.json` (ver 2.3).
- Eliminar `if __name__ == "__main__"` — la invocación será desde el pipeline.
- Renombrar función `export_react_data` → `ejecutar_export_react` para
  consistencia con el naming de fases.
- La función `ejecutar_export_react` tomará `top_n` de
  `config.anomaly.top_n` (actualmente 100) y `output_dir` de
  `config.paths.react_data_dir` (nuevo path, ver 2.2).
- **Consumir `inspected_anomalies_summary.csv` para referencias:** en vez de
  recalcular la vuelta de referencia con `get_reference_telemetry_for_react`,
  cargar `inspected_anomalies_summary.csv` (generado por Phase 8) y usar
  `lookup_reference_lap_uid` para obtener el `reference_lap_uid`. Eliminar
  `get_reference_telemetry_for_react` completa.

```python
inspected_path = config.paths.anomaly_dir / "inspected_anomalies_summary.csv"
inspected_summary = (
    pd.read_csv(inspected_path)
    if inspected_path.exists()
    else pd.DataFrame()
)

def lookup_reference_lap_uid(
    lap_uid: str, inspected_summary: pd.DataFrame
) -> str | None:
    if inspected_summary.empty:
        return None
    row = inspected_summary.loc[
        inspected_summary["LapUID"].astype(str) == str(lap_uid)
    ]
    if row.empty:
        return None
    ref = row.iloc[0].get("reference_lap_uid")
    return str(ref) if pd.notnull(ref) and str(ref) else None
```

Sustituir la llamada actual:

```python
# ANTES (ya no existe tras mover el archivo):
# telemetry_ref = get_reference_telemetry_for_react(lap_uid, anomaly_by_lap)

# DESPUES:
ref_lap_uid = lookup_reference_lap_uid(lap_uid, inspected_summary)
telemetry_ref = get_telemetry_for_react(ref_lap_uid) if ref_lap_uid else pd.DataFrame()
```

**Nota sobre cobertura:** si `top_n` del exportador supera
`config.anomaly.plots_top_laps` de Phase 8, algunas vueltas exportadas no
tendrán referencia. El frontend ya maneja `has_reference_lap = False`. Documentar
esta limitación en `docs/react_dashboard_data_export.md`.

#### 2.1.3 `src/export/__init__.py`

Vacío o con docstring.

### 2.2 Añadir `run_react_export` a `PipelineConfig` y nuevo path

**Archivo:** `src/config/config.py`

En `PathConfig`, añadir:

```python
react_data_dir: Path = field(default_factory=lambda: Path("frontend/public/data"))
```

En `PipelineConfig`, añadir:

```python
@dataclass
class PipelineConfig:
    ...
    run_react_export: bool = False
    ...
```

Por defecto `False` porque la exportación React solo es necesaria cuando se
quiere actualizar el frontend, no en cada ejecución del pipeline.

### 2.3 Ampliar `global_state.json` con artefactos nuevos

**Archivo:** `src/export/export_react.py` (función `ejecutar_export_react`)

Añadir a `global_state`:

```python
# Model selection info (construido de artefactos existentes)
optuna_params_path = config.paths.artifacts_dir / "optuna_best_params.json"
optuna_best_params = {}
if optuna_params_path.exists():
    with open(optuna_params_path, "r") as f:
        optuna_best_params = json.load(f)

# SHAP global
shap_global_list = []
shap_global_path = config.paths.explainability_dir / "shap_global.parquet"
if shap_global_path.exists():
    shap_global_df = pd.read_parquet(shap_global_path)
    shap_global_list = clean_dataframe_for_json(shap_global_df)

# Construir tabla de seleccion combinando model_results + optuna + cv_results
cv_results_path = config.paths.artifacts_dir / "cv_results.csv"
model_selection = construir_tabla_seleccion_frontend(
    metrics_df, cv_results_path, optuna_best_params
)

global_state = {
    ...
    "model_selection": model_selection,           # nuevo
    "optuna_best_params": optuna_best_params,     # nuevo
    "shap_global": shap_global_list,              # nuevo
    "selection_policy": metadata.get("best_model_metric", "unknown"),  # nuevo
}
```

Función auxiliar `construir_tabla_seleccion_frontend`:

```python
def construir_tabla_seleccion_frontend(
    metrics_df: pd.DataFrame,
    cv_results_path: Path,
    optuna_best_params: dict,
) -> list[dict]:
    """Combina model_results, cv_results y optuna para la tabla de seleccion."""
    rows = []
    if metrics_df.empty:
        return rows

    cv_rmse_mean = pd.Series(dtype=float)
    if cv_results_path.exists():
        cv_df = pd.read_csv(cv_results_path, index_col=0, header=[0, 1])
        if "RMSE" in cv_df.columns.levels[0] and "mean" in cv_df.columns.levels[1]:
            cv_rmse_mean = cv_df["RMSE"]["mean"]

    for _, row in metrics_df.iterrows():
        model_name = str(row["model"])
        test_rmse = float(row["RMSE"])
        entry = {"model": model_name, "RMSE_test": test_rmse}

        if model_name in optuna_best_params:
            opt = optuna_best_params[model_name]
            rmse_cv = opt.get("best_rmse_cv")
            entry["selection_rmse_cv"] = float(rmse_cv) if rmse_cv is not None else test_rmse
            entry["selection_source"] = "optuna_cv"
        elif model_name in cv_rmse_mean.index:
            rmse_cv = cv_rmse_mean.loc[model_name]
            entry["selection_rmse_cv"] = float(rmse_cv) if pd.notna(rmse_cv) else test_rmse
            entry["selection_source"] = "manual_cv"
        else:
            entry["selection_rmse_cv"] = test_rmse
            entry["selection_source"] = "RMSE_test"

        rows.append(entry)

    return sorted(rows, key=lambda r: r["selection_rmse_cv"])
```

### 2.4 Añadir fase a `main.py`

**Archivo:** `main.py`

Añadir al final de `run_pipeline()`, después de `run_inspect_anomaly_phase`:

```python
if config.pipeline.run_react_export:
    from src.export.export_react import ejecutar_export_react

    ejecutar_export_react()
```

El orden importa: la exportación React consume `inspected_anomalies_summary.csv`
(Phase 8) para las referencias de vuelta, y `shap_global.parquet` (Phase 7)
para explicabilidad global. Debe ejecutarse después de ambas fases.

### 2.5 Eliminar `src/dashboard/` y archivos asociados

Borrar el directorio completo y archivos huérfanos:

```bash
rm -rf src/dashboard/
rm -f app.py                        # entry point de Streamlit, ya no se usa
rm -f tests/test_dashboard_charts.py  # dependía de src/dashboard/charts.py
```

`app.py` es el entry point de Streamlit que importa `src.dashboard.*`. No se
migra, se elimina.

`test_dashboard_charts.py` depende de `src/dashboard/charts.py` (Plotly), que
se elimina. Sus tests no son migrables a `src/export/` porque `charts.py` es
código de visualización Streamlit, no de datos.

### 2.6 Actualizar referencias en el proyecto

- `docs/react_dashboard_data_export.md`: actualizar comandos de exportación a
  `uv run python main.py` (activando `run_react_export = True` en config).
- `frontend/README.md`: actualizar comando de exportación (actualmente
  referencia `python -m src.dashboard.export_react_data`).
- Cualquier otro test o script que importe de `src.dashboard` debe
  actualizarse a `src.export` o eliminarse si depende de componentes Streamlit.

---

## Bloque 3: Explicabilidad global en frontend React

### Diagnóstico

- Phase 7 (`explain_model.py`) ya genera `shap_global.parquet` con columnas:
  `feature`, `mean_abs_shap`, `mean_shap`, `model`, `sample_size`, `rank`.
- El frontend React muestra SHAP local por muestra (`ExplainabilityPanel.tsx`)
  pero no muestra importancia global de features.
- `global_state.json` actual no exporta `shap_global`.

### 3.1 Exportar `shap_global` → ya hecho en 2.3

El `global_state.json` incluirá `shap_global: ShapGlobalRow[]` con las columnas
mencionadas.

### 3.2 Añadir tipos TypeScript

**Archivo:** `frontend/src/data/types.ts`

```ts
export interface ShapGlobalRow {
  feature: string;
  mean_abs_shap: number;
  mean_shap: number;
  model: string;
  sample_size: number;
  rank: number;
}

export interface ModelSelectionRow {
  model: string;
  RMSE_test: number;
  selection_rmse_cv?: number;
  selection_source?: string;
}

export interface OptunaBestParams {
  [model: string]: Record<string, number | string | boolean>;
}
```

Ampliar `GlobalState`:

```ts
export interface GlobalState {
  // ... campos existentes ...
  model_selection?: ModelSelectionRow[];
  optuna_best_params?: OptunaBestParams;
  shap_global?: ShapGlobalRow[];
  selection_policy?: string | null;
}
```

### 3.3 Crear `GlobalExplainabilityPanel.tsx`

**Archivo:** `frontend/src/components/GlobalExplainabilityPanel.tsx`

Componente que renderiza un gráfico de barras horizontales con la importancia
global de features. Usar solo CSS (no librerías de charts) para mantener
coherencia con el estilo del resto de componentes.

```tsx
interface GlobalExplainabilityPanelProps {
  shapGlobal: ShapGlobalRow[];
}

export const GlobalExplainabilityPanel: React.FC<GlobalExplainabilityPanelProps> = ({
  shapGlobal,
}) => {
  if (!shapGlobal || shapGlobal.length === 0) {
    return (
      <div className="panel" style={{ padding: '12px var(--spacing-md)', textAlign: 'center' }}>
        <div style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '4px' }}>Global Explainability</div>
        <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
          SHAP global values not generated. Run Phase 7 (explainability).
        </div>
      </div>
    );
  }

  const top10 = shapGlobal.slice(0, 10);
  const maxAbs = Math.max(...top10.map(s => s.mean_abs_shap));

  return (
    <div className="panel" style={{ padding: 'var(--spacing-md)' }}>
      <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '12px' }}>
        Global Feature Importance (SHAP)
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
        {top10.map((s, idx) => {
          const width = maxAbs > 0 ? (s.mean_abs_shap / maxAbs) * 100 : 0;
          return (
            <div key={idx} style={{ display: 'flex', alignItems: 'center', fontSize: '11px' }}>
              <div style={{ width: '90px', textAlign: 'right', paddingRight: '10px', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {s.feature}
              </div>
              <div style={{ flex: 1, height: '14px', backgroundColor: 'var(--bg-surface)', borderRadius: '2px', overflow: 'hidden' }}>
                <div style={{ width: `${width}%`, height: '100%', backgroundColor: 'var(--series-predicted)', borderRadius: '2px', transition: 'width 0.3s ease' }} />
              </div>
              <div style={{ width: '55px', paddingLeft: '6px', color: 'var(--text-dim)', fontFamily: 'ui-monospace, monospace', textAlign: 'right' }}>
                {s.mean_abs_shap.toFixed(4)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
```

### 3.4 Añadir panel de selección de modelo a `ModelMetricsPanel`

**Archivo:** `frontend/src/components/ModelMetricsPanel.tsx`

Extender para que, debajo de la tabla de métricas, muestre:

1. Una mini-tabla "Model Selection" con `model`, `selection_rmse_cv`,
   `selection_source`, destacando el modelo activo.
2. Si `optuna_best_params` existe para el modelo activo, mostrar sus
   hiperparámetros (excluyendo `best_rmse_cv` que ya está en la tabla de
   selección).

```tsx
interface ModelMetricsPanelProps {
  globalState: GlobalState;
}
```

Añadir tras la tabla actual:

```tsx
{globalState.model_selection && globalState.model_selection.length > 0 && (
  <>
    <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginTop: '16px', marginBottom: '8px' }}>
      Model Selection
    </div>
    <table>...</table>
  </>
)}
```

### 3.5 Integrar en `App.tsx`

**Archivo:** `frontend/src/App.tsx`

Añadir `GlobalExplainabilityPanel` importado y renderizarlo en el sidebar
debajo de `ModelMetricsPanel` y encima de `ExplainabilityPanel`:

```tsx
import { GlobalExplainabilityPanel } from './components/GlobalExplainabilityPanel';
```

```tsx
<ModelMetricsPanel globalState={globalState!} />
<GlobalExplainabilityPanel shapGlobal={globalState?.shap_global || []} />
<ExplainabilityPanel shapLocal={activeLapDetail.selected_anomaly?.shap_local || []} />
```

### 3.6 Convención de nombres

- `ExplainabilityPanel`: SHAP local (por muestra). Se queda con ese nombre.
- `GlobalExplainabilityPanel`: SHAP global (importancia media por feature).

La distinción es clara: local = una muestra concreta, global = todas las
muestras del conjunto de train usado por SHAP.

---

## Verificación

### Tests

```bash
# Tests nuevos del Bloque 1
uv run python -m unittest tests/test_inspect_anomalies_reference.py

# Suite completa
uv run python -m unittest

# Formateo
uv run black src/train/inspect_anomalies.py src/export/ tests/
```

### Ejecución

Para regenerar artefactos con los cambios:

```bash
uv run python main.py
```

Para actualizar el frontend React, la exportación corre como fase del pipeline
(si `run_react_export = True`). Luego lanzar el dev server:

```bash
cd frontend && npm run dev
```

### Checklist de verificación manual

- [ ] `inspected_anomalies_summary.csv` contiene `reference_match_scope =
  "same_driver_same_stint_adjacent"` para vueltas donde existe vecina válida.
- [ ] `global_state.json` incluye `model_selection`, `optuna_best_params`,
  `shap_global`.
- [ ] Panel "Global Feature Importance" visible en el frontend.
- [ ] Panel "Model Selection" muestra fuente (`optuna_cv` / `manual_cv`) y
  destaca el modelo activo.
- [ ] La vuelta de referencia en el frontend coincide con la de
  `inspected_anomalies_summary.csv` (no se recalcula independientemente).
- [ ] `src/dashboard/` ya no existe.
- [ ] `main.py` incluye fase `run_react_export`.
