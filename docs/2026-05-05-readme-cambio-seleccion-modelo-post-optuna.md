# Cambio mínimo: seleccionar modelo con CV post-Optuna

## Objetivo

Cambiar la selección del modelo usado para anomalías.

Este plan no inicia ejecuciones del pipeline. El usuario relanza `uv run python main.py` cuando decida. Los cambios deben quedar preparados y verificados con tests unitarios antes de ejecutar fases costosas.

Ahora el pipeline elige `best_model_name` con el RMSE medio del `GroupKFold` manual. Ese CV compara modelos con parámetros base. Después Optuna ajusta algunos modelos, pero la selección final no usa directamente esos resultados tuneados.

El cambio buscado:

> Elegir el mejor modelo con una métrica de CV dentro de train, usando `best_rmse_cv` de Optuna para modelos optimizados y RMSE medio del CV manual para baselines no optimizados.

Así el test queda para evaluación final, no para decidir el modelo.

## Estado actual

En `src/train/train_baseline.py`, la selección actual está al final del entrenamiento:

```python
if config.train.run_cv and not cv_df.empty:
    cv_rmse_mean = cv_df.groupby("model")["RMSE"].mean()
    best_model_name = str(cv_rmse_mean.idxmin())
    best_model_metric = "RMSE_CV_mean"
    best_model_metric_value = float(cv_rmse_mean.min())
else:
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model_metric = "RMSE_test"
    best_model_metric_value = float(metrics_df.iloc[0]["RMSE"])
```

Problema:

- `cv_df` mide modelos con parámetros base.
- `best_params` contiene modelos tuneados por Optuna.
- El `best_model_name` puede ignorar que Optuna mejoró un modelo.

## Criterio nuevo

Construir una tabla de selección:

```text
model                            selection_rmse_cv      source
LinearRegression                 RMSE CV manual         manual_cv
DecisionTree                     RMSE CV manual         manual_cv
RandomForest                     best_rmse_cv Optuna    optuna_cv
HistGradientBoostingRegressor    best_rmse_cv Optuna    optuna_cv
XGBoost                          best_rmse_cv Optuna    optuna_cv
LightGBM                         best_rmse_cv Optuna    optuna_cv
```

Regla:

1. Si un modelo tiene `best_rmse_cv` en `best_params`, usar ese valor.
2. Si no tiene `best_rmse_cv`, usar el RMSE medio del CV manual.
3. Elegir el menor `selection_rmse_cv`.
4. Si no hay CV ni Optuna, mantener fallback por RMSE de test.

## Cambio mínimo de código

### 1. Añadir helper en `src/train/train_baseline.py`

Crear una función cerca de las constantes:

```python
MODEL_SELECTION_CSV_FILE = config.paths.artifacts_dir / "model_selection.csv"
```

```python
def construir_tabla_seleccion_modelo(
    cv_df: pd.DataFrame,
    best_params: dict[str, dict],
) -> pd.DataFrame:
    """Construye la métrica de selección del modelo sin usar test."""
    rows: list[dict[str, object]] = []

    cv_rmse_mean = pd.Series(dtype=float)
    if not cv_df.empty:
        cv_rmse_mean = cv_df.groupby("model")["RMSE"].mean()

    for model_name in DEFAULT_MODEL_NAMES:
        optuna_rmse = best_params.get(model_name, {}).get("best_rmse_cv")
        if optuna_rmse is not None:
            rows.append(
                {
                    "model": model_name,
                    "selection_rmse_cv": float(optuna_rmse),
                    "selection_source": "optuna_cv",
                }
            )
            continue

        if model_name in cv_rmse_mean.index:
            rows.append(
                {
                    "model": model_name,
                    "selection_rmse_cv": float(cv_rmse_mean.loc[model_name]),
                    "selection_source": "manual_cv",
                }
            )

    return pd.DataFrame(rows).sort_values("selection_rmse_cv").reset_index(drop=True)
```

### 2. Sustituir la selección actual

Cambiar el bloque final de selección por:

```python
selection_df = construir_tabla_seleccion_modelo(cv_df, best_params)

if not selection_df.empty:
    selection_df.to_csv(MODEL_SELECTION_CSV_FILE, index=False)
    best_row = selection_df.iloc[0]
    best_model_name = str(best_row["model"])
    best_model_metric = str(best_row["selection_source"])
    best_model_metric_value = float(best_row["selection_rmse_cv"])
else:
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_model_metric = "RMSE_test"
    best_model_metric_value = float(metrics_df.iloc[0]["RMSE"])
```

Esto mantiene el fallback actual si no hay CV.

### 3. Ampliar `model_metadata.json`

Añadir dos campos:

```python
"selection_artifact": str(MODEL_SELECTION_CSV_FILE.relative_to(config.paths.project_root))
    if not selection_df.empty
    else None,
"selection_policy": "optuna_cv_when_available_else_manual_cv",
```

El metadata debería dejar claro:

- qué modelo ganó;
- con qué métrica ganó;
- si salió de Optuna o del CV manual;
- qué CSV permite auditar la selección.

### 4. Añadir test unitario

Crear o ampliar un test en `tests/`, por ejemplo `tests/test_train_model_selection.py`.

Casos mínimos:

```python
import unittest

import pandas as pd

from src.train.train_baseline import construir_tabla_seleccion_modelo


class TestModelSelection(unittest.TestCase):
    def test_prefiere_optuna_cv_si_existe(self):
        cv_df = pd.DataFrame(
            [
                {"model": "LinearRegression", "RMSE": 3.0},
                {"model": "LightGBM", "RMSE": 2.1},
            ]
        )
        best_params = {
            "LightGBM": {
                "n_estimators": 212,
                "best_rmse_cv": 1.61,
            }
        }

        result = construir_tabla_seleccion_modelo(cv_df, best_params)

        self.assertEqual(result.iloc[0]["model"], "LightGBM")
        self.assertEqual(result.iloc[0]["selection_source"], "optuna_cv")
        self.assertAlmostEqual(result.iloc[0]["selection_rmse_cv"], 1.61)

    def test_usa_cv_manual_para_modelos_sin_optuna(self):
        cv_df = pd.DataFrame(
            [
                {"model": "LinearRegression", "RMSE": 3.0},
                {"model": "LinearRegression", "RMSE": 2.8},
                {"model": "DecisionTree", "RMSE": 2.5},
                {"model": "DecisionTree", "RMSE": 2.7},
            ]
        )
        best_params = {}

        result = construir_tabla_seleccion_modelo(cv_df, best_params)

        self.assertEqual(result.iloc[0]["model"], "DecisionTree")
        self.assertEqual(result.iloc[0]["selection_source"], "manual_cv")
        self.assertAlmostEqual(result.iloc[0]["selection_rmse_cv"], 2.6)


if __name__ == "__main__":
    unittest.main()
```

### 5. Actualizar README principal

En `README.md`, cambiar la descripción actual:

```text
selecciona el mejor modelo por RMSE medio de GroupKFold
```

por:

```text
selecciona el mejor modelo por RMSE de CV dentro de train: usa `best_rmse_cv`
de Optuna para modelos optimizados y RMSE medio de GroupKFold manual para
baselines sin Optuna.
```

### 6. Añadir apartado en el frontend React

Objetivo del frontend React (`frontend/`):

> Mostrar de forma visible cómo se eligió el modelo activo y con qué hiperparámetros se entrenó.

Esto hace la demo más realista porque el dashboard no solo enseña métricas de test; también enseña la trazabilidad de selección:

- RMSE de CV manual para baselines;
- RMSE de CV de Optuna para modelos optimizados;
- fuente de selección (`manual_cv`, `optuna_cv` o fallback `RMSE_test`);
- hiperparámetros elegidos por Optuna;
- modelo activo usado para anomalías.

#### Flujo real de datos

El frontend React no lee directamente `data/artifacts/`. Consume JSONs estáticos desde:

```text
frontend/public/data/
```

Por tanto, el cambio no debe hacerse en `app.py` ni en `src/dashboard/components.py`. Hay que tocar:

```text
src/dashboard/export_react_data.py
frontend/src/data/types.ts
frontend/src/components/ModelMetricsPanel.tsx
```

Opcional si se prefiere separar UI:

```text
frontend/src/components/ModelSelectionPanel.tsx
frontend/src/App.tsx
```

#### Artefactos Python que debe exportar

```text
data/artifacts/model_selection.csv
data/artifacts/cv_results.csv
data/artifacts/optuna_best_params.json
data/artifacts/models/model_metadata.json
data/artifacts/model_results.csv
```

#### Cambios mínimos en `src/dashboard/export_react_data.py`

Añadir carga de artefactos cerca de donde ya carga métricas y metadata:

```python
model_selection_path = config.paths.artifacts_dir / "model_selection.csv"
optuna_params_path = config.paths.artifacts_dir / "optuna_best_params.json"

model_selection_df = (
    pd.read_csv(model_selection_path)
    if model_selection_path.exists()
    else pd.DataFrame()
)

if optuna_params_path.exists():
    with open(optuna_params_path, "r", encoding="utf-8") as file:
        optuna_best_params = json.load(file)
else:
    optuna_best_params = {}
```

Después, añadir estos campos a `global_state`:

```python
"model_selection": clean_dataframe_for_json(model_selection_df)
    if not model_selection_df.empty
    else [],
"optuna_best_params": optuna_best_params,
"selection_policy": metadata.get("selection_policy"),
"selection_metric": metadata.get("best_model_metric"),
"selection_metric_value": metadata.get("best_model_metric_value"),
```

También conviene ampliar `docs/react_dashboard_data_export.md` para documentar que `global_state.json` incluye selección de modelo e hiperparámetros.

#### Cambios mínimos en `frontend/src/data/types.ts`

Añadir tipos:

```ts
export interface ModelSelectionRow {
  model: string;
  selection_rmse_cv: number;
  selection_source: 'optuna_cv' | 'manual_cv' | 'RMSE_test' | string;
}

export interface OptunaBestParams {
  [model: string]: Record<string, number | string | boolean>;
}
```

Añadir campos a `GlobalState`:

```ts
model_selection?: ModelSelectionRow[];
optuna_best_params?: OptunaBestParams;
selection_policy?: string | null;
selection_metric?: string | null;
selection_metric_value?: number | null;
```

#### Cambios mínimos en `frontend/src/components/ModelMetricsPanel.tsx`

Como ya existe `ModelMetricsPanel`, el cambio mínimo es ampliar ese componente en vez de crear una pantalla nueva.

Añadir debajo de la tabla de métricas:

- una tabla `Model selection` usando `globalState.model_selection`;
- una marca visual para `globalState.active_model`;
- un bloque de hiperparámetros del modelo activo usando `globalState.optuna_best_params[active_model]`;
- no mostrar `best_rmse_cv` como hiperparámetro de entrenamiento, sino como métrica de CV.

Estructura esperada en UI:

```text
Model Performance
tabla actual de test: RMSE / MAE / R2

Model Selection
model | selection_rmse_cv | source | active

Active Optuna Hyperparameters
n_estimators: ...
learning_rate: ...
num_leaves: ...
min_child_samples: ...
best_rmse_cv: ...   (mostrarlo separado como "Optuna CV RMSE")
```

Si `model_selection` no existe todavía:

```text
Model selection artifact not available.
Run the post-Optuna selection step and export React data again.
```

No debe romper la demo si falta el artefacto.

#### Texto que debe poder defenderse

El panel debe permitir decir:

> El dashboard enseña el modelo activo, la métrica con la que se seleccionó y los hiperparámetros que Optuna encontró. Así la demo no se limita a mostrar resultados finales; también muestra cómo se tomó la decisión.

#### Comando de exportación

Cuando el usuario quiera actualizar el frontend después de regenerar artefactos:

```bash
uv run python -m src.dashboard.export_react_data
```

Después, el frontend lee los JSON desde:

```text
frontend/public/data/global_state.json
frontend/public/data/laps_index.json
frontend/public/data/laps/
```

## Qué hacer si los modelos ya están entrenados

Si ya existen los `.joblib` entrenados con parámetros de Optuna, no hace falta repetir Optuna para cambiar la política de selección.

Opciones para cuando el usuario decida relanzar o recalcular artefactos:

1. Cambiar el código y relanzar la fase de entrenamiento si el coste es aceptable.
2. Hacer un script pequeño que lea `cv_results.csv`, `optuna_best_params.json` y actualice `model_metadata.json`.

Para el TFG, la opción 1 queda más limpia si hay tiempo, porque deja los artefactos generados por el pipeline normal. El agente no debe iniciar esa ejecución salvo petición explícita del usuario.

Si no hay tiempo, la opción 2 sirve para corregir solo:

- `model_metadata.json`;
- `thresholds.json`;
- artefactos de anomalías si cambió el modelo elegido.

Si cambia `best_model_name`, hay que regenerar anomalías, porque los scores dependen del modelo.

## Limpieza de código muerto asociada

Cuando la selección post-Optuna esté integrada y validada, hacer una pasada pequeña de limpieza para que no queden dos caminos de decisión o scoring contradictorios.

Cambios candidatos:

- Eliminar o desactivar definitivamente `train.run_anomaly_detection` como subfase automática de entrenamiento.
- Mantener solo `pipeline.run_anomaly_detection_phase` para regenerar anomalías desde artefactos guardados.
- Dejar `_ejecutar_deteccion_anomalias(...)` como helper interno reutilizable, no como fase pública.
- Revisar comentarios de `TrainConfig` que todavía digan que la detección de anomalías es subfase del entrenamiento.
- Asegurar que `model_metadata.json`, `model_selection.csv`, `thresholds.json` y los artefactos SHAP apuntan al mismo `best_model_name`.

La limpieza debe hacerse después de tener una iteración completa generada. Para la demo inmediata, mantener compatibilidad reduce riesgo.

## Deuda técnica: schemas Parquet por lotes

Durante la regeneración de anomalías apareció un fallo de schema:

```text
SampleInLap: int16 vs SampleInLap: int8
```

La causa no es que LightGBM falle ni que falte el target. La causa es que el pipeline escribe algunos artefactos Parquet por lotes y `normalizar_tabla()` hace downcast por bloque. Si un primer lote tiene valores pequeños, `SampleInLap` puede quedar como `int8`; si un lote posterior necesita más rango, queda como `int16`. `ParquetWriter` crea el schema con el primer bloque y luego rechaza bloques con dtypes distintos.

Arreglo mínimo aplicado en anomalías:

- fijar dtypes estables antes de escribir `anomaly_scores.parquet`;
- en particular, estabilizar `Year`, `LapNumber`, `SampleInLap`, scores, booleanos y strings.

Para después de la demo, revisar si el mismo patrón puede aparecer en otros artefactos incrementales:

- `src/data/parquet_io.py`;
- `src/data/build_final_dataset.py`;
- cualquier escritura por bloques que use `_EscritorParquetPorBloques`.

La mejora limpia sería permitir que el writer reciba un schema explícito o una función de normalización de dtypes por artefacto. Así `build_final_dataset` y anomalías no dependerían del dtype que salga casualmente en el primer lote.

## Corrección metodológica: borde inicial de vuelta

Tras regenerar anomalías con LightGBM, las mayores anomalías por score máximo estaban dominadas por:

```text
SampleInLap = 0
```

Esto indica un efecto de borde temporal al inicio de vuelta. Como el target es `y_delta_d_1s`, la primera muestra de cada vuelta es menos estable para ranking visual y puede dominar SHAP e inspección aunque no sea la anomalía más interesante.

Decisión aplicada:

- `anomaly_scores.parquet` mantiene todas las muestras puntuadas;
- `top_anomalous_samples.parquet`, `anomaly_by_lap.parquet`, `anomaly_by_driver.parquet` y `anomaly_by_gp.parquet` usan solo muestras reportables;
- las muestras reportables empiezan en:

```python
anomaly.report_min_sample_in_lap = 10
```

Así se conserva trazabilidad completa del scoring, pero la demo, SHAP local y visual inspection no quedan sesgados por el primer instante de cada vuelta.

## Mejora de la vuelta de referencia (Phase 8) y simetría con SHAP (Phase 7)

### Diagnóstico

Inspeccionando vueltas exportadas al frontend React (por ejemplo `2023_Netherlands_RUS_lap_33` y `2023_Abu_Dhabi_OCO_lap_57`) se ve que la referencia escogida es de mala calidad para comparación visual:

- Para `RUS Netherlands lap 33` se eligió `lap 13`. Es la única vuelta marcada como `normal` dentro de `anomaly_by_lap.parquet` para ese piloto/año/GP, pero está veinte vueltas atrás, en otro stint y con otro estado de neumático. No sirve como base de comparación cinemática.
- Para `OCO Abu Dhabi lap 57` se eligió `lap 49`, ocho vueltas antes.

La causa son dos cosas distintas:

1. `src/dashboard/export_react_data.py:get_reference_telemetry_for_react` reimplementa una versión pobre de la búsqueda de referencia: filtra solo `same_driver_same_year_gp`, ignora compuesto, fresh tyre, stint y `tyre_life`, y solo mira dentro de `anomaly_by_lap.parquet`. Las vueltas limpias del piloto en ese GP, que son las mejores candidatas, quedan fuera del conjunto desde el principio.
2. El criterio actual de `inspect_anomalies.buscar_vuelta_referencia` rankea por compatibilidad de neumático y `tyre_life`, pero no prioriza la cercanía temporal en número de vuelta dentro del stint. Eso hace que pueda elegir una vuelta lejana aunque haya una vecina inmediata mejor.

Además, validando la anomalía real de `RUS Netherlands lap 33` se confirmó que el cluster de muestras 49-54 viene de saltos en la columna `Distance` que rompen la cinemática (`Distance[t+1] - Distance[t]` no es coherente con `Speed`). Sin una referencia adyacente y limpia es imposible juzgar si el cluster es un evento de pilotaje o un artefacto del canal `Distance` al remuestrear a 1 Hz.

### Criterio nuevo: vecindad temporal con saneo de stint

> Para una vuelta anómala `lap N` de un piloto en un GP, preferir como referencia la vuelta vecina más cercana del mismo piloto, mismo año, mismo GP, mismo `Stint` y mismo `Compound`, que no sea pit-in ni pit-out, y que sea reportable como vuelta limpia.

Orden de búsqueda dentro del mismo `(Driver, Year, GP, Stint)`:

```text
1. lap N-1
2. lap N+1
3. lap N-2
4. lap N+2
5. ...
```

Filtros que descartan candidatas:

- `PitInTime` no nulo en la candidata.
- `PitOutTime` no nulo en la candidata.
- `Compound` distinto del de la vuelta anómala.
- `FreshTyre` distinto si la vuelta anómala lo tiene definido.
- Severidad de la candidata no `normal` en `anomaly_by_lap`.

Si dentro del stint no queda ninguna candidata, ampliar a:

```text
mismo (Driver, Year, GP), mismo Compound, severidad normal, ranking actual por (tyre_life_diff, lap_number_diff, mean_anomaly_score)
```

Y solo como último recurso, mantener el ranking contextual actual sin restricción de stint.

### Dónde implementarlo

El cambio se hace en el **flujo del pipeline**, no en el exportador React. El sitio correcto es Phase 8:

```text
src/train/inspect_anomalies.py
```

Funciones a tocar:

- `buscar_vuelta_referencia(target_lap, lap_scores)`: añadir un primer ámbito `same_driver_same_stint_adjacent` antes de los ámbitos existentes.
- `enriquecer_candidatos_referencia`: añadir columna `lap_number_signed_diff = candidate_lap - target_lap` para poder ordenar por vecindad real.
- Garantizar que `lap_scores` recibida por la función trae las columnas `Compound`, `FreshTyre`, `Stint`, `TyreLife`, `PitInTime`, `PitOutTime` y `max_severity`. Si no las trae, enriquecerlas con un join contra `final_dataset.parquet` (un único `LapUID` por fila) antes de entrar al ranking.

Resultado en el artefacto `inspected_anomalies_summary.csv`:

- `reference_match_scope` toma valores `same_driver_same_stint_adjacent`, `same_driver_same_year_gp`, `same_driver_same_gp`, `not_found`.
- `reference_match_score` añade `lap_signed_diff=-1` o `+1` cuando la vecindad temporal es la que decide el match.

### Consumo en el dashboard React

Una vez Phase 8 escribe `inspected_anomalies_summary.csv` con la referencia correcta, el exportador React debe **consumir ese CSV en lugar de recalcular**. Cambios en `src/dashboard/export_react_data.py`:

```python
inspected_summary_path = (
    config.paths.anomaly_dir / "inspected_anomalies_summary.csv"
)
inspected_summary = (
    pd.read_csv(inspected_summary_path)
    if inspected_summary_path.exists()
    else pd.DataFrame()
)

def lookup_reference_lap_uid(lap_uid: str) -> str | None:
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

`get_reference_telemetry_for_react` queda reducido a:

1. Si `lookup_reference_lap_uid(lap_uid)` devuelve algo, cargar telemetría de ese `LapUID` con `get_telemetry_for_react`.
2. Si no, devolver `pd.DataFrame()` y dejar `has_reference_lap = False` en el JSON.

No debe haber lógica de ranking en el exportador. Toda la lógica vive en Phase 8.

Si el top-N exportado supera el `plots_top_laps` que inspecciona Phase 8, hay dos opciones:

- Subir `config.anomaly.plots_top_laps` para cubrir el top-N que demanda el exportador.
- Aceptar que las vueltas no inspeccionadas no tendrán referencia en el frontend, mostrando estado degradado.

Documentar la decisión en `docs/react_dashboard_data_export.md`.

### Simetría con SHAP (Phase 7)

El mismo principio aplica a SHAP. SHAP local se calcula en Phase 7 sobre las muestras seleccionadas como anómalas reportables y se persiste en `data/artifacts/explainability/shap_local.parquet`. El exportador React **ya consume** ese artefacto vía `st_data.cargar_shap_local(lap_uid, int(top_sample))`, sin recomputar. Esa simetría es la que se quiere replicar para la vuelta de referencia.

Lo que hay que asegurar para que SHAP siga siendo coherente con el nuevo criterio:

- SHAP local sigue siendo de la muestra anómala, no de la referencia. No requiere cambios.
- Si en el futuro se quiere comparar SHAP de la muestra anómala con SHAP de la muestra equivalente en la vuelta de referencia, esa comparación se calcula también en Phase 7 y se persiste como artefacto. **No debe calcularse en el exportador ni en el frontend**.
- Si el conjunto de muestras explicadas por SHAP cambia porque cambia el ranking de top-N (por borde inicial, por nuevo criterio de severidad o por filtros adyacentes), Phase 7 debe regenerarse antes que Phase 8. El orden actual del pipeline ya lo respeta.

### Tests

Añadir un test unitario en `tests/test_inspect_anomalies_reference.py` con casos mínimos:

```python
def test_prefiere_vuelta_vecina_misma_stint(self):
    # target lap 33, stint 4, compound HARD, severidad high
    # candidatas: lap 32 stint 4 HARD severidad normal
    #             lap 13 stint 2 HARD severidad normal
    # esperado: lap 32 (vecina, mismo stint)
    ...

def test_descarta_pit_in_y_pit_out(self):
    # target lap 20, lap 19 con PitInTime no nulo, lap 21 valida
    # esperado: lap 21
    ...

def test_descarta_compound_distinto(self):
    # target lap 30 HARD, lap 29 SOFT, lap 31 HARD
    # esperado: lap 31
    ...

def test_fallback_a_ranking_contextual_si_no_hay_vecina(self):
    # target lap 5 stint 1 HARD, no existe lap 4 ni lap 6 validas
    # esperado: ranking actual por mismo piloto/GP/año
    ...
```

Y un test en `tests/test_export_react_reference.py` que verifique que el exportador respeta `inspected_anomalies_summary.csv` cuando existe y no inventa una referencia propia.

### README

Tras integrar el cambio, actualizar `README.md` en la sección de Phase 8 para describir el nuevo orden de búsqueda de referencia y mencionar las columnas adicionales en `inspected_anomalies_summary.csv`. La descripción de Phase 7 no necesita cambios; basta dejar explícito que SHAP local y la referencia de comparación visual son artefactos persistidos por el pipeline y consumidos por el frontend sin recálculo.

### Frase para defensa

> La vuelta de referencia se elige en el flujo, en Phase 8, priorizando la vecina inmediata del mismo stint y mismo compuesto, descartando vueltas de entrada y salida de boxes y vueltas que ya tienen anomalías. El dashboard solo lee esa decisión desde `inspected_anomalies_summary.csv`. Igual que SHAP local: el cálculo vive en Phase 7 y el frontend lo consume sin recomputar.

## Verificación mínima

Ejecutar:

```bash
uv run python -m unittest tests/test_train_model_selection.py
uv run python -m unittest
```

Si no se relanza todo el entrenamiento, comprobar a mano:

```text
data/artifacts/optuna_best_params.json
data/artifacts/cv_results.csv
data/artifacts/models/model_metadata.json
data/artifacts/model_selection.csv
```

La selección debe cumplir:

```text
model_metadata.best_model_name == primera fila de model_selection.csv
model_metadata.best_model_metric in ["optuna_cv", "manual_cv", "RMSE_test"]
```

Para el frontend React, comprobar:

```text
El panel de selección aparece aunque falte model_selection.csv.
Cuando model_selection.csv existe, la primera fila coincide con model_metadata.best_model_name.
Si el modelo activo tiene Optuna, se muestran sus hiperparámetros sin incluir best_rmse_cv como parámetro del modelo.
```

## Frase para defensa

> La selección del modelo se hace dentro de train. Para modelos optimizados uso el RMSE medio de CV obtenido por Optuna; para baselines no optimizados uso el RMSE medio del GroupKFold manual. El test queda reservado para reportar rendimiento final y no para decidir el modelo.

## Cuántos folds hace Optuna

Optuna usa:

```python
config.train.cv_n_splits = 5
```

Por tanto, cada trial se evalúa con 5 folds.

Con la configuración actual:

```python
optuna.n_trials = 8
```

Cada modelo optimizado ejecuta:

```text
8 trials x 5 folds = 40 entrenamientos
```

Como `optuna.models` tiene 4 modelos:

```text
4 modelos x 8 trials x 5 folds = 160 entrenamientos
```

Los modelos son:

```text
RandomForest
HistGradientBoostingRegressor
XGBoost
LightGBM
```
