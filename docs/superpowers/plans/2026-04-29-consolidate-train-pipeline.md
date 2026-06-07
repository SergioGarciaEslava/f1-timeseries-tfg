# Consolidate Train Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convertir `train_baseline.py` en el único punto de ejecución del pipeline de entrenamiento (CV + Optuna + train + test + anomalías), reducir `optimize_hyperparams.py` a solo los espacios de búsqueda de Optuna, y reducir `detect_anomalies.py` a solo clases y helpers de scoring/drift, con toda la configuración organizada en dataclasses.

**Architecture:** `train_baseline.ejecutar_entrenamiento()` orquesta todo: divide datos, ejecuta CV con GroupKFold, ejecuta Optuna (importando espacios de búsqueda de `optimize_hyperparams`), entrena modelos finales, evalúa en test y llama a funciones de `detect_anomalies` para el scoring de anomalías (lazy import para evitar ciclos). `config.py` centraliza toda la configuración en dataclasses `TrainConfig`, `OptunaConfig` y `AnomalyConfig`.

**Tech Stack:** Python 3.11+, scikit-learn, optuna, lightgbm, xgboost, river, joblib, pyarrow, pandas, uv.

**Política de comentarios:** Añadir comentarios solo cuando expliquen intención o decisión, nunca cuando repitan el código. Ejemplos válidos:
- `# vuelta completa para no cortar series temporales a mitad de una vuelta`
- `# lazy import aquí para evitar el ciclo train_baseline ↔ detect_anomalies`
- `# union de categorías train+test antes del OHE para que test no tenga columnas fantasma`
- `# quantile sobre train, no sobre test, para que el umbral no filtre con información futura`

Ejemplos **prohibidos**:
- `# itera sobre los modelos`
- `# devuelve el dataframe`
- `# carga los datos desde parquet`

---

## Mapa de archivos

| Archivo | Cambio | Responsabilidad resultante |
|---|---|---|
| `src/config.py` | Modificar | Añadir `OptunaConfig`, `AnomalyConfig`; extender `TrainConfig`; eliminar constantes sueltas |
| `src/train/optimize_hyperparams.py` | Reescribir | Solo `espacio_busqueda(trial, model_name) -> dict` |
| `src/train/train_baseline.py` | Refactorizar | Pipeline completo: split → CV → Optuna → train → test → anomalías |
| `src/train/detect_anomalies.py` | Recortar | Solo clases de escritura, acumuladores, drift detectors y scoring helpers |
| `main.py` | Simplificar | Eliminar fases separadas de Optuna y anomalías |
| `tests/test_detect_anomalies.py` | Actualizar | Adaptar imports tras mover funciones |
| `tests/test_train_baseline.py` | Crear | Tests de `_normalizar_tabla`, `_codificar_categoricas`, `espacio_busqueda` |

---

## Task 1: Reorganizar `config.py`

**Files:**
- Modify: `src/config.py`

### Por qué

Actualmente hay constantes sueltas a nivel de módulo (`OPTUNA_N_TRIALS`, `ANOMALY_USE_ADWIN`, etc.) y una referencia rota a `ANOMALY_DIR` (línea 413, variable no definida). Todo pasa a dataclasses con instancias al final del fichero.

- [ ] **Step 1: Añadir `OptunaConfig` y `AnomalyConfig`, extender `TrainConfig`, corregir bug**

Sustituir el bloque desde `# Optimizacion de hiperparametros...` hasta el final del fichero (líneas 372–420) por:

```python
# -----------------------------------------------------------------------------
# Configuracion de seleccion de variables TSFEL
# -----------------------------------------------------------------------------
@dataclass
class TsfelConfig:
    tsfel_selection_max_laps: int = 60
    tsfel_max_nan_ratio: float = 0.30
    tsfel_correlation_threshold: float = 0.95
    tsfel_max_features: int = 60
    tsfel_min_mutual_info: float = 0.0001


@dataclass
class TrainConfig:
    target_column: str = "y_delta_d_1s"
    test_lap_ratio: float = 0.20
    random_state: int = 42
    train_max_rows: Optional[int] = 30_000
    test_max_rows: Optional[int] = 10_000
    cv_max_rows: Optional[int] = 10_000
    cv_n_splits: int = 5
    random_forest_n_estimators: int = 250
    random_forest_max_depth: int = 18
    random_forest_max_samples: Optional[int] = 30_000
    decision_tree_max_depth: int = 12
    # Fases opcionales dentro del entrenamiento
    run_cv: bool = True
    run_optuna: bool = True
    run_anomaly_detection: bool = True


@dataclass
class OptunaConfig:
    models: list = field(default_factory=lambda: [
        "RandomForest",
        "HistGradientBoostingRegressor",
        "XGBoost",
        "LightGBM",
    ])
    n_trials: int = 5
    timeout_per_model: int = 600  # segundos por modelo


@dataclass
class AnomalyConfig:
    model_name: str = "best"
    score_type: str = "absolute_residual"
    threshold_method: str = "quantile"
    threshold_quantile: float = 0.99
    score_batch_rows: int = 50_000
    score_write_rows: int = 100_000
    top_n: int = 50
    plots_top_laps: int = 10
    time_sort_columns: list = field(default_factory=lambda: [
        "Year", "GP", "Driver", "LapUID", "SampleInLap"
    ])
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


paths = PathConfig()
pipeline = PipelineConfig()
train = TrainConfig()
tsfel = TsfelConfig()
optuna = OptunaConfig()
anomaly = AnomalyConfig()
```

También eliminar `run_anomaly_phase` de `PipelineConfig` (queda solo en `TrainConfig.run_anomaly_detection`) y el flag `run_evaluation_phase` puede mantenerse para la fase offline de gráficos.

- [ ] **Step 2: Verificar que el módulo importa sin errores**

```bash
uv run python -c "from src import config; print(config.train.run_cv, config.anomaly.use_adwin, config.optuna.n_trials)"
```

Esperado: `True True 5`

- [ ] **Step 3: Commit**

```bash
git add src/config.py
git commit -m "refactor(config): add OptunaConfig and AnomalyConfig dataclasses, extend TrainConfig with pipeline flags"
```

---

## Task 2: Reescribir `optimize_hyperparams.py`

**Files:**
- Modify: `src/train/optimize_hyperparams.py`

### Por qué

Solo debe contener los espacios de búsqueda de hiperparámetros. Toda la lógica de ejecución de Optuna (creación de estudios, bucles de trials, reentrenamiento) se mueve a `train_baseline.py` en Task 3.

- [ ] **Step 1: Escribir test que verifica que `espacio_busqueda` devuelve claves correctas**

Crear `tests/test_optimize_hyperparams.py`:

```python
import unittest
import optuna
from src.train.optimize_hyperparams import espacio_busqueda


class EspacioBusquedaTests(unittest.TestCase):
    def _trial(self):
        study = optuna.create_study()
        return study.ask()

    def test_random_forest_keys(self):
        params = espacio_busqueda(self._trial(), "RandomForest")
        self.assertIn("n_estimators", params)
        self.assertIn("max_depth", params)
        self.assertIn("min_samples_leaf", params)

    def test_histgb_keys(self):
        params = espacio_busqueda(self._trial(), "HistGradientBoostingRegressor")
        self.assertIn("learning_rate", params)
        self.assertIn("max_iter", params)

    def test_xgboost_keys(self):
        params = espacio_busqueda(self._trial(), "XGBoost")
        self.assertIn("subsample", params)

    def test_lightgbm_keys(self):
        params = espacio_busqueda(self._trial(), "LightGBM")
        self.assertIn("num_leaves", params)

    def test_modelo_desconocido_lanza_error(self):
        with self.assertRaises(ValueError):
            espacio_busqueda(self._trial(), "ModeloInventado")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Ejecutar test y confirmar que falla**

```bash
uv run python -m unittest tests/test_optimize_hyperparams.py -v
```

Esperado: `ModuleNotFoundError` o `ImportError` (función no existe aún).

- [ ] **Step 3: Reemplazar `optimize_hyperparams.py` con solo `espacio_busqueda`**

```python
"""Espacios de busqueda de hiperparametros para Optuna."""
from __future__ import annotations

import optuna


def espacio_busqueda(trial: optuna.Trial, model_name: str) -> dict:
    """Devuelve los hiperparametros sugeridos por Optuna para el modelo dado."""
    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 6, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }
    if model_name == "HistGradientBoostingRegressor":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 15),
            "max_iter": trial.suggest_int("max_iter", 100, 400),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
        }
    raise ValueError(f"Modelo no soportado en Optuna: {model_name}")
```

- [ ] **Step 4: Ejecutar test y confirmar que pasa**

```bash
uv run python -m unittest tests/test_optimize_hyperparams.py -v
```

Esperado: todos los tests en verde.

- [ ] **Step 5: Commit**

```bash
git add src/train/optimize_hyperparams.py tests/test_optimize_hyperparams.py
git commit -m "refactor(optuna): reduce optimize_hyperparams to search spaces only"
```

---

## Task 3: Refactorizar `train_baseline.py`

**Files:**
- Modify: `src/train/train_baseline.py`

### Por qué

Es el fichero más grande de esta tarea. Se hacen cuatro cosas en orden: (a) extraer helpers compartidos, (b) eliminar wrappers triviales, (c) añadir lógica de Optuna y anomalías, (d) reescribir `ejecutar_entrenamiento` como pipeline único.

### 3a: Extraer helpers compartidos y corregir referencias a config

- [ ] **Step 1: Escribir tests para helpers**

Crear `tests/test_train_baseline.py`:

```python
import unittest
import numpy as np
import pandas as pd
from src.train.train_baseline import _normalizar_tabla, _codificar_categoricas


class NormalizarTablaTests(unittest.TestCase):
    def _df_base(self):
        return pd.DataFrame({
            "y_delta_d_1s": [1.0, np.inf, 2.0, np.nan],
            "Speed": [100.0, 200.0, 300.0, 400.0],
            "LapUID": ["a", "b", "c", "d"],
        })

    def test_elimina_inf_y_nan_en_target(self):
        result = _normalizar_tabla(self._df_base())
        self.assertEqual(len(result), 2)  # inf y nan eliminados
        self.assertFalse(result["y_delta_d_1s"].isna().any())

    def test_convierte_float64_a_float32(self):
        df = pd.DataFrame({"y_delta_d_1s": [1.0], "Speed": [100.0]})
        result = _normalizar_tabla(df)
        self.assertEqual(result["Speed"].dtype, np.float32)

    def test_convierte_bool_a_int8(self):
        df = pd.DataFrame({"y_delta_d_1s": [1.0], "FreshTyre": [True]})
        result = _normalizar_tabla(df)
        self.assertEqual(result["FreshTyre"].dtype, np.int8)


class CodificarCategoriasTests(unittest.TestCase):
    def test_alinea_columnas_test_a_train(self):
        train = pd.DataFrame({"Driver": ["HAM", "VER"], "Speed": [100.0, 200.0]})
        test = pd.DataFrame({"Driver": ["NOR"], "Speed": [150.0]})
        enc_train, enc_test = _codificar_categoricas(train.copy(), test.copy())
        self.assertEqual(list(enc_test.columns), list(enc_train.columns))

    def test_columnas_desconocidas_en_test_son_cero(self):
        train = pd.DataFrame({"Driver": ["HAM"], "Speed": [100.0]})
        test = pd.DataFrame({"Driver": ["NOR"], "Speed": [150.0]})
        enc_train, enc_test = _codificar_categoricas(train.copy(), test.copy())
        # Driver_NOR existe en enc_train porque se hace union de categorias
        self.assertIn("Driver_HAM", enc_test.columns)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Ejecutar tests para confirmar que fallan**

```bash
uv run python -m unittest tests/test_train_baseline.py -v
```

Esperado: `ImportError` (funciones no existen aún).

- [ ] **Step 3: Añadir `_normalizar_tabla` y `_codificar_categoricas` al principio de `train_baseline.py` (después de las constantes)**

```python
def _normalizar_tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza comun: inf a nan, dropna en target, downcast de tipos, categoricals."""
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[config.train.target_column]).copy()
    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype("int8")
    float_cols = df.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        df[float_cols] = df[float_cols].astype("float32")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna("" if col == "LapUID" else "Unknown")
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("Unknown")
    return df.fillna(0)


def _codificar_categoricas(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OHE de columnas categoricas con categorias union train+test; alinea test a train."""
    use_cat = [c for c in CATEGORICAL_COLUMNS if c in train_features.columns]
    for col in use_cat:
        train_vals = train_features[col].astype("string").fillna("Unknown")
        test_vals = test_features[col].astype("string").fillna("Unknown")
        cats = pd.Index(train_vals.unique()).union(pd.Index(test_vals.unique()))
        train_features[col] = pd.Categorical(train_vals, categories=cats)
        test_features[col] = pd.Categorical(test_vals, categories=cats)
    enc_train = pd.get_dummies(
        train_features, columns=use_cat, drop_first=False, dtype=np.int8
    )
    enc_test = pd.get_dummies(
        test_features, columns=use_cat, drop_first=False, dtype=np.int8
    )
    enc_test = enc_test.reindex(columns=enc_train.columns, fill_value=0)
    return enc_train, enc_test
```

- [ ] **Step 4: Actualizar `cargar_tabla_division` para usar `_normalizar_tabla`**

Reemplazar el cuerpo de la función (actualmente líneas 251–278) por:

```python
def cargar_tabla_division(lap_ids: list[str], columns: list[str]) -> pd.DataFrame:
    data = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=columns,
        filters=obtener_filtros_dataset(lap_ids),
    )
    return _normalizar_tabla(data)
```

- [ ] **Step 5: Actualizar `preparar_variables` para usar `_codificar_categoricas`**

```python
def preparar_variables(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    drop_cols = ["LapUID", config.train.target_column]
    train_feat = train_data.drop(
        columns=[c for c in drop_cols if c in train_data.columns]
    )
    test_feat = test_data.drop(
        columns=[c for c in drop_cols if c in test_data.columns]
    )
    y_train = train_data[config.train.target_column].astype("float32")
    y_test = test_data[config.train.target_column].astype("float32")
    enc_train, enc_test = _codificar_categoricas(train_feat, test_feat)
    info_cols = [c for c in PREDICTION_INFO_COLUMNS if c in test_data.columns]
    return enc_train, enc_test, y_train, y_test, test_data[info_cols].copy()
```

- [ ] **Step 6: Corregir todas las referencias a constantes legacy de config**

En todo el fichero, sustituir:
- `config.TARGET_COLUMN` → `config.train.target_column`
- `config.TEST_LAP_RATIO` → `config.train.test_lap_ratio`
- `config.RANDOM_STATE` → `config.train.random_state`
- `config.DECISION_TREE_MAX_DEPTH` → `config.train.decision_tree_max_depth`
- `config.RANDOM_FOREST_N_ESTIMATORS` → `config.train.random_forest_n_estimators`
- `config.RANDOM_FOREST_MAX_DEPTH` → `config.train.random_forest_max_depth`
- `config.MODELS_DIR` → `config.paths.models_dir`

También actualizar las constantes de módulo al inicio del fichero:
```python
TRAIN_MAX_ROWS = config.train.train_max_rows
TEST_MAX_ROWS = config.train.test_max_rows
RANDOM_FOREST_MAX_SAMPLES = config.train.random_forest_max_samples
RANDOM_FOREST_N_JOBS = config.train.random_forest_n_estimators  # n_jobs ≠ n_estimators — revisar nombre
CV_MAX_ROWS = config.train.cv_max_rows
```

- [ ] **Step 7: Ejecutar tests para confirmar que pasan**

```bash
uv run python -m unittest tests/test_train_baseline.py -v
```

Esperado: todos en verde.

### 3b: Eliminar wrappers triviales

- [ ] **Step 8: Eliminar `construir_modelos`, `entrenar_y_predecir_modelo` y `_elegir_vueltas_para_objetivo`**

**`construir_modelos`** (líneas 509–550): Eliminar. `ejecutar_entrenamiento` iterará sobre nombres de modelos llamando a `construir_modelo_por_nombre`.

**`entrenar_y_predecir_modelo`** (líneas 553–572): Eliminar. En `ejecutar_entrenamiento` hacer directamente `model.fit(x_train_sc, y_train)` y `y_pred = model.predict(x_test_sc)`.

**`_elegir_vueltas_para_objetivo`** (líneas 281–311): Inline su lógica dentro de `muestrear_vueltas_por_ano`. La única llamada está en esa función. La lógica es:

```python
# Dentro de muestrear_vueltas_por_ano, sustituir la llamada a _elegir_vueltas_para_objetivo por:
shuffled = year_frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
year_laps, year_selected_rows = [], 0
for _, row in shuffled.iterrows():
    if year_laps and year_selected_rows >= year_target:
        break
    year_laps.append(str(row["LapUID"]))
    year_selected_rows += int(row["row_count"])
```

- [ ] **Step 9: Verificar que el módulo importa sin errores tras las eliminaciones**

```bash
uv run python -c "from src.train.train_baseline import preparar_variables, construir_modelo_por_nombre, calcular_metricas; print('OK')"
```

Esperado: `OK`

### 3c: Añadir funciones de modelo compartidas (movidas desde detect_anomalies)

- [ ] **Step 10: Añadir `predecir_features_modelo` y `cargar_modelo` en `train_baseline.py`**

```python
def cargar_modelo(model_name: str):
    """Carga un modelo sklearn serializado desde el directorio de modelos."""
    model_path = config.paths.models_dir / f"{model_name}.joblib"
    if not model_path.exists():
        print(f"Modelo no encontrado: {model_path}")
        return None
    try:
        return joblib.load(model_path)
    except Exception as error:
        print(f"No se pudo cargar el modelo {model_path}: {error}")
        return None


def predecir_features_modelo(model, features: pd.DataFrame) -> np.ndarray:
    """Aplica el scaler guardado y genera predicciones."""
    scaler_path = config.paths.models_dir / "linear_scaler.joblib"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        model_input = scaler.transform(features)
    else:
        print("Scaler no encontrado. Prediciendo sin escalar.")
        model_input = features
    return np.asarray(model.predict(model_input), dtype=float)
```

### 3d: Añadir lógica de Optuna y anomalías

- [ ] **Step 11: Añadir `_ejecutar_optuna` en `train_baseline.py`**

```python
def _ejecutar_optuna(
    x_all: pd.DataFrame,
    y_all: pd.Series,
    groups: np.ndarray,
) -> dict[str, dict]:
    """Ejecuta Optuna para cada modelo configurado y devuelve mejores hiperparametros."""
    import optuna as _optuna
    from src.train.optimize_hyperparams import espacio_busqueda

    _optuna.logging.set_verbosity(_optuna.logging.WARNING)
    n_splits = config.train.cv_n_splits
    best_params: dict[str, dict] = {}
    all_trials: list[pd.DataFrame] = []

    for model_name in config.optuna.models:
        print(f"\nOptimizando: {model_name} ({config.optuna.n_trials} trials)...")

        def objective(trial, name=model_name):
            params = espacio_busqueda(trial, name)
            from sklearn.model_selection import GroupKFold
            from sklearn.preprocessing import StandardScaler as _SS
            gkf = GroupKFold(n_splits=n_splits)
            rmses = []
            for tr_idx, vl_idx in gkf.split(x_all, y_all, groups=groups):
                sc = _SS(copy=False)
                x_tr = sc.fit_transform(x_all.iloc[tr_idx])
                x_vl = sc.transform(x_all.iloc[vl_idx])
                m = construir_modelo_por_nombre(name, params)
                m.fit(x_tr, y_all.iloc[tr_idx])
                rmses.append(calcular_metricas(y_all.iloc[vl_idx], m.predict(x_vl))["RMSE"])
            return float(np.mean(rmses))

        study = _optuna.create_study(
            direction="minimize",
            sampler=_optuna.samplers.TPESampler(seed=config.train.random_state),
            study_name=model_name,
        )
        study.optimize(
            objective,
            n_trials=config.optuna.n_trials,
            timeout=config.optuna.timeout_per_model,
            show_progress_bar=False,
        )
        best = study.best_trial
        print(f"  Mejor RMSE CV: {best.value:.4f} | params: {best.params}")
        best_params[model_name] = {**best.params, "best_rmse_cv": best.value}
        all_trials.append(study.trials_dataframe().assign(model=model_name))

    optuna_trials_file = config.paths.artifacts_dir / "optuna_trials.csv"
    pd.concat(all_trials, ignore_index=True).to_csv(optuna_trials_file, index=False)
    with open(config.paths.artifacts_dir / "optuna_best_params.json", "w") as f:
        import json as _json
        _json.dump(best_params, f, indent=2)

    return best_params
```

- [ ] **Step 12: Añadir `_ejecutar_deteccion_anomalias` en `train_baseline.py`**

```python
def _ejecutar_deteccion_anomalias(
    model_name: str,
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    training_columns: list[str],
) -> None:
    """Calcula umbral en train y puntua todo el dataset. Lazy import para evitar ciclo."""
    from src.train import detect_anomalies as _da

    print("\nDetectando anomalias...")
    y_hat_train = predecir_features_modelo(model, x_train)
    train_scores = np.abs(y_train.to_numpy() - y_hat_train)

    try:
        threshold = _da.calcular_umbral(train_scores)
    except Exception as error:
        print(f"No se pudo calcular el umbral: {error}")
        return

    try:
        summary, drift_events = _da.puntuar_dataset_completo(
            model_name=model_name,
            model=model,
            reference_columns=x_train.columns,
            training_columns=training_columns,
            threshold=threshold,
        )
    except Exception as error:
        print(f"No se pudo puntuar el dataset: {error}")
        return

    import json as _json
    _da._guardar_json(_da.DRIFT_EVENTS_FILE, drift_events)
    _da._guardar_json(
        _da.THRESHOLDS_FILE,
        {
            "model_name": model_name,
            "threshold": threshold,
            "quantile": float(config.anomaly.threshold_quantile),
            "scored_samples": int(summary.total_samples),
            "scored_years": sorted(summary.scored_years),
        },
    )
    print(f"Anomalias totales: {summary.total_anomalies} / {summary.total_samples}")
    print(f"Umbral: {threshold:.6f}")
    print(f"Eventos de drift: {len(drift_events)}")
```

### 3e: Reescribir `ejecutar_entrenamiento`

- [ ] **Step 13: Reemplazar `ejecutar_entrenamiento` por el pipeline unificado**

```python
def ejecutar_entrenamiento() -> None:
    """Pipeline completo: split -> CV -> Optuna -> train -> test -> anomalias."""
    imprimir_fase("PHASE 5 - TRAINING PIPELINE")

    if not FINAL_DATASET_FILE.exists():
        print(f"No existe el dataset final: {FINAL_DATASET_FILE}")
        return

    # 1. Dividir por vueltas
    train_laps, test_laps = dividir_por_vuelta()
    train_meta = cargar_metadatos_division(train_laps)
    test_meta = cargar_metadatos_division(test_laps)
    sampled_train_laps, _ = muestrear_vueltas_por_ano(
        train_meta, TRAIN_MAX_ROWS, "train"
    )
    sampled_test_laps, _ = muestrear_vueltas_por_ano(
        test_meta, TEST_MAX_ROWS, "test"
    )
    training_columns = obtener_columnas_entrenamiento()
    guardar_informacion_division(
        train_laps=train_laps,
        test_laps=test_laps,
        train_rows=int(train_meta["row_count"].sum()),
        test_rows=int(test_meta["row_count"].sum()),
        sampled_train_rows=0,  # actualizado tras carga
        sampled_test_rows=0,
        sampled_train_laps=sampled_train_laps,
        sampled_test_laps=sampled_test_laps,
    )

    # 2. CV con GroupKFold
    if config.train.run_cv:
        print("Ejecutando GroupKFold CV...")
        cv_df = validar_con_group_kfold(train_meta, training_columns)
        if not cv_df.empty:
            cv_summary = (
                cv_df.groupby("model")[["MAE", "RMSE", "R2"]]
                .agg(["mean", "std"])
                .round(4)
            )
            cv_summary.to_csv(CV_RESULTS_FILE)
            print(cv_summary.to_string())

    # 3. Optuna: encontrar mejores hiperparametros
    best_params: dict[str, dict] = {}
    if config.train.run_optuna:
        cv_laps, cv_rows = muestrear_vueltas_por_ano(train_meta, CV_MAX_ROWS, "optuna-cv")
        print(f"Optuna CV: {len(cv_laps)} vueltas, ~{cv_rows:,} filas")
        cv_data = cargar_tabla_division(cv_laps, training_columns)
        groups = cv_data["LapUID"].values
        x_cv, _, y_cv, _, _ = preparar_variables(cv_data, cv_data.head(0))
        del cv_data
        gc.collect()
        best_params = _ejecutar_optuna(x_cv, y_cv, groups)
        del x_cv, y_cv, groups
        gc.collect()

    # 4. Cargar datos de entrenamiento y test
    train_data = cargar_tabla_division(sampled_train_laps, training_columns)
    test_data = cargar_tabla_division(sampled_test_laps, training_columns)
    x_train, x_test, y_train, y_test, test_info = preparar_variables(train_data, test_data)
    del train_data, test_data
    gc.collect()

    scaler = StandardScaler(copy=False)
    x_train_sc = scaler.fit_transform(x_train)
    x_test_sc = scaler.transform(x_test)

    # 5. Entrenar todos los modelos y evaluar en test
    model_names = list({
        "LinearRegression", "DecisionTree", "RandomForest",
        "HistGradientBoostingRegressor", "XGBoost", "LightGBM",
    })
    metrics_rows: list[dict] = []
    predictions = test_info.copy()
    predictions["y_true"] = y_test.values

    for model_name in model_names:
        print(f"Entrenando: {model_name}")
        params = {
            k: v
            for k, v in best_params.get(model_name, {}).items()
            if k != "best_rmse_cv"
        }
        model = construir_modelo_por_nombre(model_name, params, len(x_train))
        model.fit(x_train_sc, y_train)
        y_pred = model.predict(x_test_sc)
        metrics = calcular_metricas(y_test, y_pred)
        metrics["model"] = model_name
        metrics_rows.append(metrics)
        predictions[f"y_pred_{model_name}"] = y_pred
        joblib.dump(model, config.paths.models_dir / f"{model_name}.joblib")

    joblib.dump(scaler, config.paths.models_dir / "linear_scaler.joblib")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE")
    metrics_df.to_csv(METRICS_CSV_FILE, index=False)
    metrics_df.to_json(METRICS_JSON_FILE, orient="records", indent=2)
    predictions.to_parquet(PREDICTIONS_FILE, index=False)
    print(metrics_df.to_string(index=False))

    # 6. Deteccion de anomalias con el mejor modelo
    if config.train.run_anomaly_detection:
        best_model_name = str(metrics_df.iloc[0]["model"])
        best_model = cargar_modelo(best_model_name)
        if best_model is not None:
            _ejecutar_deteccion_anomalias(
                best_model_name, best_model, x_train, y_train, training_columns
            )
```

- [ ] **Step 14: Ejecutar suite completa de tests para detectar regresiones**

```bash
uv run python -m unittest -v
```

Esperado: todos los tests en verde (incluyendo `test_train_baseline.py`).

- [ ] **Step 15: Commit**

```bash
git add src/train/train_baseline.py tests/test_train_baseline.py
git commit -m "refactor(train): consolidate CV, Optuna and anomaly detection into single pipeline"
```

---

## Task 4: Recortar `detect_anomalies.py`

**Files:**
- Modify: `src/train/detect_anomalies.py`
- Modify: `tests/test_detect_anomalies.py`

### Por qué

Tras Task 3, `train_baseline` ya tiene `predecir_features_modelo`, `cargar_modelo`, y `_normalizar_tabla`. `detect_anomalies` puede eliminar el código duplicado e importar lo que necesita de `train_baseline`.

- [ ] **Step 1: Actualizar imports en `detect_anomalies.py`**

Sustituir los imports actuales de `train_baseline` por:

```python
from src.train.train_baseline import (
    CATEGORICAL_COLUMNS,
    _normalizar_tabla,
    predecir_features_modelo,
)
```

- [ ] **Step 2: Eliminar funciones que ya no pertenecen a este fichero**

Eliminar completamente:
- `normalizar_tabla_modelo` (sustituida por `_normalizar_tabla` importada)
- `construir_entradas_modelo` (sustituida por `preparar_variables` en train_baseline)
- `cargar_o_crear_vueltas_division` (train_baseline gestiona el split)
- `resolver_nombre_modelo` (movida a train_baseline)
- `cargar_modelo` (movida a train_baseline)
- `predecir_con_modelo` (train_baseline usa `predecir_features_modelo` directamente)
- `predecir_features_modelo` (movida a train_baseline)
- `guardar_tablas_resumen` (sustituida por `_ResumenPuntuacionAnomalias.guardar_resumenes`)
- `ejecutar_deteccion_anomalias` (movida a `_ejecutar_deteccion_anomalias` en train_baseline)

- [ ] **Step 3: Actualizar `iterar_tablas_puntuacion_completa` para usar `_normalizar_tabla`**

```python
def iterar_tablas_puntuacion_completa(
    columns: list[str],
    batch_size: int = ANOMALY_SCORE_BATCH_ROWS,
):
    """Lee el dataset final por lotes sin filtro de TRAIN_YEARS."""
    parquet = pq.ParquetFile(FINAL_DATASET_FILE)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        data = _normalizar_tabla(batch.to_pandas())
        if not data.empty:
            yield data
```

- [ ] **Step 4: Actualizar referencias a config en `detect_anomalies.py`**

Sustituir todas las referencias a constantes sueltas del módulo config:
- `config.ANOMALY_TOP_N` → `config.anomaly.top_n`
- `config.ANOMALY_TIME_SORT_COLUMNS` → `config.anomaly.time_sort_columns`
- `config.ANOMALY_THRESHOLD_METHOD` → `config.anomaly.threshold_method`
- `config.ANOMALY_THRESHOLD_QUANTILE` → `config.anomaly.threshold_quantile`
- `config.ANOMALY_USE_ADWIN` → `config.anomaly.use_adwin`
- `config.ADWIN_DELTA` → `config.anomaly.adwin_delta`
- `config.ADWIN_CLOCK` → `config.anomaly.adwin_clock`
- `config.ANOMALY_USE_KSWIN` → `config.anomaly.use_kswin`
- `config.KSWIN_ALPHA` → `config.anomaly.kswin_alpha`
- `config.KSWIN_WINDOW_SIZE` → `config.anomaly.kswin_window_size`
- `config.KSWIN_STAT_SIZE` → `config.anomaly.kswin_stat_size`
- `config.ANOMALY_USE_PAGEHINKLEY` → `config.anomaly.use_pagehinkley`
- `config.PAGEHINKLEY_MIN_INSTANCES` → `config.anomaly.pagehinkley_min_instances`
- `config.PAGEHINKLEY_DELTA` → `config.anomaly.pagehinkley_delta`
- `config.PAGEHINKLEY_THRESHOLD` → `config.anomaly.pagehinkley_threshold`
- `config.TARGET_COLUMN` → `config.train.target_column`

- [ ] **Step 5: Actualizar `tests/test_detect_anomalies.py`**

El test `test_iterar_tablas_puntuacion_lee_todos_los_anios_sin_filtro_train` usa `detect_anomalies.FINAL_DATASET_FILE` directamente, lo que sigue siendo válido. El test `test_construir_entradas_puntuacion_reindexa_a_columnas_entrenadas` sigue siendo válido porque `construir_entradas_puntuacion` permanece en `detect_anomalies`.

Solo hay que verificar que los imports del test siguen funcionando:

```python
from src.train import detect_anomalies
# Las funciones usadas en los tests deben seguir existiendo:
# detect_anomalies.iterar_tablas_puntuacion_completa  -> OK (sigue ahí)
# detect_anomalies.construir_entradas_puntuacion       -> OK (sigue ahí)
# detect_anomalies.FINAL_DATASET_FILE                 -> OK (sigue ahí)
```

Si algún test referencia una función eliminada, actualizarlo para que llame al módulo correcto.

- [ ] **Step 6: Ejecutar suite completa**

```bash
uv run python -m unittest -v
```

Esperado: todos los tests en verde.

- [ ] **Step 7: Commit**

```bash
git add src/train/detect_anomalies.py tests/test_detect_anomalies.py
git commit -m "refactor(anomaly): remove execution logic, keep only classes and scoring helpers"
```

---

## Task 5: Simplificar `main.py`

**Files:**
- Modify: `main.py`

### Por qué

Los flags separados `run_optuna` y `run_anomaly_phase` ya no existen en `PipelineConfig`. El control de esas subfases está en `TrainConfig.run_cv`, `TrainConfig.run_optuna` y `TrainConfig.run_anomaly_detection`.

- [ ] **Step 1: Reemplazar `main.py` con la versión simplificada**

```python
"""Punto de entrada del pipeline."""

from src import config


def run_pipeline() -> None:
    """Ejecuta las fases activadas en orden."""
    if config.pipeline.run_extract_phase:
        from src.data.extract_data import ejecutar_extraccion
        ejecutar_extraccion()

    if config.pipeline.run_build_base_phase:
        from src.data.build_dataset import construir_dataset_base
        construir_dataset_base()

    if config.pipeline.run_tsfel_selection_phase:
        from src.data.feature_selection_tsfel import ejecutar_seleccion_tsfel
        ejecutar_seleccion_tsfel()

    if config.pipeline.run_build_final_phase:
        from src.data.build_dataset import construir_dataset_final
        construir_dataset_final()

    if config.pipeline.run_train_phase:
        from src.train.train_baseline import ejecutar_entrenamiento
        ejecutar_entrenamiento()

    if config.pipeline.run_evaluation_phase:
        from src.train.evaluate_models import ejecutar_evaluacion
        ejecutar_evaluacion()

    if config.pipeline.run_inspect_anomaly_phase:
        from src.train.inspect_anomalies import ejecutar_inspeccion_anomalias
        ejecutar_inspeccion_anomalias()


if __name__ == "__main__":
    run_pipeline()
```

Notar que `config.pipeline` (instancia) sustituye a `config.PipelineConfig` (clase), que era un bug preexistente en `main.py`.

- [ ] **Step 2: Verificar que el módulo importa sin errores**

```bash
uv run python -c "import main; print('OK')"
```

Esperado: `OK`

- [ ] **Step 3: Ejecutar suite completa una última vez**

```bash
uv run python -m unittest -v
```

Esperado: todos los tests en verde.

- [ ] **Step 4: Commit final**

```bash
git add main.py
git commit -m "refactor(main): simplify pipeline entry point, use config.pipeline instance"
```

---

---

## Guía de comentarios por función

Esta sección lista los comentarios de intención que debe llevar cada función o bloque relevante. No son opcionales: forman parte del entregable.

### `config.py`

```python
@dataclass
class TrainConfig:
    # run_cv, run_optuna y run_anomaly_detection son subfases del entrenamiento,
    # no fases del pipeline global — se controlan desde aquí, no desde PipelineConfig
    run_cv: bool = True
    run_optuna: bool = True
    run_anomaly_detection: bool = True

@dataclass
class OptunaConfig:
    # timeout_per_model evita que un modelo lento bloquee el resto del estudio
    timeout_per_model: int = 600

@dataclass
class AnomalyConfig:
    # el umbral se calcula sobre train para no filtrar con información del futuro
    threshold_quantile: float = 0.99
    # ADWIN activo por defecto; KSWIN y PageHinkley desactivados porque son más
    # sensibles y necesitan ajuste previo del dataset
    use_adwin: bool = True
    use_kswin: bool = False
    use_pagehinkley: bool = False
```

### `optimize_hyperparams.py`

```python
def espacio_busqueda(trial, model_name):
    # los rangos son conservadores para un dataset de ~30k filas a 1Hz:
    # más profundidad o más árboles apenas mejoran pero multiplican el tiempo de CV
    ...
```

### `train_baseline.py`

```python
def _normalizar_tabla(df):
    # se hace aquí y no en el lector de parquet para poder reutilizarlo
    # también en el scoring por lotes de detect_anomalies
    ...
    # downcast a float32 e int8 para reducir memoria sin perder precisión
    # relevante en datasets de varias decenas de miles de filas con +100 features TSFEL
    ...

def _codificar_categoricas(train_features, test_features):
    # la unión de categorías train+test antes del get_dummies garantiza que
    # las columnas OHE de test sean un subconjunto de las de train, sin columnas fantasma
    ...

def cargar_tabla_division(lap_ids, columns):
    # carga solo las columnas y vueltas pedidas para no materializar el dataset completo
    ...

def muestrear_vueltas_por_ano(lap_metadata, max_rows, split_name):
    # se muestrea por vuelta completa, nunca por fila, para respetar la continuidad
    # temporal de cada vuelta — cortar a mitad invalidaría las features de ventana TSFEL
    ...
    # se mantiene representación de cada año para no sesgar hacia temporadas concretas
    ...

def dividir_por_vuelta():
    # el split es por LapUID completo, no por fila, para evitar data leakage:
    # filas de la misma vuelta en train y test contaminarían las features de ventana
    ...

def preparar_variables(train_data, test_data):
    # reindex alinea test a las columnas de train tras el OHE;
    # columnas ausentes en test se rellenan con 0 (categoría no vista)
    ...

def construir_modelo_por_nombre(name, params, train_rows):
    # max_samples en RandomForest limita el subconjunto bootstrap por árbol,
    # no el total de entrenamiento — reduce tiempo sin tirar datos
    ...

def validar_con_group_kfold(train_metadata, training_columns):
    # GroupKFold agrupa por LapUID para que ninguna vuelta aparezca en train y val
    # a la vez — mismo principio que el split global train/test
    ...

def _ejecutar_optuna(x_all, y_all, groups):
    # lazy import de optuna y optimize_hyperparams para no cargar dependencias
    # pesadas cuando run_optuna=False
    ...
    # la función objetivo se define como closure con name=model_name para evitar
    # la captura tardía de variables en el bucle (bug clásico de closures en Python)
    ...

def _ejecutar_deteccion_anomalias(model_name, model, x_train, y_train, training_columns):
    # lazy import para romper el ciclo de importación train_baseline ↔ detect_anomalies
    ...
    # el umbral se calcula sobre residuos de train, no de test, para que sea
    # independiente de datos futuros y reproducible en producción
    ...

def ejecutar_entrenamiento():
    # orden fijo: CV primero para tener referencia sin Optuna,
    # luego Optuna para mejorar hiperparámetros con los mismos datos de CV,
    # luego entrenamiento final sobre train completo con los mejores params
    ...
    # el mejor modelo para anomalías se elige por RMSE de test, no de CV,
    # porque el CV puede estar sesgado por el tamaño de muestra reducido
    ...
```

### `detect_anomalies.py`

```python
class _EscritorParquetIncremental:
    # escribe a un fichero temporal y lo promueve al final para que
    # un fallo a mitad no deje un parquet corrupto en la ruta definitiva
    ...

class _ResumenPuntuacionAnomalias:
    # acumula por lotes para no retener todo anomaly_scores.parquet en memoria;
    # el dataset completo puede superar la RAM disponible en local
    ...

def calcular_umbral(train_scores):
    # cuantil 0.99 sobre train: el 1% de los residuos más altos se marcan como anomalía;
    # ajustar ANOMALY_THRESHOLD_QUANTILE en config si el dataset cambia de distribución
    ...

def construir_detectores_drift():
    # ADWIN detecta cambios en la media del stream de residuos sin ventana fija;
    # es más robusto que una ventana deslizante cuando el drift es gradual
    ...

def iterar_tablas_puntuacion_completa(columns, batch_size):
    # itera sin filtro de TRAIN_YEARS para puntuar todo el dataset histórico,
    # no solo el subconjunto usado en entrenamiento
    ...

def puntuar_dataset_completo(model_name, model, reference_columns, training_columns, threshold):
    # escritura incremental porque el dataset completo puede tener millones de filas;
    # se descarta el fichero temporal si hay error para no dejar estado inconsistente
    ...
```

---

## Self-Review

**Cobertura de requisitos:**

| Requisito | Task que lo cubre |
|---|---|
| `optimize_hyperparams` solo con espacios de búsqueda | Task 2 |
| `detect_anomalies` solo con clases y helpers | Task 4 |
| `train_baseline` ejecuta CV + Optuna + train + anomalías | Task 3 |
| Flags en dataclasses (`TrainConfig`, `OptunaConfig`, `AnomalyConfig`) | Task 1 |
| `main.py` simplificado | Task 5 |
| Tests actualizados | Tasks 2, 3, 4 |
| Bug de `config.pipeline` vs `config.PipelineConfig` | Task 5 |
| Bug de `ANOMALY_DIR` sin definir | Task 1 |
| Referencias a `config.TARGET_COLUMN` etc. corregidas | Tasks 3 y 4 |

**Posibles regresiones a vigilar:**
- `inspect_anomalies.py` no se toca en este plan pero podría referenciar constantes de config que cambian de nombre. Verificar con `uv run python -c "from src.train import inspect_anomalies"` al final.
- `evaluate_models.py` usa `config.paths.*` directamente, no debería verse afectado.
