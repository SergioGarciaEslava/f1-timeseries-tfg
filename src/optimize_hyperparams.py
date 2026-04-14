"""Fase 5.5: optimizacion de hiperparametros con Optuna."""

from __future__ import annotations

import json

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src import config
from src.train_baseline import (
    CV_MAX_ROWS,
    SPLIT_INFO_FILE,
    TRAIN_MAX_ROWS,
    calcular_metricas,
    cargar_metadatos_division,
    cargar_tabla_division,
    construir_modelo_por_nombre,
    muestrear_vueltas_por_ano,
    obtener_columnas_entrenamiento,
    preparar_variables,
)
from src.utils import imprimir_fase

optuna.logging.set_verbosity(optuna.logging.WARNING)

OPTUNA_PARAMS_FILE = config.ARTIFACTS_DIR / "optuna_best_params.json"
OPTUNA_TRIALS_FILE = config.ARTIFACTS_DIR / "optuna_trials.csv"
BEST_MODEL_FILE = config.MODELS_DIR / "best_model.joblib"
BEST_MODEL_SCALER_FILE = config.MODELS_DIR / "best_model_scaler.joblib"
BEST_MODEL_INFO_FILE = config.MODELS_DIR / "best_model_info.json"

OPTUNA_N_TRIALS = getattr(config, "OPTUNA_N_TRIALS", 20)
OPTUNA_TIMEOUT = getattr(config, "OPTUNA_TIMEOUT_PER_MODEL", 600)
OPTUNA_MODELS = getattr(
    config,
    "OPTUNA_MODELS",
    ["RandomForest", "HistGradientBoostingRegressor", "XGBoost", "LightGBM"],
)


def _espacio_busqueda(trial: optuna.Trial, model_name: str) -> dict:
    """Devuelve hiperparametros sugeridos por Optuna para el modelo dado.

    Recibe:
        trial: Trial activo de Optuna.
        model_name: Nombre del modelo a optimizar.

    Devuelve:
        Un diccionario con los hiperparametros sugeridos.
    """
    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 6, 20),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
        }
    if model_name == "HistGradientBoostingRegressor":
        return {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 4, 15),
            "max_iter": trial.suggest_int("max_iter", 100, 400),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 10, 80
            ),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 80
            ),
        }
    raise ValueError(f"Modelo no soportado en Optuna: {model_name}")


def _evaluar_modelo_cv(
    model_name: str,
    params: dict,
    x_all: pd.DataFrame,
    y_all: pd.Series,
    groups: np.ndarray,
) -> float:
    """Calcula el RMSE medio de un modelo con GroupKFold.

    Recibe:
        model_name: Nombre del modelo a evaluar.
        params: Hiperparametros con los que instanciar el modelo.
        x_all: Matriz de features ya codificada (OHE).
        y_all: Serie objetivo.
        groups: Array de LapUID para GroupKFold.

    Devuelve:
        RMSE medio sobre todos los folds.
    """
    n_splits = getattr(config, "CV_N_SPLITS", 5)
    gkf = GroupKFold(n_splits=n_splits)
    rmses: list[float] = []

    for train_idx, val_idx in gkf.split(x_all, y_all, groups=groups):
        scaler = StandardScaler(copy=False)
        x_tr = scaler.fit_transform(x_all.iloc[train_idx])
        x_vl = scaler.transform(x_all.iloc[val_idx])

        model = construir_modelo_por_nombre(model_name, params)
        model.fit(x_tr, y_all.iloc[train_idx])
        pred = model.predict(x_vl)

        rmses.append(
            calcular_metricas(y_all.iloc[val_idx], pred)["RMSE"]
        )

    return float(np.mean(rmses))


def _crear_objetivo(
    name: str,
    x_all: pd.DataFrame,
    y_all: pd.Series,
    groups: np.ndarray,
):
    """Devuelve la funcion objetivo de Optuna para el modelo dado.

    Usar una factory evita el problema de captura tardia de variables
    en closures dentro de bucles.

    Recibe:
        name: Nombre del modelo a optimizar.
        x_all: Matriz de features ya codificada.
        y_all: Serie objetivo.
        groups: Array de LapUID para GroupKFold.

    Devuelve:
        Callable que acepta un Trial y devuelve el RMSE medio.
    """

    def objective(trial: optuna.Trial) -> float:
        params = _espacio_busqueda(trial, name)
        return _evaluar_modelo_cv(name, params, x_all, y_all, groups)

    return objective


def _cargar_train_laps() -> list[str]:
    """Lee las vueltas de entrenamiento del split guardado o las recalcula.

    Recibe:
        Nada.

    Devuelve:
        Lista de LapUID de entrenamiento.
    """
    if SPLIT_INFO_FILE.exists():
        with open(SPLIT_INFO_FILE, "r", encoding="utf-8") as f:
            return json.load(f)["train_laps"]

    from src.train_baseline import dividir_por_vuelta

    train_laps, _ = dividir_por_vuelta()
    return train_laps


def _cargar_datos_cv(
    train_laps: list[str],
    training_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Carga y codifica una muestra de entrenamiento para CV de Optuna.

    Recibe:
        train_laps: Vueltas de entrenamiento del split fijo.
        training_columns: Columnas a cargar del parquet.

    Devuelve:
        Tupla (x_all, y_all, groups) lista para GroupKFold.
    """
    train_metadata = cargar_metadatos_division(train_laps)
    cv_laps, cv_rows = muestrear_vueltas_por_ano(
        train_metadata, CV_MAX_ROWS, "optuna-cv"
    )
    print(f"Optuna CV: {len(cv_laps)} vueltas, ~{cv_rows:,} filas")

    cv_data = cargar_tabla_division(cv_laps, training_columns)
    groups = cv_data["LapUID"].values
    x_all, _, y_all, _, _ = preparar_variables(cv_data, cv_data.head(0))
    return x_all, y_all, groups


def ejecutar_optimizacion() -> None:
    """Optimiza hiperparametros con Optuna y guarda el mejor modelo.

    Recibe:
        Nada. La funcion usa la configuracion global.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 5.5 - OPTUNA HYPERPARAMETER OPTIMIZATION")

    train_laps = _cargar_train_laps()
    training_columns = obtener_columnas_entrenamiento()
    x_all, y_all, groups = _cargar_datos_cv(train_laps, training_columns)

    best_params_all: dict[str, dict] = {}
    all_trials: list[pd.DataFrame] = []

    for model_name in OPTUNA_MODELS:
        print(
            f"\nOptimizando: {model_name} "
            f"({OPTUNA_N_TRIALS} trials, timeout={OPTUNA_TIMEOUT}s)..."
        )
        sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            study_name=model_name,
        )
        study.optimize(
            _crear_objetivo(model_name, x_all, y_all, groups),
            n_trials=OPTUNA_N_TRIALS,
            timeout=OPTUNA_TIMEOUT,
            show_progress_bar=False,
        )

        best = study.best_trial
        print(
            f"  Mejor RMSE CV: {best.value:.4f} "
            f"| params: {best.params}"
        )
        best_params_all[model_name] = {
            **best.params,
            "best_rmse_cv": best.value,
        }

        trials_df = study.trials_dataframe()
        trials_df.insert(0, "model", model_name)
        all_trials.append(trials_df)

    with open(OPTUNA_PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(best_params_all, f, indent=2)
    print(f"\nMejores params guardados en: {OPTUNA_PARAMS_FILE}")

    pd.concat(all_trials, ignore_index=True).to_csv(
        OPTUNA_TRIALS_FILE, index=False
    )
    print(f"Trials guardados en: {OPTUNA_TRIALS_FILE}")

    # Reentrenar el modelo ganador con los datos completos de train
    best_model_name = min(
        best_params_all,
        key=lambda n: best_params_all[n]["best_rmse_cv"],
    )
    best_model_params = {
        k: v
        for k, v in best_params_all[best_model_name].items()
        if k != "best_rmse_cv"
    }
    print(
        f"\nReentrenando '{best_model_name}' "
        f"con TRAIN_MAX_ROWS={TRAIN_MAX_ROWS}..."
    )

    train_metadata = cargar_metadatos_division(train_laps)
    final_laps, final_rows = muestrear_vueltas_por_ano(
        train_metadata, TRAIN_MAX_ROWS, "optuna-train"
    )
    print(f"  {len(final_laps)} vueltas, ~{final_rows:,} filas")

    train_data = cargar_tabla_division(final_laps, training_columns)
    x_train, _, y_train, _, _ = preparar_variables(
        train_data, train_data.head(0)
    )
    scaler = StandardScaler(copy=False)
    x_train_sc = scaler.fit_transform(x_train)

    best_model = construir_modelo_por_nombre(
        best_model_name, best_model_params, train_rows=len(x_train)
    )
    best_model.fit(x_train_sc, y_train)

    joblib.dump(best_model, BEST_MODEL_FILE)
    joblib.dump(scaler, BEST_MODEL_SCALER_FILE)

    with open(BEST_MODEL_INFO_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": best_model_name,
                "params": best_model_params,
                "best_rmse_cv": best_params_all[best_model_name][
                    "best_rmse_cv"
                ],
            },
            f,
            indent=2,
        )

    print(f"Mejor modelo guardado en: {BEST_MODEL_FILE}")
    print(f"Info del mejor modelo en: {BEST_MODEL_INFO_FILE}")


if __name__ == "__main__":
    ejecutar_optimizacion()
