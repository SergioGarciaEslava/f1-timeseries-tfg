"""Busqueda de hiperparametros con Optuna."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import config
from src.train.models import calcular_metricas, construir_modelo_por_nombre
from src.train.preprocessing import preparar_variables

OPTUNA_PARAMS_FILE = config.paths.artifacts_dir / "optuna_best_params.json"
OPTUNA_TRIALS_FILE = config.paths.artifacts_dir / "optuna_trials.csv"


def espacio_busqueda(trial, model_name: str) -> dict:
    """Devuelve los hiperparametros sugeridos por Optuna para el modelo dado."""
    # Rangos conservadores para CV sobre muestras de vueltas a 1 Hz.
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


def _preparar_folds_escalados(
    data: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    """Prepara y escala cada fold una sola vez para todos los modelos y trials.

    El escalado conserva nombres de columna (`set_output="pandas"`), con lo que
    LightGBM/XGBoost no avisan de `X does not have valid feature names`.
    """
    prepared: list[tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]] = []
    for tr_idx, vl_idx in folds:
        x_tr_df, x_vl_df, y_tr, y_vl, _ = preparar_variables(
            data.iloc[tr_idx].copy(), data.iloc[vl_idx].copy()
        )
        scaler = StandardScaler(copy=False).set_output(transform="pandas")
        prepared.append(
            (scaler.fit_transform(x_tr_df), scaler.transform(x_vl_df), y_tr, y_vl)
        )
    return prepared


def ejecutar_optuna(
    data: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict]:
    """Ejecuta Optuna para cada modelo configurado."""
    # Lazy import para no cargar dependencias pesadas cuando run_optuna=False.
    import optuna as _optuna

    _optuna.logging.set_verbosity(_optuna.logging.WARNING)
    best_params: dict[str, dict] = {}
    all_trials: list[pd.DataFrame] = []
    prepared_folds = _preparar_folds_escalados(data, folds)

    for model_name in config.optuna.models:
        print(f"\nOptimizando: {model_name} ({config.optuna.n_trials} trials)...")

        def objective(trial, name=model_name):
            params = espacio_busqueda(trial, name)
            rmses: list[float] = []

            for x_tr, x_vl, y_tr, y_vl in prepared_folds:
                model = construir_modelo_por_nombre(name, params, len(x_tr))
                model.fit(x_tr, y_tr)
                rmses.append(calcular_metricas(y_vl, model.predict(x_vl))["RMSE"])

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

    if all_trials:
        pd.concat(all_trials, ignore_index=True).to_csv(OPTUNA_TRIALS_FILE, index=False)
    with open(OPTUNA_PARAMS_FILE, "w", encoding="utf-8") as file:
        json.dump(best_params, file, indent=2)

    return best_params
