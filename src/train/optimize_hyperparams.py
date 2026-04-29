"""Espacios de busqueda de hiperparametros para Optuna."""

from __future__ import annotations

import optuna


def espacio_busqueda(trial: optuna.Trial, model_name: str) -> dict:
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
