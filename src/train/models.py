"""Modelos y metricas de la fase de entrenamiento."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import config

DEFAULT_MODEL_NAMES = [
    "LinearRegression",
    "DecisionTree",
    "RandomForest",
    "HistGradientBoostingRegressor",
    "XGBoost",
    "LightGBM",
]


def calcular_metricas(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Calcula metricas de regresion estandar."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def construir_modelo_por_nombre(
    name: str,
    params: dict | None = None,
    train_rows: int = 0,
) -> object:
    """Devuelve una instancia del modelo con los hiperparametros dados."""
    p = params or {}
    if name == "LinearRegression":
        return LinearRegression()
    if name == "DecisionTree":
        return DecisionTreeRegressor(
            max_depth=p.get("max_depth", config.train.decision_tree_max_depth),
            random_state=config.train.random_state,
        )
    if name == "RandomForest":
        max_s = config.train.random_forest_max_samples
        return RandomForestRegressor(
            n_estimators=p.get("n_estimators", config.train.random_forest_n_estimators),
            max_depth=p.get("max_depth", config.train.random_forest_max_depth),
            min_samples_leaf=p.get("min_samples_leaf", 1),
            random_state=config.train.random_state,
            n_jobs=config.train.random_forest_n_jobs,
            # max_samples limita el bootstrap por arbol, no descarta filas de train.
            max_samples=(min(max_s, train_rows) if max_s and train_rows else None),
        )
    if name == "HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(
            learning_rate=p.get("learning_rate", 0.1),
            max_depth=p.get("max_depth", config.train.random_forest_max_depth),
            max_iter=p.get("max_iter", 100),
            min_samples_leaf=p.get("min_samples_leaf", 20),
            random_state=config.train.random_state,
        )
    if name == "XGBoost":
        return XGBRegressor(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            max_depth=p.get("max_depth", 6),
            subsample=p.get("subsample", 0.8),
            random_state=config.train.random_state,
            objective="reg:squarederror",
            n_jobs=config.pipeline.parallel_workers,
        )
    if name == "LightGBM":
        return LGBMRegressor(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            num_leaves=p.get("num_leaves", 31),
            min_child_samples=p.get("min_child_samples", 20),
            random_state=config.train.random_state,
            n_jobs=config.pipeline.parallel_workers,
            verbose=-1,
        )
    raise ValueError(f"Modelo desconocido: {name}")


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
    scaler = StandardScaler(copy=False).set_output(transform="pandas")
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
