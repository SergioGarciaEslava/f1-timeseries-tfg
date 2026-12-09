"""Benchmark Leave-One-GP-Out: el modelo se evalua en un circuito nunca visto."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config
from src.data.quality import filtrar_muestras_calidad_limpia
from src.data.splitting import dividir_por_circuito_reservado
from src.train.models import calcular_metricas, entrenar_y_evaluar_modelo
from src.train.preprocessing import normalizar_tabla, preparar_variables

LOGO_COLUMNS = [
    "held_out_gp",
    "model",
    "test_rows",
    "physics_MAE",
    "physics_RMSE",
    "ml_MAE",
    "ml_RMSE",
    "ml_R2",
    "rmse_improvement_pct",
]


def _extraer_datos_por_vuelta(
    data: pd.DataFrame, lap_ids: list[str], solo_limpias: bool
) -> pd.DataFrame:
    subset = data[data["LapUID"].astype(str).isin(lap_ids)].reset_index(drop=True)
    if solo_limpias:
        subset = filtrar_muestras_calidad_limpia(subset)
    return normalizar_tabla(subset)


def evaluar_benchmark_leave_one_gp_out(
    data: pd.DataFrame,
    held_out_gps: list[str],
    model_name: str = "LightGBM",
    params: dict | None = None,
) -> pd.DataFrame:
    """Evalua un modelo y el baseline fisico dejando fuera un GP completo.

    Recibe:
        data: Dataset con features, target y columnas de identificacion.
        held_out_gps: GP que se reservan para test, uno por iteracion.
        model_name: Nombre del modelo tal como lo entiende `construir_modelo_por_nombre`.
        params: Hiperparametros opcionales del modelo.

    Devuelve:
        Una fila por GP reservado con metricas del baseline fisico y del modelo.
    """
    filas: list[dict[str, object]] = []
    for gp in held_out_gps:
        train_laps, test_laps = dividir_por_circuito_reservado(data, [gp])
        train_df = _extraer_datos_por_vuelta(
            data, train_laps, config.quality.filter_train_on_clean_quality
        )
        test_df = _extraer_datos_por_vuelta(
            data, test_laps, config.quality.filter_test_on_clean_quality
        )
        if train_df.empty or test_df.empty:
            raise ValueError(
                f"El split LOGO para '{gp}' quedo vacio tras aplicar el filtro de calidad."
            )

        x_train, x_test, y_train, y_test, _ = preparar_variables(
            train_df,
            test_df,
            drop_extra=["GP"],
        )

        _, _, ml_metrics, _ = entrenar_y_evaluar_modelo(
            model_name=model_name,
            params=params,
            x_train=x_train,
            y_train=y_train,
            x_val=x_test,
            y_val=y_test,
        )

        # Target = residuo sobre la fisica: predecir 0 equivale a conservar
        # el baseline fisico sin correccion.
        y_pred_physics = np.zeros(len(y_test), dtype=float)
        physics_metrics = calcular_metricas(y_test, y_pred_physics)
        physics_rmse = physics_metrics["RMSE"]
        rmse_improvement = (
            (physics_rmse - ml_metrics["RMSE"]) / physics_rmse * 100
            if physics_rmse > 0
            else float("nan")
        )

        filas.append(
            {
                "held_out_gp": gp,
                "model": model_name,
                "test_rows": int(len(y_test)),
                "physics_MAE": physics_metrics["MAE"],
                "physics_RMSE": physics_rmse,
                "ml_MAE": ml_metrics["MAE"],
                "ml_RMSE": ml_metrics["RMSE"],
                "ml_R2": ml_metrics["R2"],
                "rmse_improvement_pct": rmse_improvement,
            }
        )

    if not filas:
        return pd.DataFrame(columns=LOGO_COLUMNS)
    return pd.DataFrame(filas, columns=LOGO_COLUMNS)
