"""Validacion cruzada agrupada por vuelta (GroupKFold)."""

from __future__ import annotations

import gc

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import config
from src.train.data_loading import (
    cargar_tabla_division,
    construir_folds_groupkfold,
    muestrear_vueltas_por_ano,
)
from src.train.models import (
    DEFAULT_MODEL_NAMES,
    calcular_metricas,
    construir_modelo_por_nombre,
)
from src.train.preprocessing import preparar_variables


def validar_con_folds_agrupados(
    train_metadata: pd.DataFrame,
    training_columns: list[str],
    solo_calidad_limpia: bool = False,
) -> pd.DataFrame:
    """Valida modelos con GroupKFold agrupado por LapUID."""
    n_splits = config.train.cv_n_splits
    cv_laps, cv_rows = muestrear_vueltas_por_ano(
        train_metadata, config.train.cv_max_rows, "cv"
    )
    print(f"CV: {len(cv_laps)} vueltas, ~{cv_rows:,} filas, {n_splits} folds")

    cv_data = cargar_tabla_division(
        cv_laps,
        training_columns,
        solo_calidad_limpia=solo_calidad_limpia,
    )
    if cv_data.empty:
        print("No hay datos para CV.")
        return pd.DataFrame()

    folds = construir_folds_groupkfold(cv_data, n_splits)
    if not folds:
        print("No hay suficientes vueltas para CV agrupada.")
        return pd.DataFrame()

    fold_results: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
        print(
            f"  Fold {fold_idx}/{n_splits} "
            f"({len(train_idx):,} train, {len(val_idx):,} val)"
        )
        x_ft, x_fv, y_ft, y_fv, _ = preparar_variables(
            cv_data.iloc[train_idx].copy(), cv_data.iloc[val_idx].copy()
        )

        scaler = StandardScaler(copy=False)
        x_ft_sc = scaler.fit_transform(x_ft)
        x_fv_sc = scaler.transform(x_fv)

        for name in DEFAULT_MODEL_NAMES:
            model = construir_modelo_por_nombre(name, train_rows=len(x_ft))
            model.fit(x_ft_sc, y_ft)
            y_pred = model.predict(x_fv_sc)
            metrics = calcular_metricas(y_fv, y_pred)
            metrics.update({"model": name, "fold": fold_idx})
            fold_results.append(metrics)

        del x_ft, x_fv, x_ft_sc, x_fv_sc
        gc.collect()

    del cv_data
    gc.collect()
    return pd.DataFrame(fold_results)
