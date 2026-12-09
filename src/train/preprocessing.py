"""Preprocesado comun para entrenamiento y scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any

from src.config import config
from src.data.quality import COLUMNAS_CALIDAD_DATOS

CATEGORICAL_COLUMNS = ["GP", "Driver", "Team", "Compound", "FreshTyre"]
PREDICTION_INFO_COLUMNS = ["LapUID", "Year", "GP", "Driver", "LapNumber", "SampleInLap"]
DROP_COLUMNS = [
    "Time",
    "SessionTime",
    "Date",
    "ElapsedTime",
    "SampleInLap",
    "Distance",
    "X",
    "Y",
    "y_physics_baseline",
    "y_speed_next",
    *COLUMNAS_CALIDAD_DATOS,
]


def normalizar_tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza comun para entrenamiento y scoring por lotes."""
    df = df.replace([np.inf, -np.inf], np.nan)
    if config.train.target_column in df.columns:
        df = df.dropna(subset=[config.train.target_column]).copy()

    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype("int8")

    # Downcast para reducir memoria con datasets grandes y muchas features TSFEL.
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


def codificar_categoricas(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Codifica categoricas con OHE y alinea test a train."""
    use_cat = [col for col in CATEGORICAL_COLUMNS if col in train_features.columns]

    for col in use_cat:
        train_vals = train_features[col].astype("string").fillna("Unknown")
        test_vals = test_features[col].astype("string").fillna("Unknown")
        cats = pd.Index(train_vals.unique())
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


def _columnas_a_descartar(drop_extra: list[str] | None = None) -> list[str]:
    return [
        "LapUID",
        config.train.target_column,
        *DROP_COLUMNS,
        *(drop_extra or []),
    ]


def preparar_variables(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    drop_extra: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Prepara features, target y metadatos para train y test."""
    drop_cols = _columnas_a_descartar(drop_extra)
    train_feat = train_data.drop(
        columns=[col for col in drop_cols if col in train_data.columns]
    )
    test_feat = test_data.drop(
        columns=[col for col in drop_cols if col in test_data.columns]
    )

    y_train = train_data[config.train.target_column].astype("float32")
    y_test = test_data[config.train.target_column].astype("float32")

    enc_train, enc_test = codificar_categoricas(train_feat, test_feat)
    info_cols = [col for col in PREDICTION_INFO_COLUMNS if col in test_data.columns]
    return enc_train, enc_test, y_train, y_test, test_data[info_cols].copy()


def construir_contrato_features(
    train_data: pd.DataFrame,
    encoded_train: pd.DataFrame,
    drop_extra: list[str] | None = None,
) -> dict[str, Any]:
    """Extrae metadatos de la matriz OHE para replicarla en inferencia (contrato)."""
    drop_cols = _columnas_a_descartar(drop_extra)

    # Las columnas de entrenamiento son las que recibe el df crudo restando las
    # que se dropean en preparar_variables: ni tiempos ni flags de calidad pueden
    # colarse en la matriz de features.
    training_columns = [col for col in train_data.columns if col not in drop_cols]

    use_cat = [
        col
        for col in CATEGORICAL_COLUMNS
        if col in train_data.columns and col not in drop_cols
    ]
    categorical_categories = {}

    for col in use_cat:
        vals = train_data[col].astype("string").fillna("Unknown")
        categorical_categories[col] = pd.Index(vals.unique()).tolist()

    return {
        "target_column": config.train.target_column,
        "training_columns": training_columns,
        "categorical_columns": use_cat,
        "categorical_categories": categorical_categories,
        "encoded_feature_order": encoded_train.columns.tolist(),
        "drop_columns": drop_cols,
        "preprocessing_drop_columns": DROP_COLUMNS,
    }


def reconstruir_matriz_features(
    raw: pd.DataFrame,
    contrato: dict[str, Any],
) -> pd.DataFrame:
    """Aplica el contrato a datos crudos para forzar la matriz OHE exacta del train."""
    df = normalizar_tabla(raw.copy())

    # 1. Filtramos columnas usando la lista original antes del get_dummies
    df = df[[col for col in contrato["training_columns"] if col in df.columns]]

    # 2. Aplicamos categoricas forzando las categorias exactas del contrato
    for col in contrato["categorical_columns"]:
        if col in df.columns:
            vals = df[col].astype("string").fillna("Unknown")
            cats = contrato["categorical_categories"][col]
            df[col] = pd.Categorical(vals, categories=cats)

    # 3. get_dummies
    df_encoded = pd.get_dummies(
        df, columns=contrato["categorical_columns"], drop_first=False, dtype=np.int8
    )

    # 4. Forzamos el orden y columnas exactas. Las nuevas se ignoran, las ausentes -> 0.
    return df_encoded.reindex(columns=contrato["encoded_feature_order"], fill_value=0)
