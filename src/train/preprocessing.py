"""Preprocesado comun para entrenamiento y scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config

CATEGORICAL_COLUMNS = ["GP", "Driver", "Team", "Compound", "FreshTyre"]
PREDICTION_INFO_COLUMNS = ["LapUID", "Year", "GP", "Driver", "LapNumber", "SampleInLap"]
DROP_COLUMNS = ["Time", "SessionTime", "Date"]


def normalizar_tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza comun para entrenamiento y scoring por lotes."""
    df = df.replace([np.inf, -np.inf], np.nan)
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
        # Union previa para que test no genere columnas fantasma tras get_dummies.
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


def preparar_variables(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Prepara features, target y metadatos para train y test."""
    drop_cols = ["LapUID", config.train.target_column]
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
