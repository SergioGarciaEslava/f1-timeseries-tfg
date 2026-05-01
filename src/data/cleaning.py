"""Normalizaciones de tipos/valores faltantes y merge meteorologico."""

from __future__ import annotations

import pandas as pd

WEATHER_COLUMNS = [
    "Time",
    "AirTemp",
    "Humidity",
    "Pressure",
    "Rainfall",
    "TrackTemp",
    "WindDirection",
    "WindSpeed",
]


def unir_meteorologia_en_vuelta(
    lap_data: pd.DataFrame, weather_data: pd.DataFrame
) -> pd.DataFrame:
    """Anade a cada fila la muestra meteorologica anterior mas cercana.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        weather_data: DataFrame con las muestras meteorologicas de la sesion.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if weather_data.empty:
        return lap_data

    available_weather_columns = [
        column for column in WEATHER_COLUMNS if column in weather_data.columns
    ]
    if "Time" not in available_weather_columns:
        return lap_data

    lap_data_sorted = lap_data.sort_values("Time").copy()
    weather_data_sorted = (
        weather_data[available_weather_columns].sort_values("Time").copy()
    )
    return pd.merge_asof(
        lap_data_sorted, weather_data_sorted, on="Time", direction="backward"
    )


def normalizar_serie_binaria(series: pd.Series) -> pd.Series:
    """Normaliza una serie binaria admitiendo texto, booleanos, numeros y nulos.

    Recibe:
        series: Serie que se quiere normalizar o transformar.

    Devuelve:
        Una `Series` con el resultado calculado.
    """
    text_map = {
        "1": 1,
        "true": 1,
        "yes": 1,
        "y": 1,
        "t": 1,
        "0": 0,
        "false": 0,
        "no": 0,
        "n": 0,
        "f": 0,
        "": 0,
    }

    text_values = series.astype("string").str.strip().str.lower()
    mapped_values = text_values.map(text_map)

    numeric_values = pd.to_numeric(series, errors="coerce")
    fallback_values = (numeric_values.fillna(0) != 0).astype("int8")

    return mapped_values.fillna(fallback_values).astype("int8")


def normalizar_tipos_y_valores_faltantes(data: pd.DataFrame) -> pd.DataFrame:
    """Rellena ausentes sin mezclar tipos incompatibles.

    Recibe:
        data: DataFrame con los datos que se quieren procesar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    normalized_data = data.copy().ffill()

    if "Rainfall" in normalized_data.columns:
        normalized_data["Rainfall"] = normalizar_serie_binaria(
            normalized_data["Rainfall"]
        )

    numeric_columns = normalized_data.select_dtypes(include=["number"]).columns
    if len(numeric_columns) > 0:
        normalized_data[numeric_columns] = normalized_data[numeric_columns].fillna(0)

    object_columns = normalized_data.select_dtypes(include=["object"]).columns
    for column_name in object_columns:
        normalized_data[column_name] = normalized_data[column_name].fillna("Unknown")

    bool_columns = normalized_data.select_dtypes(include=["bool"]).columns
    for column_name in bool_columns:
        normalized_data[column_name] = (
            normalized_data[column_name].fillna(False).astype("int8")
        )

    return normalized_data
