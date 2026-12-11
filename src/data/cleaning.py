"""Normalizaciones de tipos/valores faltantes, reglas de vuelta limpia y merge meteorologico."""

from __future__ import annotations

import pandas as pd


def es_vuelta_limpia(lap_row: pd.Series, clean_track_status: str) -> bool:
    """Comprueba si una vuelta cumple las reglas de limpieza del proyecto.

    Por que: descartamos vueltas con safety car, bandera roja, pit-in/out o
    marcadas como imprecisas. Su dinamica no es la del ritmo de carrera, asi
    que entrenar con ellas degrada el modelo.
    """
    # Defaults conservadores: si faltan IsAccurate o TrackStatus no podemos garantizar
    # que la vuelta sea de ritmo de carrera, asi que la descartamos en vez de aceptarla.
    is_accurate = bool(lap_row.get("IsAccurate", False))
    has_no_pit = pd.isna(lap_row.get("PitInTime")) and pd.isna(
        lap_row.get("PitOutTime")
    )
    is_not_deleted = not bool(lap_row.get("Deleted", False))
    track_status = str(lap_row.get("TrackStatus", ""))
    has_green_flag = track_status == str(clean_track_status)

    return is_accurate and has_no_pit and is_not_deleted and has_green_flag


POSITION_COLUMNS = ["X", "Y"]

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
    if weather_data.empty:
        return lap_data

    available_weather_columns = [
        column for column in WEATHER_COLUMNS if column in weather_data.columns
    ]
    if "Time" not in available_weather_columns or "Time" not in lap_data.columns:
        return lap_data

    lap_data_sorted = lap_data.sort_values("Time").copy()
    weather_data_sorted = (
        weather_data[available_weather_columns].sort_values("Time").copy()
    )
    return pd.merge_asof(
        lap_data_sorted, weather_data_sorted, on="Time", direction="backward"
    )


def normalizar_serie_binaria(series: pd.Series) -> pd.Series:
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
    """Normaliza por dtype en lugar de globalmente: ffill solo en senales continuas, fillna(0) en discretas.

    `X` e `Y` conservan `NaN`: rellenarlas congelaria la posicion o fabricaria
    un `(0, 0)` en los tramos sin /location (ver `quality_position_stale`).
    """
    normalized_data = data.copy()

    continuous_signals = [
        "Speed",
        "RPM",
        "Throttle",
        "Distance",
        "Acceleration",
        "AngleChange",
        "AirTemp",
        "Humidity",
        "Pressure",
        "TrackTemp",
        "WindDirection",
        "WindSpeed",
    ]
    continuous_present = [
        column for column in continuous_signals if column in normalized_data.columns
    ]
    if continuous_present:
        normalized_data[continuous_present] = normalized_data[
            continuous_present
        ].ffill()

    if "Rainfall" in normalized_data.columns:
        normalized_data["Rainfall"] = normalizar_serie_binaria(
            normalized_data["Rainfall"]
        )

    numeric_columns = normalized_data.select_dtypes(include=["number"]).columns
    numeric_columns = numeric_columns.difference(POSITION_COLUMNS, sort=False)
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
