"""Funciones de procesado de datos para el pipeline de telemetria F1."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import tsfel

from src import config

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

TELEMETRY_COLUMNS = [
    "Time",
    "SessionTime",
    "Date",
    "Speed",
    "RPM",
    "Throttle",
    "Brake",
    "DRS",
    "nGear",
    "X",
    "Y",
    "Distance",
]


def es_vuelta_limpia(lap_row: pd.Series, clean_track_status: str) -> bool:
    """Comprueba si una vuelta cumple las reglas de limpieza del proyecto.

    Recibe:
        lap_row: Fila con los metadatos de una vuelta.
        clean_track_status: Cadena de texto asociada a `clean_track_status`.

    Devuelve:
        Un valor booleano con el resultado.
    """
    is_accurate = bool(lap_row.get("IsAccurate", True))
    has_no_pit = pd.isna(lap_row.get("PitInTime")) and pd.isna(
        lap_row.get("PitOutTime")
    )
    is_not_deleted = not bool(lap_row.get("Deleted", False))
    track_status = str(lap_row.get("TrackStatus", clean_track_status))
    has_green_flag = track_status == str(clean_track_status)

    return is_accurate and has_no_pit and is_not_deleted and has_green_flag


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


def anadir_columna_objetivo(
    lap_data: pd.DataFrame, sample_rate_hz: int, target_seconds: int
) -> pd.DataFrame:
    """Anade y_delta_d_1s como distancia recorrida en los siguientes segundos.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.
        target_seconds: Numero de segundos hacia delante usados para el objetivo.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    rows_ahead = int(sample_rate_hz * target_seconds)
    data_with_target = lap_data.copy()
    data_with_target["y_delta_d_1s"] = (
        data_with_target["Distance"].shift(-rows_ahead) - data_with_target["Distance"]
    )
    return data_with_target


def anadir_variables_fisicas(
    lap_data: pd.DataFrame, sample_rate_hz: int
) -> pd.DataFrame:
    """Anade variables fisicas simples a partir de velocidad y trayectoria.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    data_with_features = lap_data.copy()

    speed_meters_per_second = data_with_features["Speed"] / 3.6
    data_with_features["Acceleration"] = speed_meters_per_second.diff() * sample_rate_hz

    delta_x = data_with_features["X"].diff()
    delta_y = data_with_features["Y"].diff()
    angle = np.arctan2(delta_y, delta_x)
    data_with_features["AngleChange"] = angle.diff().abs()

    data_with_features["Acceleration"] = data_with_features["Acceleration"].fillna(0.0)
    data_with_features["AngleChange"] = data_with_features["AngleChange"].fillna(0.0)
    return data_with_features


def anadir_variables_ventana_movil(
    lap_data: pd.DataFrame,
    sample_rate_hz: int,
    window_seconds: int,
) -> pd.DataFrame:
    """Anade estadisticos rolling para resumir el contexto reciente.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.
        window_seconds: Tamano de la ventana temporal en segundos.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    data_with_rolling = lap_data.copy()
    window_size = int(sample_rate_hz * window_seconds)

    continuous_signals = ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]
    discrete_signals = ["Brake", "DRS", "nGear"]

    for signal_name in continuous_signals:
        if signal_name not in data_with_rolling.columns:
            continue

        rolling_window = data_with_rolling[signal_name].rolling(
            window=window_size,
            min_periods=window_size,
        )
        data_with_rolling[f"{signal_name}_mean"] = rolling_window.mean()
        data_with_rolling[f"{signal_name}_std"] = rolling_window.std()
        data_with_rolling[f"{signal_name}_min"] = rolling_window.min()
        data_with_rolling[f"{signal_name}_max"] = rolling_window.max()

    for signal_name in discrete_signals:
        if signal_name not in data_with_rolling.columns:
            continue

        rolling_window = data_with_rolling[signal_name].rolling(
            window=window_size,
            min_periods=window_size,
        )
        data_with_rolling[f"{signal_name}_mean"] = rolling_window.mean()

    return data_with_rolling.ffill().fillna(0)


def obtener_columnas_entrada_tsfel(lap_data: pd.DataFrame) -> list[str]:
    """Devuelve las columnas de entrada TSFEL que existen en la vuelta.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    return [
        column for column in config.TSFEL_INPUT_COLUMNS if column in lap_data.columns
    ]


def preparar_tabla_entrada_tsfel(
    lap_data: pd.DataFrame, input_columns: list[str]
) -> pd.DataFrame:
    """Limpia la entrada que se envia a TSFEL.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        input_columns: Columnas que se usan como entrada para TSFEL.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    tsfel_input = lap_data[input_columns].copy()
    tsfel_input = tsfel_input.replace([np.inf, -np.inf], np.nan)
    tsfel_input = tsfel_input.apply(pd.to_numeric, errors="coerce")
    return tsfel_input.ffill().bfill().fillna(0.0)


def filtrar_columnas_tsfel_seleccionadas(
    tsfel_data: pd.DataFrame,
    selected_features: list[str] | None,
) -> pd.DataFrame:
    """Conserva solo las columnas TSFEL seleccionadas si hay una lista dada.

    Recibe:
        tsfel_data: DataFrame con variables TSFEL ya calculadas.
        selected_features: Lista opcional de variables TSFEL ya seleccionadas.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if selected_features is None:
        return tsfel_data

    selected_columns = [
        column for column in selected_features if column in tsfel_data.columns
    ]
    return tsfel_data[selected_columns]


def _filtrar_configuracion_tsfel_a_variables_seleccionadas(
    config_by_domain: dict,
    selected_features: list[str] | None,
) -> dict:
    """Filtra la configuracion TSFEL para calcular solo las variables seleccionadas.

    Recibe:
        config_by_domain: Configuracion de TSFEL agrupada por dominios.
        selected_features: Lista opcional de variables TSFEL ya seleccionadas.

    Devuelve:
        Un diccionario con los datos generados.
    """
    if selected_features is None:
        return config_by_domain

    statistical_config = config_by_domain.get("statistical")
    if not statistical_config:
        return config_by_domain

    required_feature_names: set[str] = set()

    for column_name in selected_features:
        if "_" not in column_name:
            continue

        feature_suffix = column_name.split("_", 1)[1]
        for feature_name in statistical_config:
            if feature_suffix == feature_name or feature_suffix.startswith(
                f"{feature_name}_"
            ):
                required_feature_names.add(feature_name)
                break

    if not required_feature_names:
        return config_by_domain

    return {
        "statistical": {
            feature_name: feature_settings
            for feature_name, feature_settings in statistical_config.items()
            if feature_name in required_feature_names
        }
    }


def extraer_variables_tsfel_por_vuelta(
    lap_data: pd.DataFrame,
    selected_features: list[str] | None = None,
    feature_config: dict | None = None,
) -> pd.DataFrame:
    """Extrae variables TSFEL de una vuelta y las alinea con sus filas originales.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        selected_features: Lista opcional de variables TSFEL ya seleccionadas.
        feature_config: Configuracion de TSFEL que define que estadisticos calcular.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    window_size = int(config.SAMPLE_RATE_HZ * config.TSFEL_WINDOW_SECONDS)
    step_size = int(config.TSFEL_STEP)

    if len(lap_data) < window_size:
        return pd.DataFrame(index=lap_data.index)

    input_columns = obtener_columnas_entrada_tsfel(lap_data)
    if not input_columns:
        return pd.DataFrame(index=lap_data.index)

    tsfel_input = preparar_tabla_entrada_tsfel(lap_data, input_columns)
    tsfel_config = feature_config or tsfel.get_features_by_domain("statistical")
    filtered_tsfel_config = _filtrar_configuracion_tsfel_a_variables_seleccionadas(
        tsfel_config, selected_features
    )
    overlap = 1 - (step_size / window_size)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Precision loss occurred in moment calculation due to catastrophic cancellation.*",
            category=RuntimeWarning,
        )
        tsfel_data = tsfel.time_series_features_extractor(
            filtered_tsfel_config,
            tsfel_input,
            fs=config.SAMPLE_RATE_HZ,
            window_size=window_size,
            step=step_size,
            overlap=overlap,
            n_jobs=None,
            verbose=0,
        )

    if tsfel_data.empty:
        return pd.DataFrame(index=lap_data.index)

    aligned_index = lap_data.index[
        window_size - 1 : window_size - 1 + step_size * len(tsfel_data) : step_size
    ]
    tsfel_data.index = aligned_index
    return filtrar_columnas_tsfel_seleccionadas(tsfel_data, selected_features)
