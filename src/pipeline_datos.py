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


def es_vuelta_limpia(fila_vuelta: pd.Series, estado_pista_limpio: str) -> bool:
    """Comprueba si una vuelta cumple las reglas de limpieza del proyecto.

    Recibe:
        fila_vuelta: Fila con los metadatos de una vuelta.
        estado_pista_limpio: Estado de pista que se considera valido para una vuelta limpia.

    Devuelve:
        Un valor booleano con el resultado.
    """
    es_precisa = bool(fila_vuelta.get("IsAccurate", True))
    no_tiene_pit = pd.isna(fila_vuelta.get("PitInTime")) and pd.isna(fila_vuelta.get("PitOutTime"))
    no_esta_borrada = not bool(fila_vuelta.get("Deleted", False))
    estado_pista = str(fila_vuelta.get("TrackStatus", estado_pista_limpio))
    tiene_bandera_verde = estado_pista == str(estado_pista_limpio)

    return es_precisa and no_tiene_pit and no_esta_borrada and tiene_bandera_verde


def unir_meteorologia_en_vuelta(datos_vuelta: pd.DataFrame, datos_meteorologia: pd.DataFrame) -> pd.DataFrame:
    """Anade a cada fila la muestra meteorologica anterior mas cercana.

    Recibe:
        datos_vuelta: DataFrame con las muestras de una vuelta.
        datos_meteorologia: DataFrame con las muestras meteorologicas de la sesion.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if datos_meteorologia.empty:
        return datos_vuelta

    columnas_meteorologicas = [columna for columna in WEATHER_COLUMNS if columna in datos_meteorologia.columns]
    if "Time" not in columnas_meteorologicas:
        return datos_vuelta

    datos_vuelta_ordenados = datos_vuelta.sort_values("Time").copy()
    datos_meteorologia_ordenados = datos_meteorologia[columnas_meteorologicas].sort_values("Time").copy()
    return pd.merge_asof(datos_vuelta_ordenados, datos_meteorologia_ordenados, on="Time", direction="backward")


def anadir_columna_objetivo(datos_vuelta: pd.DataFrame, sample_rate_hz: int, target_seconds: int) -> pd.DataFrame:
    """Anade y_delta_d_1s como distancia recorrida en los siguientes segundos.

    Recibe:
        datos_vuelta: DataFrame con las muestras de una vuelta.
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.
        target_seconds: Numero de segundos hacia delante usados para el objetivo.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    filas_hacia_delante = int(sample_rate_hz * target_seconds)
    datos_con_objetivo = datos_vuelta.copy()
    datos_con_objetivo["y_delta_d_1s"] = (
        datos_con_objetivo["Distance"].shift(-filas_hacia_delante) - datos_con_objetivo["Distance"]
    )
    return datos_con_objetivo


def anadir_variables_fisicas(datos_vuelta: pd.DataFrame, sample_rate_hz: int) -> pd.DataFrame:
    """Anade variables fisicas simples a partir de velocidad y trayectoria.

    Recibe:
        datos_vuelta: DataFrame con las muestras de una vuelta.
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    datos_con_variables = datos_vuelta.copy()

    velocidad_metros_segundo = datos_con_variables["Speed"] / 3.6
    datos_con_variables["Acceleration"] = velocidad_metros_segundo.diff() * sample_rate_hz

    delta_x = datos_con_variables["X"].diff()
    delta_y = datos_con_variables["Y"].diff()
    angulo = np.arctan2(delta_y, delta_x)
    datos_con_variables["AngleChange"] = angulo.diff().abs()

    datos_con_variables["Acceleration"] = datos_con_variables["Acceleration"].fillna(0.0)
    datos_con_variables["AngleChange"] = datos_con_variables["AngleChange"].fillna(0.0)
    return datos_con_variables


def anadir_variables_ventana_movil(
    datos_vuelta: pd.DataFrame,
    sample_rate_hz: int,
    window_seconds: int,
) -> pd.DataFrame:
    """Anade estadisticos rolling para resumir el contexto reciente.

    Recibe:
        datos_vuelta: DataFrame con las muestras de una vuelta.
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.
        window_seconds: Tamano de la ventana temporal en segundos.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    datos_con_ventana = datos_vuelta.copy()
    tamano_ventana = int(sample_rate_hz * window_seconds)

    senales_continuas = ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]
    senales_discretas = ["Brake", "DRS", "nGear"]

    for nombre_senal in senales_continuas:
        if nombre_senal not in datos_con_ventana.columns:
            continue

        ventana_movil = datos_con_ventana[nombre_senal].rolling(
            window=tamano_ventana,
            min_periods=tamano_ventana,
        )
        datos_con_ventana[f"{nombre_senal}_mean"] = ventana_movil.mean()
        datos_con_ventana[f"{nombre_senal}_std"] = ventana_movil.std()
        datos_con_ventana[f"{nombre_senal}_min"] = ventana_movil.min()
        datos_con_ventana[f"{nombre_senal}_max"] = ventana_movil.max()

    for nombre_senal in senales_discretas:
        if nombre_senal not in datos_con_ventana.columns:
            continue

        ventana_movil = datos_con_ventana[nombre_senal].rolling(
            window=tamano_ventana,
            min_periods=tamano_ventana,
        )
        datos_con_ventana[f"{nombre_senal}_mean"] = ventana_movil.mean()

    return datos_con_ventana.ffill().fillna(0)


def obtener_columnas_entrada_tsfel(lap_data: pd.DataFrame) -> list[str]:
    """Devuelve las columnas de entrada TSFEL que existen en la vuelta.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    return [column for column in config.TSFEL_INPUT_COLUMNS if column in lap_data.columns]


def preparar_tabla_entrada_tsfel(lap_data: pd.DataFrame, input_columns: list[str]) -> pd.DataFrame:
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

    selected_columns = [column for column in selected_features if column in tsfel_data.columns]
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
            if feature_suffix == feature_name or feature_suffix.startswith(f"{feature_name}_"):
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
    filtered_tsfel_config = _filtrar_configuracion_tsfel_a_variables_seleccionadas(tsfel_config, selected_features)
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
