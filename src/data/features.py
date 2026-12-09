"""Funciones que anaden columnas a una vuelta: target, fisicas, rolling y TSFEL.

Las funciones TSFEL conservan su logica original y solo se mueven aqui para
agrupar todas las features bajo un unico modulo.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import tsfel

from src.config import config


def _aceleracion_torricelli(speed_mps: pd.Series, grid_step_meters: float) -> pd.Series:
    """Aceleracion longitudinal causal desde v^2 = v0^2 + 2 a ds."""
    return (speed_mps**2 - speed_mps.shift(1) ** 2) / (2.0 * grid_step_meters)


def anadir_variables_fisicas(
    lap_data: pd.DataFrame, grid_step_meters: float | None = None
) -> pd.DataFrame:
    """Anade aceleracion, cambio de rumbo y aceleracion lateral a una vuelta.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta en malla espacial.
        grid_step_meters: Separacion espacial entre muestras consecutivas.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    ds = float(
        grid_step_meters
        if grid_step_meters is not None
        else config.signal.grid_step_meters
    )
    data_with_features = lap_data.copy()

    speed_meters_per_second = data_with_features["Speed"] / 3.6
    data_with_features["Acceleration"] = _aceleracion_torricelli(
        speed_meters_per_second, ds
    )

    delta_x = data_with_features["X"].diff()
    delta_y = data_with_features["Y"].diff()
    angle = np.arctan2(delta_y, delta_x)
    # Envolvemos la diferencia a [-pi, pi]: sin esto, cruzar +-180 deg de rumbo
    # (p.ej. -179 -> +179, giro real de 2 deg) produciria un salto espurio de ~358 deg.
    angle_diff = (angle.diff() + np.pi) % (2 * np.pi) - np.pi
    data_with_features["AngleChange"] = angle_diff.abs()

    data_with_features["Acceleration"] = data_with_features["Acceleration"].fillna(0.0)
    data_with_features["AngleChange"] = data_with_features["AngleChange"].fillna(0.0)

    if "Curvature" in data_with_features.columns:
        curvature = (
            pd.to_numeric(data_with_features["Curvature"], errors="coerce")
            .abs()
            .fillna(0.0)
        )
        data_with_features["LateralAcceleration"] = (
            speed_meters_per_second**2 * curvature
        )
    else:
        data_with_features["LateralAcceleration"] = 0.0
    return data_with_features


def anadir_columna_objetivo(
    lap_data: pd.DataFrame,
    grid_step_meters: float | None = None,
    horizon_meters: float | None = None,
) -> pd.DataFrame:
    """Anade el target hibrido: residuo de velocidad frente a la fisica Torricelli.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        grid_step_meters: Separacion espacial entre muestras consecutivas.
        horizon_meters: Horizonte espacial de prediccion en metros.

    Devuelve:
        Un `DataFrame` con `y_physics_baseline`, `y_speed_next` y el residuo.
    """
    ds = float(
        grid_step_meters
        if grid_step_meters is not None
        else config.signal.grid_step_meters
    )
    horizon = float(
        horizon_meters if horizon_meters is not None else config.signal.horizon_meters
    )
    steps_ahead = max(1, int(round(horizon / ds)))
    effective_horizon = steps_ahead * ds

    data_with_target = lap_data.copy()
    speed_now = data_with_target["Speed"] / 3.6
    if "Acceleration" in data_with_target.columns:
        longitudinal_acceleration = data_with_target["Acceleration"]
    else:
        longitudinal_acceleration = _aceleracion_torricelli(speed_now, ds).fillna(0.0)

    speed_physics = np.sqrt(
        np.maximum(
            0.0, speed_now**2 + 2.0 * longitudinal_acceleration * effective_horizon
        )
    )
    speed_next = speed_now.shift(-steps_ahead)

    data_with_target["y_physics_baseline"] = speed_physics
    data_with_target["y_speed_next"] = speed_next
    data_with_target["y_speed_residual_mps"] = speed_next - speed_physics
    return data_with_target


def anadir_variables_ventana_movil(
    lap_data: pd.DataFrame,
    window_steps: int | None = None,
) -> pd.DataFrame:
    """min_periods=1 para evitar perder las primeras muestras de la vuelta; sin drop para conservar el indice original."""
    data_with_rolling = lap_data.copy()
    window_size = int(
        window_steps if window_steps is not None else config.signal.rolling_window_steps
    )

    continuous_signals = [
        "Speed",
        "Throttle",
        "RPM",
        "Acceleration",
        "AngleChange",
        "LateralAcceleration",
    ]
    discrete_signals = ["Brake", "DRS", "nGear"]
    rolling_columns: list[str] = []

    for signal_name in continuous_signals:
        if signal_name not in data_with_rolling.columns:
            continue

        rolling_window = data_with_rolling[signal_name].rolling(
            window=window_size,
            min_periods=1,
        )
        data_with_rolling[f"{signal_name}_mean"] = rolling_window.mean()
        data_with_rolling[f"{signal_name}_std"] = rolling_window.std()
        data_with_rolling[f"{signal_name}_min"] = rolling_window.min()
        data_with_rolling[f"{signal_name}_max"] = rolling_window.max()
        rolling_columns.extend(
            f"{signal_name}_{stat}" for stat in ("mean", "std", "min", "max")
        )

    for signal_name in discrete_signals:
        if signal_name not in data_with_rolling.columns:
            continue

        col_name = f"{signal_name}_mean"
        data_with_rolling[col_name] = (
            data_with_rolling[signal_name]
            .rolling(window=window_size, min_periods=1)
            .mean()
        )
        rolling_columns.append(col_name)

    # Solo ffill sobre columnas rolling: nunca propagar el target ni canales crudos.
    if rolling_columns:
        data_with_rolling[rolling_columns] = data_with_rolling[rolling_columns].ffill()
    return data_with_rolling


def obtener_columnas_entrada_tsfel(lap_data: pd.DataFrame) -> list[str]:
    """Devuelve las columnas de entrada TSFEL que existen en la vuelta.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    return [
        column for column in config.tsfel.input_columns if column in lap_data.columns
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
    return tsfel_input.ffill().fillna(0.0)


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
    window_size = max(
        2,
        int(round(config.tsfel.window_meters / config.signal.grid_step_meters)),
    )
    step_size = int(config.tsfel.step)
    spatial_frequency = 1.0 / config.signal.grid_step_meters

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
            fs=spatial_frequency,
            window_size=window_size,
            step=step_size,
            overlap=overlap,
            n_jobs=1,
            verbose=0,
        )

    if tsfel_data.empty:
        return pd.DataFrame(index=lap_data.index)

    aligned_index = lap_data.index[
        window_size - 1 : window_size - 1 + step_size * len(tsfel_data) : step_size
    ]
    assert len(aligned_index) == len(tsfel_data), (
        "Alineamiento TSFEL truncado: revisar window_size/step_size "
        f"(esperado {len(tsfel_data)}, obtenido {len(aligned_index)})."
    )
    tsfel_data.index = aligned_index
    return filtrar_columnas_tsfel_seleccionadas(tsfel_data, selected_features)
