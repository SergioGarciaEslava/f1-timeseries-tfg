"""Funciones que anaden columnas a una vuelta: target, fisicas, rolling y TSFEL.

Las funciones TSFEL conservan su logica original y solo se mueven aqui para
agrupar todas las features bajo un unico modulo.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from functools import lru_cache
import inspect
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import scipy.stats as scipy_stats
import tsfel
from tsfel.feature_extraction.calc_features import load_combined_feature_modules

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


def obtener_columnas_entrada_tsfel(
    lap_data: pd.DataFrame, input_columns: list[str] | None = None
) -> list[str]:
    """Devuelve las columnas de entrada TSFEL que existen en la vuelta.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        input_columns: Candidatas; por defecto `config.tsfel.input_columns`.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    candidates = config.tsfel.input_columns if input_columns is None else input_columns
    return [column for column in candidates if column in lap_data.columns]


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


@lru_cache(maxsize=1)
def _obtener_config_tsfel_estadistica() -> dict:
    """Devuelve y cachea la configuracion estandar del dominio statistical."""
    return tsfel.get_features_by_domain("statistical")


@lru_cache(maxsize=1)
def _obtener_funciones_tsfel() -> dict:
    """Carga una sola vez el registro de funciones de TSFEL."""
    return load_combined_feature_modules(None)


def _normalizar_parametros_tsfel(raw_params, spatial_frequency: float) -> dict:
    """Copia y resuelve los parametros de una feature TSFEL sin mutar el config."""
    if not raw_params or not isinstance(raw_params, dict):
        return {}
    params = dict(raw_params)
    if "fs" in params:
        params["fs"] = spatial_frequency
    return params


def _parsear_percentiles(raw_percentile) -> list[float]:
    """Convierte el parametro percentile de TSFEL (str, numero o lista) a lista de floats."""
    parsed = (
        ast.literal_eval(raw_percentile)
        if isinstance(raw_percentile, str)
        else raw_percentile
    )
    if isinstance(parsed, (int, float)):
        return [float(parsed)]
    return [float(value) for value in parsed]


@lru_cache(maxsize=None)
def _firma_funcion_tsfel(func_name: str) -> inspect.Signature:
    """Firma de la funcion TSFEL (cacheada por nombre)."""
    return inspect.signature(_obtener_funciones_tsfel()[func_name])


def _resolver_parametros_tsfel(func_name: str, params: dict) -> dict:
    """Valida `params` contra la firma de TSFEL y devuelve los argumentos con defaults.

    Lanza `TypeError` igual que TSFEL si sobra o falta un parametro (p. ej.
    `average_power` sin `fs`).
    """
    bound = _firma_funcion_tsfel(func_name).bind(None, **params)
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    arguments.pop(next(iter(arguments)))  # la senal
    return arguments


def _agrupar_features_tsfel_por_senal(
    config_by_domain: dict,
    input_columns: list[str],
    selected_features: list[str] | None,
) -> dict[str, list[tuple[str, dict]]]:
    """Determina exactamente que features TSFEL calcular para cada senal."""
    active_features: list[tuple[str, dict]] = []
    for domain_config in config_by_domain.values():
        if not isinstance(domain_config, dict):
            continue
        for feature_name, feature_meta in domain_config.items():
            if isinstance(feature_meta, dict) and feature_meta.get("use") == "yes":
                active_features.append((feature_name, feature_meta))

    if selected_features is None:
        return {signal: list(active_features) for signal in input_columns}

    if not selected_features:
        return {}

    meta_by_name = dict(active_features)
    # Ordenamos senales por longitud descendente para soportar nombres con "_".
    ordered_signals = sorted(input_columns, key=len, reverse=True)
    ordered_feature_names = sorted(meta_by_name.keys(), key=len, reverse=True)

    required_by_signal: dict[str, list[str]] = {}
    unknown_features: list[str] = []
    for column_name in selected_features:
        matched_signal = next(
            (
                signal
                for signal in ordered_signals
                if column_name.startswith(f"{signal}_")
            ),
            None,
        )
        suffix = column_name[len(matched_signal) + 1 :] if matched_signal else ""
        matched_feature = next(
            (
                feature_name
                for feature_name in ordered_feature_names
                if suffix == feature_name or suffix.startswith(f"{feature_name}_")
            ),
            None,
        )
        if matched_signal is None or matched_feature is None:
            unknown_features.append(column_name)
            continue
        signal_list = required_by_signal.setdefault(matched_signal, [])
        if matched_feature not in signal_list:
            signal_list.append(matched_feature)

    if unknown_features:
        raise ValueError(
            "Features TSFEL seleccionadas no reconocidas en la configuracion de TSFEL "
            f"o sin senal de entrada {input_columns}: {unknown_features}"
        )

    return {
        signal: [(fname, meta_by_name[fname]) for fname in fnames]
        for signal, fnames in required_by_signal.items()
    }


def _ecdf_vectorizada(windows: np.ndarray, args: dict, _cache: dict) -> list:
    """ECDF de TSFEL: solo depende del tamano de ventana, no de los valores."""
    n_windows, window_size = windows.shape
    y_ecdf = np.arange(1, window_size + 1, dtype=float) / window_size
    n_out = min(window_size, int(args["d"]))
    return [np.full(n_windows, y_ecdf[idx], dtype=float) for idx in range(n_out)]


def _ecdf_percentil_vectorizada(
    windows: np.ndarray, args: dict, cache: dict, count: bool
) -> np.ndarray | list | None:
    """ECDF Percentile / Percentile Count de TSFEL sobre todas las ventanas."""
    if args["percentile"] is None:
        return None  # TSFEL resuelve su propio default: camino generico
    percentiles = _parsear_percentiles(args["percentile"])
    window_size = windows.shape[1]
    y_ecdf = np.arange(1, window_size + 1, dtype=float) / window_size
    masks = [y_ecdf <= percentile for percentile in percentiles]
    if any(not mask.any() for mask in masks):
        return None
    if "is_const" not in cache:
        cache["is_const"] = np.sum(np.diff(windows, axis=1), axis=1) == 0
    is_const = cache["is_const"]

    if count:
        values = [
            np.where(is_const, windows[:, 0], float(np.count_nonzero(mask)))
            for mask in masks
        ]
    else:
        if "sorted" not in cache:
            cache["sorted"] = np.sort(windows, axis=1)
        x_sorted = cache["sorted"]
        values = [
            np.where(is_const, windows[:, 0], x_sorted[:, mask].max(axis=1))
            for mask in masks
        ]
    return values[0] if len(values) == 1 else values


def _rango_intercuartilico(windows: np.ndarray) -> np.ndarray:
    q75, q25 = np.percentile(windows, [75, 25], axis=1)
    return q75 - q25


def _desviacion_absoluta_media(windows: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(windows - np.mean(windows, axis=1, keepdims=True)), axis=1)


# Equivalentes vectorizados (todas las ventanas a la vez) de funciones TSFEL.
# Firma: (ventanas, argumentos resueltos, cache por senal) -> vector, lista de
# vectores (salida tupla, columnas `_0.._n`) o None (usar camino generico).
# entropy e hist_mode no tienen version vectorizada: van al camino generico.
_VectorizadaTsfel = Callable[[np.ndarray, dict, dict], "np.ndarray | list | None"]
_VECTORIZADAS: dict[str, _VectorizadaTsfel] = {
    "abs_energy": lambda w, _a, _c: np.sum(np.abs(w) ** 2, axis=1),
    "average_power": lambda w, a, _c: np.sum(w**2, axis=1)
    / ((w.shape[1] - 1) / float(a["fs"])),
    "ecdf": _ecdf_vectorizada,
    "ecdf_percentile": lambda w, a, c: _ecdf_percentil_vectorizada(w, a, c, False),
    "ecdf_percentile_count": lambda w, a, c: _ecdf_percentil_vectorizada(w, a, c, True),
    "interq_range": lambda w, _a, _c: _rango_intercuartilico(w),
    "kurtosis": lambda w, _a, _c: scipy_stats.kurtosis(w, axis=1),
    "calc_max": lambda w, _a, _c: np.max(w, axis=1),
    "calc_mean": lambda w, _a, _c: np.mean(w, axis=1),
    "mean_abs_deviation": lambda w, _a, _c: _desviacion_absoluta_media(w),
    "calc_median": lambda w, _a, _c: np.median(w, axis=1),
    "median_abs_deviation": lambda w, _a, _c: scipy_stats.median_abs_deviation(
        w, axis=1, scale=1
    ),
    "calc_min": lambda w, _a, _c: np.min(w, axis=1),
    "pk_pk_distance": lambda w, _a, _c: np.abs(np.max(w, axis=1) - np.min(w, axis=1)),
    "rms": lambda w, _a, _c: np.sqrt(np.sum(w**2, axis=1) / w.shape[1]),
    "skewness": lambda w, _a, _c: scipy_stats.skew(w, axis=1),
    "calc_std": lambda w, _a, _c: np.std(w, axis=1),
    "calc_var": lambda w, _a, _c: np.var(w, axis=1),
}


def _evaluar_feature_tsfel_vectorizada(
    column_prefix: str,
    func_name: str,
    windows: np.ndarray,
    arguments: dict,
    cache: dict[str, np.ndarray],
) -> dict[str, np.ndarray] | None:
    """Evalua una feature TSFEL sobre todas las ventanas a la vez.

    Devuelve `{columna: vector}` o `None` si no hay version vectorizada (en cuyo
    caso se usa el camino generico).
    """
    vectorized = _VECTORIZADAS.get(func_name)
    if vectorized is None:
        return None
    result = vectorized(windows, arguments, cache)
    if result is None:
        return None
    if isinstance(result, list):
        return {f"{column_prefix}_{idx}": values for idx, values in enumerate(result)}
    return {column_prefix: result}


def _evaluar_feature_tsfel_generica(
    column_prefix: str,
    func_name: str,
    windows: np.ndarray,
    arguments: dict,
) -> dict[str, np.ndarray]:
    """Fallback directo sobre el registro de funciones de TSFEL sin exec/Pool."""
    feature_func = _obtener_funciones_tsfel()[func_name]
    raw_results = [feature_func(row, **arguments) for row in windows]
    first = raw_results[0]
    col = column_prefix

    if isinstance(first, tuple):
        width = len(first)
        matrix = np.empty((len(raw_results), width), dtype=float)
        for idx, res in enumerate(raw_results):
            matrix[idx] = np.zeros(width) if np.isnan(res[0]) else res
        return {f"{col}_{j}": matrix[:, j] for j in range(width)}

    # Algunas features (no estadisticas) devuelven {"names", "values"}. TSFEL
    # 0.2.0 nombra esas columnas con `names` y rellena con 0 las ventanas cuyo
    # primer valor es NaN; replicamos ese comportamiento.
    if isinstance(first, dict):
        names = list(first["names"])
        width = len(names)
        matrix = np.empty((len(raw_results), width), dtype=float)
        for idx, res in enumerate(raw_results):
            vals = res["values"]
            matrix[idx] = np.zeros(width) if np.isnan(vals[0]) else vals
        return {f"{col}_{name}": matrix[:, j] for j, name in enumerate(names)}

    return {col: np.asarray(raw_results, dtype=float)}


def extraer_variables_tsfel_por_vuelta(
    lap_data: pd.DataFrame,
    selected_features: list[str] | None = None,
    feature_config: dict | None = None,
    window_size: int | None = None,
    step_size: int | None = None,
    spatial_frequency: float | None = None,
    input_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Extrae variables TSFEL de una vuelta y las alinea con sus filas originales.

    Usa ventanas deslizantes NumPy y evaluacion vectorizada/directa sobre las
    funciones matematicas exactas de TSFEL, evitando el overhead por ventana de
    `tsfel.time_series_features_extractor` (`spawn` + `exec` + `pd.concat` O(W^2)).

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        selected_features: Lista opcional de variables TSFEL ya seleccionadas.
        feature_config: Configuracion de TSFEL que define que estadisticos calcular.
        window_size, step_size, spatial_frequency, input_columns: Parametros de
            ventana y senales; por defecto se leen de `config`. Pasarlos de forma
            explicita evita depender del `config` reimportado en workers `spawn`.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if window_size is None:
        window_size = max(
            2,
            int(round(config.tsfel.window_meters / config.signal.grid_step_meters)),
        )
    step_size = int(config.tsfel.step if step_size is None else step_size)
    if spatial_frequency is None:
        spatial_frequency = 1.0 / config.signal.grid_step_meters
    input_columns = obtener_columnas_entrada_tsfel(lap_data, input_columns)
    empty_result = pd.DataFrame(index=lap_data.index)

    n_windows = (len(lap_data) - window_size) // step_size + 1
    if n_windows <= 0 or not input_columns:
        return empty_result

    tsfel_input = preparar_tabla_entrada_tsfel(lap_data, input_columns)
    tsfel_config = (
        feature_config
        if feature_config is not None
        else _obtener_config_tsfel_estadistica()
    )
    features_by_signal = _agrupar_features_tsfel_por_senal(
        tsfel_config, input_columns, selected_features
    )
    if not features_by_signal:
        return empty_result

    aligned_index = lap_data.index[
        window_size - 1 : window_size - 1 + step_size * n_windows : step_size
    ]
    extracted: dict[str, np.ndarray] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Precision loss occurred in moment calculation due to catastrophic cancellation.*",
            category=RuntimeWarning,
        )
        for signal_name, signal_features in features_by_signal.items():
            signal_values = tsfel_input[signal_name].to_numpy(dtype=float)
            windows = sliding_window_view(signal_values, window_size)[::step_size]
            signal_cache: dict[str, np.ndarray] = {}
            for feature_name, feature_meta in signal_features:
                func_name = str(feature_meta["function"]).removeprefix("tsfel.")
                params = _normalizar_parametros_tsfel(
                    feature_meta.get("parameters"), spatial_frequency
                )
                arguments = _resolver_parametros_tsfel(func_name, params)
                column_prefix = f"{signal_name}_{feature_name}"
                cols = _evaluar_feature_tsfel_vectorizada(
                    column_prefix, func_name, windows, arguments, signal_cache
                )
                if cols is None:
                    cols = _evaluar_feature_tsfel_generica(
                        column_prefix, func_name, windows, arguments
                    )
                extracted.update(cols)

    tsfel_data = pd.DataFrame(extracted, index=aligned_index)
    tsfel_data = tsfel_data.reindex(sorted(tsfel_data.columns), axis=1)
    return filtrar_columnas_tsfel_seleccionadas(tsfel_data, selected_features)
