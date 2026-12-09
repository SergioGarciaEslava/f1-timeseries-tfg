"""Remuestreo espacial uniforme de telemetria nativa de FastF1.

A diferencia de la v1 (1 Hz temporal), la v2 proyecta todas las senales sobre
una malla de distancia uniforme. Asi cada muestra representa un tramo fisico de
la pista y el objetivo puede expresarse en metros/segundo sobre un horizonte
espacial fijo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config
from src.data.quality import _normalizar_datetime_sin_zona, _segundos_entre_muestras

CONTINUOUS_CHANNELS = ["Speed", "RPM", "Throttle"]
POSITION_CHANNELS = ["X", "Y"]
DISCRETE_CHANNELS = {"Brake": "int8", "DRS": "int16", "nGear": "int8"}
ELAPSED_TIME_COLUMN = "ElapsedTime"
TELEMETRY_COLUMNS = [
    "Time",
    "Date",
    ELAPSED_TIME_COLUMN,
    "DeltaTime",
    "Distance",
    "Speed",
    "RPM",
    "Throttle",
    "Brake",
    "DRS",
    "nGear",
    "X",
    "Y",
    "quality_raw_gap",
    "SampleInLap",
]


def _tipo_temporal(series: pd.Series) -> str | None:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_timedelta64_dtype(series):
        return "timedelta"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return None


def _columna_temporal_valida(df: pd.DataFrame, min_valid: int = 1) -> str | None:
    """Devuelve Date o Time si existe con tipo temporal valido y suficientes no-nulos."""
    for candidate in ("Date", "Time"):
        if candidate not in df.columns:
            continue
        if _tipo_temporal(df[candidate]) is None:
            continue
        if int(df[candidate].notna().sum()) >= min_valid:
            return candidate
    return None


def _columna_temporal_compatible(
    car_data: pd.DataFrame, position_data: pd.DataFrame
) -> str | None:
    """Elige la columna temporal (Date preferido, luego Time) para el merge_asof."""
    for candidate in ("Date", "Time"):
        if candidate not in car_data.columns or candidate not in position_data.columns:
            continue
        left_type = _tipo_temporal(car_data[candidate])
        if left_type is None or left_type != _tipo_temporal(position_data[candidate]):
            continue
        if car_data[candidate].notna().any() and position_data[candidate].notna().any():
            return candidate
    return None


def _serie_temporal_normalizada(series: pd.Series) -> pd.Series:
    """Normaliza datetimes a UTC naive (ns) y timedeltas a ns para merge/orden seguros."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return _normalizar_datetime_sin_zona(series).astype("datetime64[ns]")
    if pd.api.types.is_timedelta64_dtype(series):
        return series.astype("timedelta64[ns]")
    return series


def _unir_posicion(
    car_data: pd.DataFrame, position_data: pd.DataFrame | None
) -> pd.DataFrame:
    """Anade X, Y de position_data a car_data por vecino temporal mas cercano."""
    if position_data is None or position_data.empty:
        return car_data

    position_columns = [
        col
        for col in POSITION_CHANNELS
        if col in position_data and col not in car_data.columns
    ]
    if not position_columns:
        return car_data

    merge_column = _columna_temporal_compatible(car_data, position_data)
    if merge_column is None:
        return car_data

    left = car_data.copy()
    right = position_data[[merge_column, *position_columns]].copy()
    left["_merge_ts"] = _serie_temporal_normalizada(left[merge_column])
    right["_merge_ts"] = _serie_temporal_normalizada(right[merge_column])
    left = left.dropna(subset=["_merge_ts"]).sort_values("_merge_ts", kind="mergesort")
    right = right.dropna(subset=["_merge_ts"]).sort_values(
        "_merge_ts", kind="mergesort"
    )

    merged = pd.merge_asof(
        left,
        right[["_merge_ts", *position_columns]],
        on="_merge_ts",
        direction="nearest",
    )
    return merged.drop(columns=["_merge_ts"])


def _detectar_intervalos_hueco(
    car_data: pd.DataFrame,
    max_gap_seconds: float,
) -> list[tuple[float, float]]:
    """Devuelve los intervalos de distancia cubiertos por huecos temporales brutos."""
    timestamp_column = _columna_temporal_valida(car_data, min_valid=2)
    if timestamp_column is None:
        return []

    ordered = car_data.copy()
    ordered["_gap_ts"] = _serie_temporal_normalizada(ordered[timestamp_column])
    ordered = ordered.dropna(subset=["_gap_ts", "Distance"])
    ordered = ordered.sort_values("_gap_ts", kind="mergesort").reset_index(drop=True)
    if len(ordered) < 2:
        return []

    deltas = _segundos_entre_muestras(ordered["_gap_ts"])
    gap_positions = np.flatnonzero(deltas.to_numpy() > max_gap_seconds)

    intervals: list[tuple[float, float]] = []
    for position in gap_positions:
        previous_distance = float(ordered["Distance"].iloc[position - 1])
        current_distance = float(ordered["Distance"].iloc[position])
        low, high = sorted((previous_distance, current_distance))
        intervals.append((low, high))
    return intervals


def _ordenar_y_limpiar_distancia(raw: pd.DataFrame) -> pd.DataFrame:
    """Mantiene distancia estrictamente creciente sin invertir el eje temporal."""
    timestamp_column = _columna_temporal_valida(raw, min_valid=2)
    if timestamp_column is not None:
        ordered = raw.copy()
        ordered["_order_ts"] = _serie_temporal_normalizada(ordered[timestamp_column])
        ordered = ordered.sort_values(
            ["_order_ts", "Distance"], kind="mergesort", na_position="last"
        ).drop(columns=["_order_ts"])
        # Descartamos pequenos retrocesos de Distance en orden cronologico para que
        # ElapsedTime y Time sigan siendo monotonos tras la interpolacion.
        ordered = ordered.loc[ordered["Distance"] >= ordered["Distance"].cummax()]
    else:
        ordered = raw.sort_values("Distance", kind="mergesort")

    return ordered.drop_duplicates(subset="Distance", keep="last").reset_index(
        drop=True
    )


def _calcular_elapsed_time(car_data: pd.DataFrame) -> np.ndarray:
    """Segundos desde el inicio de la vuelta usando Time/Date o una integral de respaldo."""
    if (
        "Time" in car_data.columns
        and pd.api.types.is_timedelta64_dtype(car_data["Time"])
        and int(car_data["Time"].notna().sum()) >= 2
    ):
        elapsed = (car_data["Time"] - car_data["Time"].min()).dt.total_seconds()
        return elapsed.to_numpy(dtype=float)

    if (
        "Date" in car_data.columns
        and pd.api.types.is_datetime64_any_dtype(car_data["Date"])
        and int(car_data["Date"].notna().sum()) >= 2
    ):
        normalized = _normalizar_datetime_sin_zona(car_data["Date"])
        elapsed = (normalized - normalized.min()).dt.total_seconds()
        return elapsed.to_numpy(dtype=float)

    distances = car_data["Distance"].to_numpy(dtype=float)
    speeds = car_data["Speed"].to_numpy(dtype=float) / 3.6
    segment_times = np.diff(distances) / np.maximum(speeds[:-1], 0.1)
    return np.concatenate([[0.0], np.cumsum(segment_times)])


def _construir_malla(d_min: float, d_max: float, step: float) -> np.ndarray:
    """Malla uniforme inclusiva de multiplos de step dentro de [d_min, d_max]."""
    start = np.ceil(d_min / step) * step
    end = np.floor(d_max / step) * step
    if end < start:
        return np.empty(0, dtype=float)
    n_points = int(np.floor((end - start) / step + 1e-9)) + 1
    return start + np.arange(n_points, dtype=float) * step


def _interpolar_serie_en_malla(
    d_raw: np.ndarray, values: np.ndarray, s_grid: np.ndarray
) -> np.ndarray | None:
    """Interpola linealmente sobre puntos finitos para no propagar NaN aislados."""
    valid = np.isfinite(values)
    if not valid.any():
        return None
    return np.interp(s_grid, d_raw[valid], values[valid])


def _interpolar_continuas(
    telemetry: pd.DataFrame,
    ordered: pd.DataFrame,
    d_raw: np.ndarray,
    s_grid: np.ndarray,
    elapsed_raw: np.ndarray,
) -> None:
    """Interpola canales continuos y de posicion con np.interp sobre la malla espacial."""
    for column in (*CONTINUOUS_CHANNELS, *POSITION_CHANNELS):
        if column not in ordered.columns:
            continue
        values = pd.to_numeric(ordered[column], errors="coerce").to_numpy(dtype=float)
        interpolated = _interpolar_serie_en_malla(d_raw, values, s_grid)
        if interpolated is not None:
            telemetry[column] = interpolated

    elapsed_interpolated = _interpolar_serie_en_malla(d_raw, elapsed_raw, s_grid)
    telemetry[ELAPSED_TIME_COLUMN] = (
        elapsed_interpolated
        if elapsed_interpolated is not None
        else np.zeros(len(s_grid), dtype=float)
    )


def _interpolar_discretas(
    telemetry: pd.DataFrame,
    ordered: pd.DataFrame,
    d_raw: np.ndarray,
    s_grid: np.ndarray,
) -> None:
    """Interpola canales discretos conservando el valor previo exacto (sin fracciones)."""
    previous_index = np.clip(
        np.searchsorted(d_raw, s_grid, side="right") - 1, 0, len(d_raw) - 1
    )
    for column, dtype in DISCRETE_CHANNELS.items():
        if column not in ordered.columns:
            continue
        values = (
            pd.to_numeric(ordered[column], errors="coerce")
            .astype("float64")
            .ffill()
            .fillna(0.0)
            .to_numpy()
        )
        telemetry[column] = values[previous_index].astype(dtype)


def _marcar_huecos_en_malla(
    s_grid: np.ndarray, gap_intervals: list[tuple[float, float]]
) -> np.ndarray:
    flags = np.zeros(len(s_grid), dtype=np.int8)
    for low, high in gap_intervals:
        flags[(s_grid >= low) & (s_grid <= high)] = 1
    return flags


def _reconstruir_tiempos(
    telemetry: pd.DataFrame,
    car_data: pd.DataFrame,
) -> None:
    """Reconstruye Time/Date desde ElapsedTime para que el merge meteorologico funcione."""
    if "Time" in car_data.columns and pd.api.types.is_timedelta64_dtype(
        car_data["Time"]
    ):
        base_time = car_data["Time"].min()
        if pd.notna(base_time):
            telemetry["Time"] = base_time + pd.to_timedelta(
                telemetry[ELAPSED_TIME_COLUMN], unit="s"
            )

    if "Date" in car_data.columns and pd.api.types.is_datetime64_any_dtype(
        car_data["Date"]
    ):
        timezone = getattr(car_data["Date"].dt, "tz", None)
        base_date = _normalizar_datetime_sin_zona(car_data["Date"]).min()
        if pd.notna(base_date):
            reconstructed = base_date + pd.to_timedelta(
                telemetry[ELAPSED_TIME_COLUMN], unit="s"
            )
            if timezone is not None:
                reconstructed = reconstructed.dt.tz_localize("UTC").dt.tz_convert(
                    timezone
                )
            telemetry["Date"] = reconstructed


def remuestrear_vuelta_en_malla_espacial(
    car_data: pd.DataFrame,
    position_data: pd.DataFrame | None = None,
    grid_step_meters: float | None = None,
    max_raw_gap_seconds: float | None = None,
) -> pd.DataFrame:
    """Remuestrea la telemetria nativa de una vuelta sobre una malla de 10 m.

    Recibe:
        car_data: Telemetria nativa de FastF1 con `Distance` y `Speed`.
        position_data: Datos de posicion nativos con `X` e `Y` (opcional).
        grid_step_meters: Paso de la malla espacial; por defecto config.signal.
        max_raw_gap_seconds: Hueco temporal bruto maximo tolerado.

    Devuelve:
        Un `DataFrame` con una fila por multiplo de `grid_step_meters`.
    """
    grid_step = float(
        grid_step_meters
        if grid_step_meters is not None
        else config.signal.grid_step_meters
    )
    max_gap = float(
        max_raw_gap_seconds
        if max_raw_gap_seconds is not None
        else config.quality.max_raw_time_gap_seconds
    )

    if not {"Distance", "Speed"}.issubset(car_data.columns):
        return pd.DataFrame()

    raw = car_data.copy()
    raw["Distance"] = pd.to_numeric(raw["Distance"], errors="coerce")
    raw["Speed"] = pd.to_numeric(raw["Speed"], errors="coerce")
    raw = raw.dropna(subset=["Distance", "Speed"]).reset_index(drop=True)
    if len(raw) < 2:
        return pd.DataFrame()

    distance_span = float(raw["Distance"].max() - raw["Distance"].min())
    if distance_span < grid_step:
        return pd.DataFrame()

    gap_intervals = _detectar_intervalos_hueco(raw, max_gap)
    raw = _unir_posicion(raw, position_data)
    raw = _ordenar_y_limpiar_distancia(raw)
    if len(raw) < 2:
        return pd.DataFrame()

    d_raw = raw["Distance"].to_numpy(dtype=float)
    elapsed_raw = _calcular_elapsed_time(raw)
    s_grid = _construir_malla(d_raw[0], d_raw[-1], grid_step)
    if len(s_grid) < 2:
        return pd.DataFrame()

    telemetry = pd.DataFrame(
        {
            "Distance": s_grid,
            "SampleInLap": np.arange(len(s_grid), dtype=np.int32),
        }
    )
    _interpolar_continuas(telemetry, raw, d_raw, s_grid, elapsed_raw)
    _interpolar_discretas(telemetry, raw, d_raw, s_grid)
    telemetry["quality_raw_gap"] = _marcar_huecos_en_malla(s_grid, gap_intervals)
    telemetry["DeltaTime"] = (
        pd.Series(telemetry[ELAPSED_TIME_COLUMN]).diff().fillna(0.0).to_numpy()
    )
    _reconstruir_tiempos(telemetry, raw)

    available_columns = [col for col in TELEMETRY_COLUMNS if col in telemetry.columns]
    return telemetry[available_columns].copy()
