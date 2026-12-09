"""Marcado de calidad de la telemetria (huecos, sentinelas, cinematica)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config

COLUMNAS_CALIDAD_DATOS = [
    "quality_throttle_sentinel",
    "quality_raw_gap",
    "quality_kinematic_inconsistent",
    "quality_is_clean",
]


def _segundos_entre_muestras(timestamps: pd.Series) -> pd.Series:
    """Convierte la diferencia consecutiva entre timestamps a segundos."""
    diferencias = timestamps.diff()
    if pd.api.types.is_timedelta64_dtype(diferencias):
        return diferencias.dt.total_seconds()
    return pd.to_numeric(diferencias, errors="coerce")


def _tipo_temporal(series: pd.Series) -> str | None:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_timedelta64_dtype(series):
        return "timedelta"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return None


def _seleccionar_columna_timestamp_compatible(
    raw_car_data: pd.DataFrame,
    resampled_timestamps: pd.Series,
) -> str | None:
    """Devuelve la columna temporal de raw_car_data compatible con resampled_timestamps."""
    target_kind = _tipo_temporal(resampled_timestamps)
    if target_kind is None:
        return None
    for candidate in ("Date", "Time"):
        if (
            candidate in raw_car_data.columns
            and _tipo_temporal(raw_car_data[candidate]) == target_kind
        ):
            return candidate
    return None


def _normalizar_datetime_sin_zona(series: pd.Series) -> pd.Series:
    """Convierte datetimes con zona horaria a UTC naive para comparaciones seguras."""
    if getattr(series.dt, "tz", None) is not None:
        return series.dt.tz_convert("UTC").dt.tz_localize(None)
    return series


def detectar_huecos_temporales_brutos(
    raw_car_data: pd.DataFrame,
    resampled_timestamps: pd.Series,
    max_gap_seconds: float | None = None,
) -> pd.Series:
    """Marca las muestras remuestreadas que caen dentro de un hueco temporal bruto."""
    if max_gap_seconds is None:
        max_gap_seconds = config.quality.max_raw_time_gap_seconds

    flags = pd.Series(0, index=resampled_timestamps.index, dtype="int8")
    if raw_car_data.empty or resampled_timestamps.empty:
        return flags

    timestamp_column = _seleccionar_columna_timestamp_compatible(
        raw_car_data, resampled_timestamps
    )
    if timestamp_column is None:
        return flags

    raw_timestamps = raw_car_data[timestamp_column].dropna().reset_index(drop=True)
    target = resampled_timestamps.reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(raw_timestamps):
        raw_timestamps = _normalizar_datetime_sin_zona(raw_timestamps)
        target = _normalizar_datetime_sin_zona(target)

    raw_timestamps = raw_timestamps.sort_values(kind="mergesort").reset_index(drop=True)
    if len(raw_timestamps) < 2:
        return flags

    deltas = _segundos_entre_muestras(raw_timestamps)
    gap_positions = np.flatnonzero(deltas.to_numpy() > max_gap_seconds)

    inside_gap = pd.Series(False, index=target.index)
    for position in gap_positions:
        inside_gap |= (target >= raw_timestamps.iloc[position - 1]) & (
            target <= raw_timestamps.iloc[position]
        )

    return pd.Series(
        inside_gap.to_numpy(dtype="int8"),
        index=resampled_timestamps.index,
    )


def marcar_calidad_telemetria_vuelta(
    lap_data: pd.DataFrame,
    target_column: str | None = None,
    target_seconds: int | None = None,
    sample_rate_hz: int | None = None,
) -> pd.DataFrame:
    """Anade las cuatro columnas de calidad de datos a la telemetria de una vuelta."""
    marcada = lap_data.copy()

    if "Throttle" in marcada.columns:
        throttle = pd.to_numeric(marcada["Throttle"], errors="coerce")
        marcada["quality_throttle_sentinel"] = (
            throttle > config.quality.max_valid_throttle
        ).astype("int8")
    else:
        marcada["quality_throttle_sentinel"] = np.int8(0)

    if "quality_raw_gap" in marcada.columns:
        raw_gap = pd.to_numeric(marcada["quality_raw_gap"], errors="coerce")
        marcada["quality_raw_gap"] = raw_gap.fillna(0).gt(0).astype("int8")
    else:
        marcada["quality_raw_gap"] = np.int8(0)

    target_column = target_column or config.train.target_column
    target_seconds = (
        config.signal.target_seconds if target_seconds is None else target_seconds
    )
    sample_rate_hz = (
        config.signal.sample_rate_hz if sample_rate_hz is None else sample_rate_hz
    )
    marcada["quality_kinematic_inconsistent"] = _calcular_inconsistencia_cinematica(
        marcada,
        target_column=target_column,
        target_seconds=target_seconds,
        sample_rate_hz=sample_rate_hz,
    )

    marcada["quality_is_clean"] = (
        (marcada[COLUMNAS_CALIDAD_DATOS[:-1]] == 0).all(axis=1).astype("int8")
    )
    return marcada


def _calcular_inconsistencia_cinematica(
    lap_data: pd.DataFrame,
    target_column: str,
    target_seconds: int,
    sample_rate_hz: int,
) -> pd.Series:
    if "Speed" not in lap_data.columns or target_column not in lap_data.columns:
        return pd.Series(np.int8(0), index=lap_data.index)

    rows_ahead = int(sample_rate_hz * target_seconds)
    speed_now = pd.to_numeric(lap_data["Speed"], errors="coerce")
    speed_next = speed_now.shift(-rows_ahead)
    expected_distance = 0.5 * (speed_now + speed_next) / 3.6 * target_seconds
    target_value = pd.to_numeric(lap_data[target_column], errors="coerce")
    kinematic_error = (target_value - expected_distance).abs()

    inconsistent = target_value.notna() & (
        (target_value < 0)
        | (kinematic_error > config.quality.max_kinematic_error_meters)
    )
    return inconsistent.astype("int8")


def filtrar_muestras_calidad_limpia(data: pd.DataFrame) -> pd.DataFrame:
    """Conserva solo las muestras marcadas como limpias si la columna existe."""
    if "quality_is_clean" in data.columns:
        return data.loc[data["quality_is_clean"] == 1].copy()
    return data
