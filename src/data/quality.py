"""Marcado de calidad de la telemetria (huecos, sentinelas, cinematica, picos)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config

COLUMNAS_CALIDAD_DATOS = [
    "quality_throttle_sentinel",
    "quality_raw_gap",
    "quality_kinematic_inconsistent",
    "quality_speed_spike",
    "quality_is_clean",
]


def _segundos_entre_muestras(timestamps: pd.Series) -> pd.Series:
    """Convierte la diferencia consecutiva entre timestamps a segundos."""
    diferencias = timestamps.diff()
    if pd.api.types.is_timedelta64_dtype(diferencias):
        return diferencias.dt.total_seconds()
    return pd.to_numeric(diferencias, errors="coerce")


def _normalizar_datetime_sin_zona(series: pd.Series) -> pd.Series:
    """Convierte datetimes con zona horaria a UTC naive para comparaciones seguras."""
    if getattr(series.dt, "tz", None) is not None:
        return series.dt.tz_convert("UTC").dt.tz_localize(None)
    return series


def marcar_calidad_telemetria_vuelta(
    lap_data: pd.DataFrame,
    target_column: str | None = None,
    grid_step_meters: float | None = None,
    horizon_meters: float | None = None,
) -> pd.DataFrame:
    """Anade las columnas de `COLUMNAS_CALIDAD_DATOS` a la telemetria de una vuelta."""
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
    grid_step_meters = (
        config.signal.grid_step_meters if grid_step_meters is None else grid_step_meters
    )
    horizon_meters = (
        config.signal.horizon_meters if horizon_meters is None else horizon_meters
    )
    marcada["quality_kinematic_inconsistent"] = _calcular_inconsistencia_cinematica(
        marcada,
        target_column=target_column,
        grid_step_meters=grid_step_meters,
        horizon_meters=horizon_meters,
    )
    marcada["quality_speed_spike"] = _calcular_pico_velocidad(
        marcada,
        grid_step_meters=grid_step_meters,
        horizon_meters=horizon_meters,
    )

    marcada["quality_is_clean"] = (
        (marcada[COLUMNAS_CALIDAD_DATOS[:-1]] == 0).all(axis=1).astype("int8")
    )
    return marcada


def _calcular_inconsistencia_cinematica(
    lap_data: pd.DataFrame,
    target_column: str,
    grid_step_meters: float,
    horizon_meters: float,
) -> pd.Series:
    """Marca muestras cuya cinematica espacial no cuadra con el target."""
    if "Speed" not in lap_data.columns:
        return pd.Series(np.int8(0), index=lap_data.index)

    horizon_steps = max(1, int(round(horizon_meters / grid_step_meters)))
    effective_horizon = horizon_steps * grid_step_meters
    speed_now = pd.to_numeric(lap_data["Speed"], errors="coerce")
    speed_next = speed_now.shift(-horizon_steps)

    if "ElapsedTime" in lap_data.columns:
        elapsed_time = pd.to_numeric(lap_data["ElapsedTime"], errors="coerce")
        dt_step = elapsed_time.diff()
        dt_horizon = elapsed_time.shift(-horizon_steps) - elapsed_time
        speed_mps = speed_now / 3.6
        # Integracion trapezoidal por tramo: exacta con aceleracion/frenada constante
        # sobre malla espacial uniforme (evita falsos positivos en frenadas fuertes).
        segment_distance = 0.5 * (speed_mps + speed_mps.shift(1)) * dt_step
        expected_distance = (
            segment_distance.rolling(horizon_steps, min_periods=horizon_steps)
            .sum()
            .shift(-horizon_steps)
        )
        kinematic_error = (expected_distance - effective_horizon).abs()
        valid_horizon = (
            pd.to_numeric(lap_data[target_column], errors="coerce").notna()
            if target_column in lap_data.columns
            else dt_horizon.notna()
        )
        inconsistent = valid_horizon & (
            (dt_horizon <= 0)
            | (speed_now < 0)
            | (speed_next < 0)
            | (kinematic_error > config.quality.max_kinematic_error_meters)
        )
        return inconsistent.astype("int8")

    next_speed_values = (
        pd.to_numeric(lap_data["y_speed_next"], errors="coerce")
        if "y_speed_next" in lap_data.columns
        else pd.Series(1.0, index=lap_data.index)
    )
    inconsistent = (next_speed_values < 0) | (speed_now < 0)
    return inconsistent.astype("int8")


def _calcular_pico_velocidad(
    lap_data: pd.DataFrame,
    grid_step_meters: float,
    horizon_meters: float,
) -> pd.Series:
    """Marca picos de velocidad fisicamente imposibles y las muestras cuyo target cae en ellos.

    Usa `Acceleration` si existe; si no, la deriva con Torricelli causal desde
    `Speed`. La marca se propaga a la muestra `horizon_steps` atras porque su
    `y_speed_next` es precisamente la velocidad corrupta.
    """
    if "Acceleration" in lap_data.columns:
        acceleration = pd.to_numeric(lap_data["Acceleration"], errors="coerce")
    elif "Speed" in lap_data.columns:
        speed_mps = pd.to_numeric(lap_data["Speed"], errors="coerce") / 3.6
        acceleration = (speed_mps**2 - speed_mps.shift(1) ** 2) / (
            2.0 * grid_step_meters
        )
    else:
        return pd.Series(np.int8(0), index=lap_data.index)

    horizon_steps = max(1, int(round(horizon_meters / grid_step_meters)))
    direct_spike = (acceleration > config.quality.max_valid_acceleration_mps2) | (
        acceleration < config.quality.min_valid_acceleration_mps2
    )
    spike = direct_spike | direct_spike.shift(-horizon_steps, fill_value=False)
    return spike.astype("int8")


def filtrar_muestras_calidad_limpia(data: pd.DataFrame) -> pd.DataFrame:
    """Conserva solo las muestras marcadas como limpias si la columna existe."""
    if "quality_is_clean" in data.columns:
        return data.loc[data["quality_is_clean"] == 1].copy()
    return data
