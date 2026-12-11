"""Marcado de calidad de la telemetria (huecos, sentinelas, cinematica, picos)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config

COLUMNAS_CALIDAD_DATOS = [
    "quality_throttle_sentinel",
    "quality_raw_gap",
    "quality_position_stale",
    "quality_car_data_frozen",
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

    marcada["quality_raw_gap"] = _flag_heredado(marcada, "quality_raw_gap")

    target_column = target_column or config.train.target_column
    grid_step_meters = (
        config.signal.grid_step_meters if grid_step_meters is None else grid_step_meters
    )
    horizon_meters = (
        config.signal.horizon_meters if horizon_meters is None else horizon_meters
    )
    horizon_steps = max(1, int(round(horizon_meters / grid_step_meters)))

    marcada["quality_position_stale"] = _calcular_posicion_obsoleta(marcada)
    # El target de i - horizon_steps se calcula con la velocidad congelada en i.
    frozen = _flag_heredado(marcada, "quality_car_data_frozen").astype(bool)
    marcada["quality_car_data_frozen"] = (
        frozen | frozen.shift(-horizon_steps, fill_value=False)
    ).astype("int8")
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


def _flag_heredado(lap_data: pd.DataFrame, column: str) -> pd.Series:
    """Normaliza a int8 un flag heredado del remuestreo (0 si no existe)."""
    if column not in lap_data.columns:
        return pd.Series(np.int8(0), index=lap_data.index)
    values = pd.to_numeric(lap_data[column], errors="coerce")
    return values.fillna(0).gt(0).astype("int8")


def _calcular_posicion_obsoleta(lap_data: pd.DataFrame) -> pd.Series:
    """Marca muestras sin (X, Y) valido o con posicion congelada en movimiento."""
    stale = _flag_heredado(lap_data, "quality_position_stale").astype(bool)
    if not {"X", "Y"}.issubset(lap_data.columns):
        return stale.astype("int8")

    x = pd.to_numeric(lap_data["X"], errors="coerce")
    y = pd.to_numeric(lap_data["Y"], errors="coerce")
    stale |= x.isna() | y.isna()
    if "Speed" in lap_data.columns:
        speed = pd.to_numeric(lap_data["Speed"], errors="coerce")
        frozen_position = (np.hypot(x.diff(), y.diff()) < 1e-3) & (
            speed > config.quality.min_speed_for_frozen_position_kmh
        )
        stale |= frozen_position
    return stale.astype("int8")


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
    `Speed`. Un pico directo es una aceleracion fuera de
    [`min_valid_acceleration_mps2`, `max_valid_acceleration_mps2`] o una
    deceleracion fuerte con gas a fondo y sin freno. La zona del pico se dilata
    `speed_spike_shoulder_samples` muestras (hombros de la interpolacion a 10 m)
    y se propaga `horizon_steps` atras porque su `y_speed_next` es la velocidad
    corrupta.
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

    quality = config.quality
    direct_spike = (acceleration > quality.max_valid_acceleration_mps2) | (
        acceleration < quality.min_valid_acceleration_mps2
    )
    if {"Throttle", "Brake"}.issubset(lap_data.columns):
        throttle = pd.to_numeric(lap_data["Throttle"], errors="coerce")
        brake = pd.to_numeric(lap_data["Brake"], errors="coerce")
        direct_spike |= (
            (acceleration < quality.max_full_throttle_decel_mps2)
            & (throttle >= quality.full_throttle_threshold)
            & (brake == 0)
        )

    spike_zone = direct_spike.copy()
    for offset in range(1, quality.speed_spike_shoulder_samples + 1):
        spike_zone |= direct_spike.shift(offset, fill_value=False)
        spike_zone |= direct_spike.shift(-offset, fill_value=False)

    horizon_steps = max(1, int(round(horizon_meters / grid_step_meters)))
    spike = spike_zone | spike_zone.shift(-horizon_steps, fill_value=False)
    return spike.astype("int8")


def filtrar_muestras_calidad_limpia(data: pd.DataFrame) -> pd.DataFrame:
    """Conserva solo las muestras marcadas como limpias si la columna existe."""
    if "quality_is_clean" in data.columns:
        return data.loc[data["quality_is_clean"] == 1].copy()
    return data
