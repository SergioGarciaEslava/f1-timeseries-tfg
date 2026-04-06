"""Core data processing functions for the F1 telemetry pipeline."""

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


def is_clean_lap(lap_row: pd.Series, clean_track_status: str) -> bool:
    """Return True when a lap follows the clean-lap rules used in this project."""
    is_accurate = bool(lap_row.get("IsAccurate", True))
    no_pit = pd.isna(lap_row.get("PitInTime")) and pd.isna(lap_row.get("PitOutTime"))
    no_delete = not bool(lap_row.get("Deleted", False))
    track_status = str(lap_row.get("TrackStatus", clean_track_status))
    green_flag = track_status == str(clean_track_status)

    return is_accurate and no_pit and no_delete and green_flag


def merge_weather_into_lap(lap_data: pd.DataFrame, weather_data: pd.DataFrame) -> pd.DataFrame:
    """Attach nearest previous weather sample to each telemetry row."""
    if weather_data.empty:
        return lap_data

    valid_weather_cols = [col for col in WEATHER_COLUMNS if col in weather_data.columns]
    if "Time" not in valid_weather_cols:
        return lap_data

    lap_sorted = lap_data.sort_values("Time").copy()
    weather_sorted = weather_data[valid_weather_cols].sort_values("Time").copy()

    return pd.merge_asof(lap_sorted, weather_sorted, on="Time", direction="backward")


def add_target_column(lap_data: pd.DataFrame, sample_rate_hz: int, target_seconds: int) -> pd.DataFrame:
    """Add y_delta_d_1s as distance traveled in the next target_seconds."""
    rows_ahead = int(sample_rate_hz * target_seconds)
    data = lap_data.copy()
    data["y_delta_d_1s"] = data["Distance"].shift(-rows_ahead) - data["Distance"]
    return data


def add_physical_features(lap_data: pd.DataFrame, sample_rate_hz: int) -> pd.DataFrame:
    """Add simple physics-based features from speed and XY trajectory."""
    data = lap_data.copy()

    speed_m_s = data["Speed"] / 3.6
    data["Acceleration"] = speed_m_s.diff() * sample_rate_hz

    dx = data["X"].diff()
    dy = data["Y"].diff()
    angle = np.arctan2(dy, dx)
    data["AngleChange"] = angle.diff().abs()

    data["Acceleration"] = data["Acceleration"].fillna(0.0)
    data["AngleChange"] = data["AngleChange"].fillna(0.0)
    return data


def add_rolling_features(
    lap_data: pd.DataFrame,
    sample_rate_hz: int,
    window_seconds: int,
) -> pd.DataFrame:
    """Add rolling statistics that summarize recent telemetry context."""
    data = lap_data.copy()
    window = int(sample_rate_hz * window_seconds)

    continuous_signals = ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]
    discrete_signals = ["Brake", "DRS", "nGear"]

    for signal in continuous_signals:
        if signal not in data.columns:
            continue
        rolling = data[signal].rolling(window=window, min_periods=window)
        data[f"{signal}_mean"] = rolling.mean()
        data[f"{signal}_std"] = rolling.std()
        data[f"{signal}_min"] = rolling.min()
        data[f"{signal}_max"] = rolling.max()

    for signal in discrete_signals:
        if signal not in data.columns:
            continue
        rolling = data[signal].rolling(window=window, min_periods=window)
        data[f"{signal}_mean"] = rolling.mean()

    data = data.ffill().fillna(0)
    return data


def _filter_tsfel_config_to_selected_features(
    config_by_domain: dict,
    selected_features: list[str] | None,
) -> dict:
    """Keep only TSFEL feature definitions that are needed by the selected columns."""
    if selected_features is None:
        return config_by_domain

    statistical_cfg = config_by_domain.get("statistical")
    if not statistical_cfg:
        return config_by_domain

    required_feature_names: set[str] = set()

    for column_name in selected_features:
        if "_" not in column_name:
            continue
        feature_suffix = column_name.split("_", 1)[1]

        for feature_name in statistical_cfg:
            if feature_suffix == feature_name or feature_suffix.startswith(f"{feature_name}_"):
                required_feature_names.add(feature_name)
                break

    if not required_feature_names:
        return config_by_domain

    return {
        "statistical": {
            feature_name: feature_settings
            for feature_name, feature_settings in statistical_cfg.items()
            if feature_name in required_feature_names
        }
    }


def extract_tsfel_features_for_lap(
    lap_data: pd.DataFrame,
    selected_features: list[str] | None = None,
    feature_config: dict | None = None,
) -> pd.DataFrame:
    """Extract TSFEL statistical features for one lap and align them to original rows."""
    window = int(config.SAMPLE_RATE_HZ * config.TSFEL_WINDOW_SECONDS)
    step = int(config.TSFEL_STEP)

    if len(lap_data) < window:
        return pd.DataFrame(index=lap_data.index)

    input_cols = [col for col in config.TSFEL_INPUT_COLUMNS if col in lap_data.columns]
    if not input_cols:
        return pd.DataFrame(index=lap_data.index)

    signal_frame = lap_data[input_cols].copy()
    signal_frame = signal_frame.replace([np.inf, -np.inf], np.nan)
    signal_frame = signal_frame.apply(pd.to_numeric, errors="coerce")
    signal_frame = signal_frame.ffill().bfill().fillna(0.0)

    cfg = feature_config or tsfel.get_features_by_domain("statistical")
    cfg = _filter_tsfel_config_to_selected_features(cfg, selected_features)
    overlap = 1 - (step / window)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Precision loss occurred in moment calculation due to catastrophic cancellation.*",
            category=RuntimeWarning,
        )
        tsfel_data = tsfel.time_series_features_extractor(
            cfg,
            signal_frame,
            fs=config.SAMPLE_RATE_HZ,
            window_size=window,
            step=step,
            overlap=overlap,
            n_jobs=None,
            verbose=0,
        )

    if tsfel_data.empty:
        return pd.DataFrame(index=lap_data.index)

    aligned_index = lap_data.index[window - 1 : window - 1 + step * len(tsfel_data) : step]
    tsfel_data.index = aligned_index

    if selected_features is not None:
        selected = [col for col in selected_features if col in tsfel_data.columns]
        tsfel_data = tsfel_data[selected]

    return tsfel_data
