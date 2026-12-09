import numpy as np
import pandas as pd

from src.config import config
from src.data.circuit_geometry import (
    _ventana_savgol,
    calcular_curvatura_y_lookahead,
    construir_linea_central_circuito,
)


def _centerline_desde_xy(
    x_metros: np.ndarray, y_metros: np.ndarray, gp: str = "Test"
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "GP": gp,
            "SampleInLap": np.arange(len(x_metros), dtype=int),
            "X_ref_m": x_metros,
            "Y_ref_m": y_metros,
        }
    )


def test_curvatura_exacta_de_circulo_de_100m_incluye_wrap():
    radius = 100.0
    n_points = 63
    theta = 2 * np.pi * np.arange(n_points) / n_points
    # FastF1 entrega X, Y en decimetros.
    laps_df = pd.DataFrame(
        {
            "GP": "Circulo",
            "SampleInLap": np.arange(n_points),
            "X": 10.0 * radius * np.cos(theta),
            "Y": 10.0 * radius * np.sin(theta),
        }
    )

    centerline = construir_linea_central_circuito(
        laps_df,
        position_scale_to_meters=config.signal.position_scale_to_meters,
        smoothing_window=config.signal.centerline_smoothing_window,
    )
    geometry = calcular_curvatura_y_lookahead(
        centerline, grid_step_meters=config.signal.grid_step_meters
    )

    expected_curvature = 1.0 / radius
    np.testing.assert_allclose(
        geometry["Curvature"].to_numpy(),
        expected_curvature,
        rtol=0.02,
        atol=0.0,
    )
    # El wrap del inicio/fin tambien debe ser suave.
    assert abs(geometry["Curvature"].iloc[0] - expected_curvature) < (
        0.02 * expected_curvature
    )
    assert abs(geometry["Curvature"].iloc[-1] - expected_curvature) < (
        0.02 * expected_curvature
    )


def test_recta_tiene_curvatura_nula_y_sin_proxima_curva():
    n_points = 40
    x_metros = np.arange(n_points, dtype=float) * config.signal.grid_step_meters
    y_metros = np.zeros(n_points)
    centerline = _centerline_desde_xy(x_metros, y_metros)

    geometry = calcular_curvatura_y_lookahead(
        centerline, grid_step_meters=config.signal.grid_step_meters
    )

    np.testing.assert_allclose(geometry["Curvature"].to_numpy(), 0.0, atol=1e-9)
    track_length = n_points * config.signal.grid_step_meters
    np.testing.assert_allclose(
        geometry["DistanceToNextCorner"].to_numpy(), track_length
    )


def _stadium_centerline(
    radius: float, straight_length: float, start_offset: float, step: float
) -> tuple[pd.DataFrame, float]:
    """Stadium cerrado muestreado por longitud de arco (rectas + semicirculos)."""
    total_length = 2 * straight_length + 2 * np.pi * radius
    n_points = int(round(total_length / step))
    spacing = total_length / n_points
    s_values = np.arange(n_points) * spacing

    bottom_to_arc = straight_length - start_offset
    arc_length = np.pi * radius
    x_values = np.empty(n_points)
    y_values = np.empty(n_points)

    for index, s_value in enumerate(s_values):
        if s_value < bottom_to_arc:
            x_values[index] = -straight_length / 2 + start_offset + s_value
            y_values[index] = -radius
        elif s_value < bottom_to_arc + arc_length:
            angle = -np.pi / 2 + (s_value - bottom_to_arc) / radius
            x_values[index] = straight_length / 2 + radius * np.cos(angle)
            y_values[index] = radius * np.sin(angle)
        elif s_value < bottom_to_arc + arc_length + straight_length:
            offset = s_value - bottom_to_arc - arc_length
            x_values[index] = straight_length / 2 - offset
            y_values[index] = radius
        elif s_value < bottom_to_arc + arc_length + straight_length + arc_length:
            offset = s_value - bottom_to_arc - arc_length - straight_length
            angle = np.pi / 2 + offset / radius
            x_values[index] = -straight_length / 2 + radius * np.cos(angle)
            y_values[index] = radius * np.sin(angle)
        else:
            offset = s_value - bottom_to_arc - arc_length - straight_length - arc_length
            x_values[index] = -straight_length / 2 + offset
            y_values[index] = -radius

    return _centerline_desde_xy(x_values, y_values, gp="Stadium"), spacing


def test_recta_que_encara_curva_y_wrap_circular():
    radius = 40.0
    straight_length = 300.0
    # La union (seam) queda 50 m antes de la curva 1 (semicirculo derecho).
    start_offset = straight_length - 50.0
    centerline, spacing = _stadium_centerline(
        radius, straight_length, start_offset, step=10.0
    )
    geometry = calcular_curvatura_y_lookahead(
        centerline,
        grid_step_meters=spacing,
        corner_curvature_threshold=config.signal.corner_curvature_threshold,
    )
    threshold = config.signal.corner_curvature_threshold

    # Muestra en la recta, 50 m antes de la curva: el look-ahead debe verla.
    straight_index = 0
    assert geometry["Curvature"].iloc[straight_index] < threshold
    assert geometry["Curvature_ahead_50m"].iloc[straight_index] > threshold
    assert geometry["Curvature_ahead_100m"].iloc[straight_index] > threshold
    assert geometry["Curvature_max_0_100m"].iloc[straight_index] > threshold
    assert geometry["Curvature_max_100_250m"].iloc[straight_index] > threshold
    assert 30.0 <= geometry["DistanceToNextCorner"].iloc[straight_index] <= 70.0

    # Muestra al final de la vuelta en recta: la curva 1 queda tras el wrap.
    total_length = 2 * straight_length + 2 * np.pi * radius
    wrap_distance = 750.0
    wrap_index = int(round(wrap_distance / spacing))
    assert geometry["Curvature"].iloc[wrap_index] < threshold
    assert geometry["Curvature_ahead_200m"].iloc[wrap_index] > threshold
    expected_wrap_distance = (total_length - wrap_distance) + 50.0
    assert (
        abs(geometry["DistanceToNextCorner"].iloc[wrap_index] - expected_wrap_distance)
        < 2 * spacing
    )


def test_savgol_adapta_ventana_en_vuelta_corta_y_ventana_par_sin_nan():
    assert _ventana_savgol(9, 7) == 7
    assert _ventana_savgol(6, 5) == 5
    assert _ventana_savgol(5, 4) is None
    assert _ventana_savgol(1, 20) is None

    n_points = 7
    theta = 2 * np.pi * np.arange(n_points) / n_points
    laps_df = pd.DataFrame(
        {
            "GP": ["Corto"] * (n_points + 1),
            "SampleInLap": list(range(n_points)) + [n_points],
            "X": list(1000.0 * np.cos(theta)) + [np.nan],
            "Y": list(1000.0 * np.sin(theta)) + [np.nan],
        }
    )

    centerline = construir_linea_central_circuito(laps_df, smoothing_window=9)

    assert len(centerline) == n_points
    assert not centerline[["X_ref_m", "Y_ref_m"]].isna().any().any()
