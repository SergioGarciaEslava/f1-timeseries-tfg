import numpy as np
import pandas as pd

from src.config import config
from src.data.build_base_dataset import construir_datos_base_vuelta
from src.data.circuit_geometry import (
    _ventana_savgol,
    calcular_curvatura_y_lookahead,
    construir_linea_central_circuito,
    proyectar_geometria_a_vuelta,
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


def _geometria_lobulada(n_points: int = 200) -> pd.DataFrame:
    """Circuito cerrado con curvatura variable (radio 300 m +- lobulos de 60 m)."""
    theta = 2 * np.pi * np.arange(n_points) / n_points
    radius = 300.0 + 60.0 * np.cos(3 * theta)
    centerline = _centerline_desde_xy(
        radius * np.cos(theta), radius * np.sin(theta), gp="Lobulos"
    )
    return calcular_curvatura_y_lookahead(centerline, grid_step_meters=10.0)


def test_proyeccion_xy_corrige_deriva_de_sample_in_lap():
    geometry = _geometria_lobulada()
    n_points = len(geometry)
    scale = config.signal.position_scale_to_meters
    rng = np.random.default_rng(3)
    true_index = np.arange(n_points)
    drift_steps = 5  # +50 m de deriva acumulada en Distance/SampleInLap
    lap = pd.DataFrame(
        {
            "GP": "Lobulos",
            "SampleInLap": (true_index + drift_steps) % n_points,
            "X": (geometry["X_ref_m"] + rng.normal(0, 1.0, n_points)) / scale,
            "Y": (geometry["Y_ref_m"] + rng.normal(0, 1.0, n_points)) / scale,
        }
    )

    projected = proyectar_geometria_a_vuelta(lap, geometry)

    for column in ("Curvature", "Curvature_ahead_50m", "DistanceToNextCorner"):
        np.testing.assert_allclose(
            projected[column].to_numpy(), geometry[column].to_numpy()
        )
    # El merge por SampleInLap habria asignado la curvatura desplazada 50 m.
    drifted = geometry["Curvature_ahead_50m"].to_numpy()[lap["SampleInLap"]]
    assert not np.allclose(projected["Curvature_ahead_50m"].to_numpy(), drifted)
    assert "X_ref_m" not in projected.columns
    assert "Y_ref_m" not in projected.columns
    assert projected.index.equals(lap.index)


def test_proyeccion_en_horquilla_no_salta_al_tramo_opuesto():
    # Rectas paralelas separadas 12 m (horquilla de radio 6 m).
    centerline, _ = _stadium_centerline(
        radius=6.0, straight_length=300.0, start_offset=0.0, step=10.0
    )
    # Marcador: cada punto de la centerline devuelve su propio SampleInLap.
    geometry = centerline.assign(Marker=centerline["SampleInLap"].astype(float))
    scale = config.signal.position_scale_to_meters
    lap = centerline.rename(columns={"X_ref_m": "X", "Y_ref_m": "Y"}).copy()
    lap[["X", "Y"]] = lap[["X", "Y"]] / scale
    # Muestra en la recta inferior desplazada 7 m hacia la superior: el tramo
    # opuesto queda a 5 m en (X, Y) pero a media vuelta en progreso.
    on_bottom = centerline["Y_ref_m"].to_numpy() < 0
    distance_to_middle = np.where(
        on_bottom, np.abs(centerline["X_ref_m"].to_numpy()), np.inf
    )
    bottom_index = int(np.argmin(distance_to_middle))
    lap.loc[bottom_index, "Y"] += 7.0 / scale

    projected = proyectar_geometria_a_vuelta(lap, geometry)

    assert projected["Marker"].iloc[bottom_index] == bottom_index
    np.testing.assert_array_equal(
        projected["Marker"].to_numpy(), centerline["SampleInLap"].to_numpy()
    )


def test_proyeccion_cae_a_sample_in_lap_sin_coordenadas_y_reutiliza_cache():
    geometry = _geometria_lobulada(n_points=60)
    lap_sin_xy = pd.DataFrame({"GP": "Lobulos", "SampleInLap": [0, 7, 59, 99]})

    fallback = proyectar_geometria_a_vuelta(lap_sin_xy, geometry)

    np.testing.assert_allclose(
        fallback["Curvature"].to_numpy()[:3],
        geometry["Curvature"].to_numpy()[[0, 7, 59]],
    )
    # SampleInLap fuera de la centerline: geometria neutra (0.0), como el merge.
    assert fallback["Curvature"].iloc[3] == 0.0

    cache: dict = {}
    scale = config.signal.position_scale_to_meters
    lap = pd.DataFrame(
        {
            "GP": "Lobulos",
            "SampleInLap": geometry["SampleInLap"],
            "X": geometry["X_ref_m"] / scale,
            "Y": geometry["Y_ref_m"] / scale,
        }
    )
    proyectar_geometria_a_vuelta(lap, geometry, kdtree_cache=cache)
    tree = cache["Lobulos"][0]
    proyectar_geometria_a_vuelta(lap, geometry, kdtree_cache=cache)
    assert cache["Lobulos"][0] is tree


def test_construir_datos_base_vuelta_no_persiste_coordenadas_de_referencia():
    geometry = _geometria_lobulada(n_points=60)
    scale = config.signal.position_scale_to_meters
    n_rows = len(geometry)
    lap = pd.DataFrame(
        {
            "GP": "Lobulos",
            "SampleInLap": geometry["SampleInLap"],
            "Speed": [200.0] * n_rows,
            "Throttle": [100.0] * n_rows,
            "RPM": [11000.0] * n_rows,
            "Brake": [0] * n_rows,
            "DRS": [0] * n_rows,
            "nGear": [7] * n_rows,
            "X": geometry["X_ref_m"] / scale,
            "Y": geometry["Y_ref_m"] / scale,
            "Distance": geometry["SampleInLap"] * 10.0,
        }
    )

    base = construir_datos_base_vuelta(lap, geometry)

    assert "X_ref_m" not in base.columns
    assert "Y_ref_m" not in base.columns
    np.testing.assert_allclose(
        base["Curvature"].to_numpy(),
        geometry["Curvature"].to_numpy()[: len(base)],
        rtol=1e-6,
    )


def test_proyeccion_excluye_posiciones_obsoletas_y_congeladas():
    geometry = _geometria_lobulada()
    geometry = geometry.assign(Marker=geometry["SampleInLap"].astype(float))
    n_points = len(geometry)
    scale = config.signal.position_scale_to_meters
    true_index = np.arange(n_points)
    x_raw = geometry["X_ref_m"].to_numpy() / scale
    y_raw = geometry["Y_ref_m"].to_numpy() / scale
    stale = np.zeros(n_points, dtype="int8")
    # /location cortado: filas 20-29 marcadas y clavadas en el punto 20.
    stale[20:30] = 1
    x_raw[20:30], y_raw[20:30] = x_raw[20], y_raw[20]
    # Posicion congelada sin bandera: filas 50-59 repiten el punto 50 a 200 km/h.
    x_raw[50:60], y_raw[50:60] = x_raw[50], y_raw[50]
    lap = pd.DataFrame(
        {
            "GP": "Lobulos",
            "SampleInLap": (true_index + 5) % n_points,
            "X": x_raw,
            "Y": y_raw,
            "Speed": 200.0,
            "quality_position_stale": stale,
        }
    )

    marker = proyectar_geometria_a_vuelta(lap, geometry)["Marker"].to_numpy()

    blocked = np.r_[20:30, 51:60]
    np.testing.assert_array_equal(
        marker[blocked], lap["SampleInLap"].to_numpy()[blocked]
    )
    assert not np.isin(marker[blocked], [20.0, 50.0]).any()
    projected_rows = np.setdiff1d(true_index, blocked)
    np.testing.assert_array_equal(marker[projected_rows], true_index[projected_rows])
