"""Geometria de circuitos: linea central, curvatura y look-ahead circular.

Solo se usan coordenadas estaticas (X, Y): nunca el target ni la velocidad. Asi
la geometria se puede calcular una vez por circuito y compartir entre vueltas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from src.config import config

GEOMETRY_COLUMNS = [
    "GP",
    "SampleInLap",
    "X_ref_m",
    "Y_ref_m",
    "CurvatureSigned",
    "Curvature",
    "Curvature_ahead_50m",
    "Curvature_ahead_100m",
    "Curvature_ahead_200m",
    "Curvature_max_0_100m",
    "Curvature_max_100_250m",
    "DistanceToNextCorner",
]
RAW_GEOMETRY_COLUMNS = ["GP", "SampleInLap", "X", "Y"]
# Banderas que invalidan una posicion para construir la centerline.
POSITION_QUALITY_COLUMNS = ("quality_raw_gap", "quality_position_stale")
# Coordenadas de referencia: se persisten en la tabla pero nunca se unen a la vuelta.
REFERENCE_COLUMNS = ("GP", "SampleInLap", "X_ref_m", "Y_ref_m")
PROJECTION_NEIGHBOURS = 8


def _seleccionar_muestras_limpias(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Filtra por quality_is_clean, volviendo a todas las filas si un GP no tiene limpias."""
    if "quality_is_clean" not in laps_df.columns:
        return laps_df

    selected_frames: list[pd.DataFrame] = []
    for _, group in laps_df.groupby("GP", sort=False):
        clean_group = group[group["quality_is_clean"] == 1]
        selected_frames.append(clean_group if not clean_group.empty else group)
    return pd.concat(selected_frames, ignore_index=True)


def _descartar_posiciones_invalidas(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Quita filas sin (X, Y) o marcadas con hueco bruto/posicion obsoleta."""
    valid = laps_df.dropna(subset=["X", "Y"])
    for column in POSITION_QUALITY_COLUMNS:
        if column in valid.columns:
            valid = valid[valid[column] == 0]
    return valid


def _ventana_savgol(smoothing_window: int, n_samples: int) -> int | None:
    """Devuelve una ventana impar valida (>=5) o None si no procede suavizar."""
    if smoothing_window <= 1:
        return None
    window = int(smoothing_window)
    if window % 2 == 0:
        window -= 1
    max_odd = n_samples if n_samples % 2 == 1 else n_samples - 1
    window = min(window, max_odd)
    if window < 5:
        return None
    return window


def construir_linea_central_circuito(
    laps_df: pd.DataFrame,
    position_scale_to_meters: float | None = None,
    smoothing_window: int | None = None,
) -> pd.DataFrame:
    """Construye la linea central de cada GP como mediana espacial de X, Y.

    Recibe:
        laps_df: DataFrame con `GP`, `SampleInLap`, `X` e `Y`.
        position_scale_to_meters: Factor para pasar X, Y a metros.
        smoothing_window: Ventana del filtro Savitzky-Golay circular.

    Devuelve:
        Un `DataFrame` con `GP`, `SampleInLap`, `X_ref_m` e `Y_ref_m`.
    """
    scale = float(
        position_scale_to_meters
        if position_scale_to_meters is not None
        else config.signal.position_scale_to_meters
    )
    window = int(
        smoothing_window
        if smoothing_window is not None
        else config.signal.centerline_smoothing_window
    )

    selected = _descartar_posiciones_invalidas(_seleccionar_muestras_limpias(laps_df))
    central = (
        selected.groupby(["GP", "SampleInLap"], as_index=False)[["X", "Y"]]
        .median()
        .sort_values(["GP", "SampleInLap"], kind="mergesort")
    )
    central["X_ref_m"] = central["X"] * scale
    central["Y_ref_m"] = central["Y"] * scale

    smoothed_frames: list[pd.DataFrame] = []
    for gp, group in central.groupby("GP", sort=False):
        x_ref = group["X_ref_m"].to_numpy(dtype=float)
        y_ref = group["Y_ref_m"].to_numpy(dtype=float)
        effective_window = _ventana_savgol(window, len(group))
        if effective_window is not None:
            x_ref = savgol_filter(x_ref, effective_window, 3, mode="wrap")
            y_ref = savgol_filter(y_ref, effective_window, 3, mode="wrap")
        smoothed_frames.append(
            pd.DataFrame(
                {
                    "GP": gp,
                    "SampleInLap": group["SampleInLap"].to_numpy(),
                    "X_ref_m": x_ref,
                    "Y_ref_m": y_ref,
                }
            )
        )

    if not smoothed_frames:
        return pd.DataFrame(columns=["GP", "SampleInLap", "X_ref_m", "Y_ref_m"])
    return pd.concat(smoothed_frames, ignore_index=True)


def _maximo_circular_adelante(
    curvatura: np.ndarray, paso_inicio: int, paso_fin: int
) -> np.ndarray:
    """Maximo circular de curvatura en [i + paso_inicio, i + paso_fin]."""
    paso_inicio = max(0, int(paso_inicio))
    paso_fin = max(paso_inicio, int(paso_fin))
    ventanas = [np.roll(curvatura, -paso) for paso in range(paso_inicio, paso_fin + 1)]
    return np.max(np.stack(ventanas, axis=0), axis=0)


def _distancia_a_proxima_curva(
    curvatura: np.ndarray, umbral: float, step: float
) -> np.ndarray:
    """Distancia circular en metros hasta la proxima muestra con curvatura alta."""
    n_samples = len(curvatura)
    indices_curva = np.flatnonzero(curvatura >= umbral)
    if indices_curva.size == 0:
        return np.full(n_samples, n_samples * step, dtype=float)

    posiciones = np.arange(n_samples)[:, None]
    pasos_adelante = (indices_curva[None, :] - posiciones) % n_samples
    return pasos_adelante.min(axis=1).astype(float) * step


def _curvatura_por_gp(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    step: float,
    lookahead_distances: tuple[int, ...],
    corner_threshold: float,
) -> dict[str, np.ndarray]:
    """Calcula curvatura y features de look-ahead con diferencias circulares."""
    dx = (np.roll(x_ref, -1) - np.roll(x_ref, 1)) / (2 * step)
    dy = (np.roll(y_ref, -1) - np.roll(y_ref, 1)) / (2 * step)
    ddx = (np.roll(x_ref, -1) - 2 * x_ref + np.roll(x_ref, 1)) / (step**2)
    ddy = (np.roll(y_ref, -1) - 2 * y_ref + np.roll(y_ref, 1)) / (step**2)

    denominador = np.power(dx**2 + dy**2, 1.5)
    curvatura_firmada = np.where(
        denominador > 1e-9,
        (dx * ddy - dy * ddx) / denominador,
        0.0,
    )
    curvatura = np.abs(curvatura_firmada)

    features: dict[str, np.ndarray] = {
        "CurvatureSigned": curvatura_firmada,
        "Curvature": curvatura,
    }
    for distance_m in lookahead_distances:
        steps_ahead = max(1, int(round(distance_m / step)))
        features[f"Curvature_ahead_{distance_m}m"] = np.roll(curvatura, -steps_ahead)

    steps_100m = max(1, int(round(100 / step)))
    steps_250m = max(steps_100m, int(round(250 / step)))
    features["Curvature_max_0_100m"] = _maximo_circular_adelante(
        curvatura, 0, steps_100m
    )
    features["Curvature_max_100_250m"] = _maximo_circular_adelante(
        curvatura, steps_100m, steps_250m
    )
    features["DistanceToNextCorner"] = _distancia_a_proxima_curva(
        curvatura, corner_threshold, step
    )
    return features


def calcular_curvatura_y_lookahead(
    centerline: pd.DataFrame,
    grid_step_meters: float | None = None,
    lookahead_distances_meters: tuple[int, ...] | None = None,
    corner_curvature_threshold: float | None = None,
) -> pd.DataFrame:
    """Calcula curvatura circular y features de anticipacion por GP.

    Recibe:
        centerline: DataFrame con `GP`, `SampleInLap`, `X_ref_m` e `Y_ref_m`.
        grid_step_meters: Separacion entre muestras consecutivas de la malla.
        lookahead_distances_meters: Distancias de anticipacion en metros.
        corner_curvature_threshold: Curvatura minima para considerar curva.

    Devuelve:
        Un `DataFrame` con `X_ref_m`, `Y_ref_m` y las features de geometria
        por (GP, SampleInLap).
    """
    step = float(
        grid_step_meters
        if grid_step_meters is not None
        else config.signal.grid_step_meters
    )
    lookahead_distances = tuple(
        lookahead_distances_meters
        if lookahead_distances_meters is not None
        else config.signal.lookahead_distances_meters
    )
    corner_threshold = float(
        corner_curvature_threshold
        if corner_curvature_threshold is not None
        else config.signal.corner_curvature_threshold
    )

    geometry_frames: list[pd.DataFrame] = []
    for gp, group in centerline.groupby("GP", sort=False):
        group = group.sort_values("SampleInLap").reset_index(drop=True)
        features = _curvatura_por_gp(
            group["X_ref_m"].to_numpy(dtype=float),
            group["Y_ref_m"].to_numpy(dtype=float),
            step,
            lookahead_distances,
            corner_threshold,
        )
        geometry_frame = pd.DataFrame(features)
        geometry_frame.insert(0, "Y_ref_m", group["Y_ref_m"].to_numpy(dtype=float))
        geometry_frame.insert(0, "X_ref_m", group["X_ref_m"].to_numpy(dtype=float))
        geometry_frame.insert(0, "SampleInLap", group["SampleInLap"].to_numpy())
        geometry_frame.insert(0, "GP", gp)
        geometry_frames.append(geometry_frame)

    if not geometry_frames:
        return pd.DataFrame(columns=GEOMETRY_COLUMNS)
    return pd.concat(geometry_frames, ignore_index=True)


def construir_geometria_circuitos_desde_raw(
    raw_files: list[Path],
) -> pd.DataFrame:
    """Construye la tabla de geometria leyendo solo columnas espaciales del raw.

    Recibe:
        raw_files: Lista de parquets raw de la fase 1.

    Devuelve:
        Un `DataFrame` con la geometria (curvatura y look-ahead) por GP.
    """
    lap_frames: list[pd.DataFrame] = []
    for raw_file in raw_files:
        schema_names = pq.ParquetFile(raw_file).schema.names
        available_columns = [
            column
            for column in [*RAW_GEOMETRY_COLUMNS, *POSITION_QUALITY_COLUMNS]
            if column in schema_names
        ]
        if not set(RAW_GEOMETRY_COLUMNS).issubset(available_columns):
            continue

        raw_data = pd.read_parquet(raw_file, columns=available_columns)
        raw_data = _descartar_posiciones_invalidas(raw_data)
        lap_frames.append(raw_data[RAW_GEOMETRY_COLUMNS])

    if not lap_frames:
        return pd.DataFrame(columns=GEOMETRY_COLUMNS)

    laps_df = pd.concat(lap_frames, ignore_index=True)
    centerline = construir_linea_central_circuito(laps_df)
    return calcular_curvatura_y_lookahead(centerline)


def _construir_indice_espacial_gp(
    gp_geometry: pd.DataFrame,
) -> tuple[cKDTree, np.ndarray]:
    """Construye el cKDTree de la centerline de un GP y sus SampleInLap asociados."""
    reference_xy = gp_geometry[["X_ref_m", "Y_ref_m"]].to_numpy(dtype=float)
    return cKDTree(reference_xy), gp_geometry["SampleInLap"].to_numpy()


def _proyectar_muestras_a_centerline(
    lap_xy_m: np.ndarray,
    lap_samples: np.ndarray | None,
    tree: cKDTree,
    reference_samples: np.ndarray,
    window_samples: int,
    max_distance_m: float,
) -> np.ndarray:
    """Devuelve el SampleInLap de la centerline mas cercano a cada (X, Y).

    Se consultan los `k` vecinos mas cercanos (ordenados por distancia). Si se
    conoce el progreso `SampleInLap`, se prefiere el primer vecino cuya distancia
    circular en muestras cae dentro de `window_samples` y a menos de
    `max_distance_m`: en horquillas o cruces el tramo opuesto puede estar mas
    cerca en (X, Y) pero queda lejos en progreso de vuelta. Si ningun vecino
    cumple, se usa el vecino global mas cercano.
    """
    n_reference = len(reference_samples)
    k = min(PROJECTION_NEIGHBOURS, n_reference)
    distances, positions = tree.query(lap_xy_m, k=k)
    distances = distances.reshape(len(lap_xy_m), k)
    positions = positions.reshape(len(lap_xy_m), k)
    chosen = positions[:, 0]
    if lap_samples is None:
        return reference_samples[chosen]

    sample_gap = np.abs(reference_samples[positions] - lap_samples[:, None])
    circular_gap = np.minimum(sample_gap, n_reference - sample_gap)
    acceptable = (circular_gap <= window_samples) & (distances <= max_distance_m)
    has_acceptable = acceptable.any(axis=1)
    first_acceptable = acceptable.argmax(axis=1)
    rows = np.arange(len(lap_xy_m))
    chosen = np.where(has_acceptable, positions[rows, first_acceptable], chosen)
    return reference_samples[chosen]


def _mascara_posicion_proyectable(
    lap_data: pd.DataFrame, lap_xy_m: np.ndarray
) -> np.ndarray:
    """Filas con (X, Y) finito, no obsoleto y no congelado en movimiento.

    Una posicion congelada se proyectaria siempre al mismo punto de la
    centerline; esas filas usan su propio `SampleInLap`.
    """
    projectable = np.isfinite(lap_xy_m).all(axis=1)
    if "quality_position_stale" in lap_data.columns:
        stale = pd.to_numeric(lap_data["quality_position_stale"], errors="coerce")
        projectable &= stale.fillna(0).to_numpy() == 0
    if "Speed" in lap_data.columns:
        # Mismo criterio que quality_position_stale: (X, Y) en unidades crudas.
        raw_xy = lap_data[["X", "Y"]].to_numpy(dtype=float)
        speed = pd.to_numeric(lap_data["Speed"], errors="coerce").to_numpy(dtype=float)
        step = np.full(len(raw_xy), np.inf)
        step[1:] = np.hypot(*np.diff(raw_xy, axis=0).T)
        frozen = (step < 1e-3) & (
            speed > config.quality.min_speed_for_frozen_position_kmh
        )
        projectable &= ~frozen
    return projectable


def proyectar_geometria_a_vuelta(
    lap_data: pd.DataFrame,
    circuit_geometry: pd.DataFrame | None,
    position_scale_to_meters: float | None = None,
    kdtree_cache: dict | None = None,
) -> pd.DataFrame:
    """Anade curvatura y look-ahead del circuito proyectando cada muestra en (X, Y).

    Unir por `SampleInLap` arrastra la deriva acumulada de `Distance` (40-50 m al
    final de vuelta en Monaco). Aqui cada muestra se asigna al punto de la
    centerline mas cercano a su posicion real. Si faltan `X`/`Y` en la vuelta o
    `X_ref_m`/`Y_ref_m` en la geometria (o una muestra no tiene posicion), se
    usa su propio `SampleInLap` como antes.

    Recibe:
        lap_data: Muestras de una vuelta con `GP`, `SampleInLap` y opcionalmente `X`, `Y`.
        circuit_geometry: Tabla de `calcular_curvatura_y_lookahead`.
        position_scale_to_meters: Factor para pasar `X`, `Y` de la vuelta a metros.
        kdtree_cache: Diccionario opcional `GP -> (cKDTree, SampleInLap)` reutilizable.

    Devuelve:
        Copia de `lap_data` con las columnas de geometria (sin `X_ref_m`/`Y_ref_m`).
    """
    if circuit_geometry is None or circuit_geometry.empty or "GP" not in lap_data:
        return lap_data

    feature_columns = [
        column for column in circuit_geometry.columns if column not in REFERENCE_COLUMNS
    ]
    scale = float(
        position_scale_to_meters
        if position_scale_to_meters is not None
        else config.signal.position_scale_to_meters
    )
    window_samples = int(
        round(
            config.signal.centerline_projection_window_meters
            / config.signal.grid_step_meters
        )
    )
    max_distance_m = config.signal.centerline_projection_max_distance_meters
    can_project = {"X", "Y"}.issubset(lap_data.columns) and {
        "X_ref_m",
        "Y_ref_m",
    }.issubset(circuit_geometry.columns)
    cache = kdtree_cache if kdtree_cache is not None else {}

    matched_samples = pd.to_numeric(lap_data["SampleInLap"], errors="coerce")
    matched_samples = matched_samples.to_numpy(dtype=float).copy()
    if can_project:
        lap_xy_m = lap_data[["X", "Y"]].to_numpy(dtype=float) * scale
        has_position = _mascara_posicion_proyectable(lap_data, lap_xy_m)
        gp_values = lap_data["GP"].to_numpy()
        for gp in pd.unique(gp_values):
            rows = np.flatnonzero((gp_values == gp) & has_position)
            gp_geometry = circuit_geometry[circuit_geometry["GP"] == gp]
            if rows.size == 0 or gp_geometry.empty:
                continue
            if gp not in cache:
                cache[gp] = _construir_indice_espacial_gp(gp_geometry)
            tree, reference_samples = cache[gp]
            # El progreso SampleInLap solo es fiable si la vuelta mide lo mismo
            # que la centerline (vueltas truncadas caen al vecino global).
            comparable = abs(len(rows) - len(reference_samples)) <= window_samples
            matched_samples[rows] = _proyectar_muestras_a_centerline(
                lap_xy_m[rows],
                matched_samples[rows] if comparable else None,
                tree,
                reference_samples,
                window_samples,
                max_distance_m,
            )

    geometry_index = pd.MultiIndex.from_frame(
        circuit_geometry[["GP", "SampleInLap"]].astype({"SampleInLap": float})
    )
    lookup = pd.MultiIndex.from_arrays([lap_data["GP"].to_numpy(), matched_samples])
    geometry_values = (
        circuit_geometry[feature_columns]
        .set_axis(geometry_index)
        .reindex(lookup)
        .fillna(0.0)
    )
    projected = lap_data.copy()
    projected[feature_columns] = geometry_values.to_numpy()
    return projected
