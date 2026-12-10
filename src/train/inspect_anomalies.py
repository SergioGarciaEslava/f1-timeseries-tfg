"""Fase 8: inspeccion visual offline de vueltas anomalas."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import config
from src.train.artifact_paths import (
    ANOMALY_SCORES_FILE,
    FINAL_DATASET_FILE,
    LAP_SUMMARY_FILE,
)
from src.utils import asegurar_directorios, imprimir_fase, crear_nombre_seguro

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.train import plot_style as style

ANOMALY_BY_LAP_FILE = LAP_SUMMARY_FILE
INSPECTION_SUMMARY_FILE = config.paths.anomaly_dir / "inspected_anomalies_summary.csv"
ANOMALY_PLOTS_OUTPUT_DIR = config.paths.anomaly_dir / "plots"
TELEMETRY_COLUMNS = [
    "LapUID",
    "SampleInLap",
    "Distance",
    "Speed",
    "Throttle",
    "Brake",
    "RPM",
    "X",
    "Y",
]
REFERENCE_METADATA_COLUMNS = [
    "LapUID",
    "Stint",
    "Compound",
    "TyreLife",
    "FreshTyre",
]
REQUIRED_TELEMETRY_COLUMNS = {"LapUID", "SampleInLap", "Distance"}


def cargar_tablas_entrada() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Carga las tablas ligeras necesarias para la fase de inspeccion de anomalias.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion o `None` si no hay resultado.
    """
    required_files = [
        ANOMALY_SCORES_FILE,
        ANOMALY_BY_LAP_FILE,
    ]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        print("Anomaly inspection skipped. Missing required files:")
        for path in missing_files:
            print(f" - {path}")
        return None

    anomaly_scores = pd.read_parquet(ANOMALY_SCORES_FILE)
    anomaly_by_lap = pd.read_parquet(ANOMALY_BY_LAP_FILE)

    required_score_columns = {"LapUID", "SampleInLap", "anomaly_score"}
    required_lap_columns = {
        "LapUID",
        "Driver",
        "GP",
        "Year",
        "mean_anomaly_score",
        "max_anomaly_score",
    }

    missing_scores = sorted(required_score_columns - set(anomaly_scores.columns))
    missing_laps = sorted(required_lap_columns - set(anomaly_by_lap.columns))

    if missing_scores:
        print(
            f"Anomaly inspection skipped. Missing columns in anomaly scores: {missing_scores}"
        )
        return None
    if missing_laps:
        print(
            f"Anomaly inspection skipped. Missing columns in lap summary: {missing_laps}"
        )
        return None

    return anomaly_scores, anomaly_by_lap


def obtener_columnas_telemetria_disponibles(dataset_path: Path) -> list[str]:
    """Devuelve las columnas disponibles en el parquet final sin cargar sus filas.

    Recibe:
        dataset_path: Ruta al parquet que contiene la telemetria final.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    schema_columns = pq.ParquetFile(dataset_path).schema_arrow.names
    return [column for column in TELEMETRY_COLUMNS if column in schema_columns]


def obtener_columnas_metadata_disponibles(dataset_path: Path) -> list[str]:
    """Devuelve las columnas de metadata de vuelta disponibles en el parquet final."""
    schema_columns = pq.ParquetFile(dataset_path).schema_arrow.names
    return [column for column in REFERENCE_METADATA_COLUMNS if column in schema_columns]


def cargar_metadata_vueltas_requerida(
    dataset_path: Path, lap_uids: list[str] | None = None
) -> pd.DataFrame:
    """Lee solo la metadata ligera necesaria para elegir vueltas de referencia."""
    available_columns = obtener_columnas_metadata_disponibles(dataset_path)
    if not available_columns:
        return pd.DataFrame(columns=REFERENCE_METADATA_COLUMNS)

    filters = None
    if lap_uids is not None:
        unique_laps = list(dict.fromkeys(str(lap_uid) for lap_uid in lap_uids))
        if not unique_laps:
            return pd.DataFrame(columns=available_columns)
        filters = [("LapUID", "in", unique_laps)]

    return pd.read_parquet(
        dataset_path,
        columns=available_columns,
        filters=filters,
    )


def cargar_telemetria_requerida(
    dataset_path: Path, lap_uids: list[str]
) -> pd.DataFrame:
    """Lee solo las vueltas y columnas necesarias para la inspeccion visual.

    Recibe:
        dataset_path: Ruta al parquet que contiene la telemetria final.
        lap_uids: Lista de identificadores de vuelta que se quieren recuperar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    unique_laps = list(dict.fromkeys(str(lap_uid) for lap_uid in lap_uids))
    available_columns = obtener_columnas_telemetria_disponibles(dataset_path)

    if not unique_laps or not available_columns:
        return pd.DataFrame(columns=available_columns or TELEMETRY_COLUMNS)

    return pd.read_parquet(
        dataset_path,
        columns=available_columns,
        filters=[("LapUID", "in", unique_laps)],
    )


def construir_tabla_metadata_vueltas(
    anomaly_by_lap: pd.DataFrame, dataset_path: Path
) -> pd.DataFrame:
    """Completa la tabla por vuelta con metadata ligera leida del parquet final."""
    metadata = cargar_metadata_vueltas_requerida(dataset_path)
    if metadata.empty:
        completed = anomaly_by_lap.copy()
        for column in REFERENCE_METADATA_COLUMNS:
            if column != "LapUID" and column not in completed.columns:
                completed[column] = pd.NA
        return completed

    metadata = metadata.drop_duplicates(subset=["LapUID"], keep="first")
    merged = anomaly_by_lap.merge(metadata, on="LapUID", how="left")

    ordered_columns = [
        "LapUID",
        "Year",
        "GP",
        "Driver",
        "LapNumber",
        "mean_anomaly_score",
        "max_anomaly_score",
        "max_severity",
        "Stint",
        "Compound",
        "TyreLife",
        "FreshTyre",
    ]
    remaining_columns = [
        column for column in merged.columns if column not in ordered_columns
    ]
    return merged[ordered_columns + remaining_columns]


def construir_tabla_puntuacion_vueltas(anomaly_scores: pd.DataFrame) -> pd.DataFrame:
    """Construye estadisticos por vuelta a partir de scores por muestra.

    Recibe:
        anomaly_scores: Tabla con scores de anomalia por muestra.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    group_columns = [
        column
        for column in ["LapUID", "Year", "GP", "Driver", "LapNumber"]
        if column in anomaly_scores.columns
    ]
    lap_scores = (
        anomaly_scores.groupby(group_columns, dropna=False)
        .agg(
            mean_anomaly_score=("anomaly_score", "mean"),
            max_anomaly_score=("anomaly_score", "max"),
            sample_count=("anomaly_score", "size"),
        )
        .reset_index()
    )
    return lap_scores.sort_values(
        ["mean_anomaly_score", "max_anomaly_score"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)


def seleccionar_vueltas_anomalas_principales(
    anomaly_by_lap: pd.DataFrame,
) -> pd.DataFrame:
    """Selecciona las vueltas mas anomalas usando el ranking configurado.

    Recibe:
        anomaly_by_lap: Tabla resumen con scores agregados por vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if "max_severity" in anomaly_by_lap.columns:
        ranking = (
            anomaly_by_lap.assign(
                _severity_rank=anomaly_by_lap["max_severity"]
                .map({"normal": 0, "warning": 1, "high": 2})
                .fillna(0)
            )
            .sort_values(
                ["_severity_rank", "max_anomaly_score"],
                ascending=[False, False],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
    else:
        ranking = anomaly_by_lap.sort_values(
            "max_anomaly_score",
            ascending=False,
            kind="mergesort",
        ).reset_index(drop=True)
    return ranking.head(int(config.anomaly.plots_top_laps)).copy()


def buscar_vuelta_referencia_trazado(
    target_lap: pd.Series,
    lap_scores: pd.DataFrame,
) -> tuple[pd.Series | None, str]:
    """Busca una vuelta alternativa solo para pintar el trazado con el criterio antiguo."""
    base_filter = lap_scores["LapUID"] != target_lap["LapUID"]
    same_driver_filter = base_filter & (lap_scores["Driver"] == target_lap["Driver"])
    scope_filters = [
        (
            "same_driver_same_gp",
            same_driver_filter & (lap_scores["GP"] == target_lap["GP"]),
        ),
        (
            "same_driver_same_year",
            same_driver_filter & (lap_scores["Year"] == target_lap["Year"]),
        ),
    ]

    for scope_name, scope_filter in scope_filters:
        candidates = lap_scores.loc[scope_filter].copy()
        if candidates.empty:
            continue

        candidates["mean_anomaly_score_rank"] = pd.to_numeric(
            candidates["mean_anomaly_score"],
            errors="coerce",
        ).fillna(float("inf"))
        candidates["lap_uid_rank"] = candidates["LapUID"].astype(str)
        candidates = candidates.sort_values(
            ["mean_anomaly_score_rank", "lap_uid_rank"],
            ascending=[True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        return candidates.iloc[0].copy(), scope_name

    return None, "not_found"


def resolver_pares_inspeccion(
    top_laps: pd.DataFrame,
    lap_scores: pd.DataFrame,
) -> tuple[
    list[tuple[pd.Series, pd.Series | None, dict[str, object], pd.Series | None, str]],
    list[str],
]:
    """Resuelve referencias antes de cargar la telemetria necesaria para inspeccion.

    Recibe:
        top_laps: Tabla con las vueltas anomalas seleccionadas para inspeccion.
        lap_scores: Tabla con puntuaciones agregadas por vuelta.

    Devuelve:
        Una `Series` con el resultado calculado.
    """
    inspection_pairs: list[
        tuple[pd.Series, pd.Series | None, dict[str, object], pd.Series | None, str]
    ] = []
    required_lap_uids: list[str] = []

    for _, target_lap in top_laps.iterrows():
        reference_lap, match_details = buscar_vuelta_referencia(target_lap, lap_scores)
        track_reference_lap = reference_lap
        track_reference_scope = (
            str(match_details["reference_match_scope"])
            if reference_lap is not None
            else "not_found"
        )
        if reference_lap is None:
            track_reference_lap, track_reference_scope = (
                buscar_vuelta_referencia_trazado(target_lap, lap_scores)
            )

        inspection_pairs.append(
            (
                target_lap,
                reference_lap,
                match_details,
                track_reference_lap,
                track_reference_scope,
            )
        )
        required_lap_uids.append(str(target_lap["LapUID"]))
        if reference_lap is not None:
            required_lap_uids.append(str(reference_lap["LapUID"]))
        if track_reference_lap is not None:
            required_lap_uids.append(str(track_reference_lap["LapUID"]))

    deduplicated_laps = list(dict.fromkeys(required_lap_uids))
    return inspection_pairs, deduplicated_laps


def valor_disponible(value: object) -> bool:
    """Devuelve si un valor se puede usar en el ranking contextual."""
    return not pd.isna(value)


def calcular_coincidencia(target_value: object, candidate_value: object) -> int:
    """Marca con 1 una coincidencia contextual util y con 0 el resto."""
    if not valor_disponible(target_value) or not valor_disponible(candidate_value):
        return 0
    return int(target_value == candidate_value)


def calcular_diferencia_absoluta(
    target_value: object, candidate_value: object
) -> float:
    """Calcula la diferencia absoluta o devuelve infinito si falta algun valor."""
    if not valor_disponible(target_value) or not valor_disponible(candidate_value):
        return float("inf")
    return float(abs(float(target_value) - float(candidate_value)))


def formatear_valor_score(value: object) -> str:
    """Convierte un valor de ranking a una cadena corta para el resumen."""
    if value == float("inf") or pd.isna(value):
        return "na"
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):.6f}"
    return str(value)


def enriquecer_candidatos_referencia(
    target_lap: pd.Series, candidates: pd.DataFrame
) -> pd.DataFrame:
    """Calcula columnas auxiliares para ordenar candidatos de referencia."""
    if candidates.empty:
        return candidates.copy()

    enriched = candidates.copy()
    enriched["same_compound"] = enriched["Compound"].apply(
        lambda value: calcular_coincidencia(target_lap.get("Compound"), value)
    )
    enriched["same_fresh_tyre"] = enriched["FreshTyre"].apply(
        lambda value: calcular_coincidencia(target_lap.get("FreshTyre"), value)
    )
    enriched["same_stint"] = enriched["Stint"].apply(
        lambda value: calcular_coincidencia(target_lap.get("Stint"), value)
    )
    enriched["tyre_life_diff"] = enriched["TyreLife"].apply(
        lambda value: calcular_diferencia_absoluta(target_lap.get("TyreLife"), value)
    )
    enriched["lap_number_diff"] = enriched["LapNumber"].apply(
        lambda value: calcular_diferencia_absoluta(target_lap.get("LapNumber"), value)
    )
    enriched["has_tyre_life_diff"] = (
        enriched["tyre_life_diff"].apply(np.isfinite).astype(int)
    )
    enriched["has_lap_number_diff"] = (
        enriched["lap_number_diff"].apply(np.isfinite).astype(int)
    )
    enriched["lap_number_signed_diff"] = enriched["LapNumber"].apply(
        lambda value: (
            float(value) - float(target_lap["LapNumber"])
            if valor_disponible(value) and valor_disponible(target_lap.get("LapNumber"))
            else 0.0
        )
    )
    enriched["mean_anomaly_score_rank"] = pd.to_numeric(
        enriched["mean_anomaly_score"],
        errors="coerce",
    ).fillna(float("inf"))
    enriched["lap_uid_rank"] = enriched["LapUID"].astype(str)
    return enriched


def ordenar_candidatos_referencia(
    candidates: pd.DataFrame,
    scope: str = "",
) -> pd.DataFrame:
    """Ordena candidatos con un ranking explicable y estable."""
    if scope == "same_driver_same_stint_adjacent":
        # Prioridad: vecindad temporal (abs diff, luego N-1 antes que N+1)
        candidates["_abs_lap_diff"] = candidates["lap_number_signed_diff"].abs()
        sort_columns = [
            "_abs_lap_diff",
            "lap_number_signed_diff",
            "mean_anomaly_score_rank",
            "lap_uid_rank",
        ]
        ascending = [True, True, True, True]
    else:
        sort_columns = [
            "same_compound",
            "same_fresh_tyre",
            "same_stint",
            "has_tyre_life_diff",
            "tyre_life_diff",
            "has_lap_number_diff",
            "lap_number_diff",
            "mean_anomaly_score_rank",
            "lap_uid_rank",
        ]
        ascending = [False, False, False, False, True, False, True, True, True]

    return candidates.sort_values(
        sort_columns, ascending=ascending, kind="mergesort"
    ).reset_index(drop=True)


def construir_score_matching(reference_lap: pd.Series) -> str:
    """Resume el ranking ganador en una cadena corta para el CSV final."""
    parts = [
        f"compound={formatear_valor_score(reference_lap.get('same_compound', 0))}",
        f"fresh={formatear_valor_score(reference_lap.get('same_fresh_tyre', 0))}",
        f"stint={formatear_valor_score(reference_lap.get('same_stint', 0))}",
        f"tyre_life_diff={formatear_valor_score(reference_lap.get('tyre_life_diff', float('inf')))}",
        f"lap_diff={formatear_valor_score(reference_lap.get('lap_number_diff', float('inf')))}",
        f"lap_signed_diff={formatear_valor_score(reference_lap.get('lap_number_signed_diff', float('inf')))}",
        f"ref_mean={formatear_valor_score(reference_lap.get('mean_anomaly_score_rank', reference_lap.get('mean_anomaly_score', float('inf'))))}",
    ]
    return "|".join(parts)


def buscar_mejor_candidato_en_ambito(
    target_lap: pd.Series,
    lap_scores: pd.DataFrame,
    scope_name: str,
    scope_filter: pd.Series,
) -> tuple[pd.Series | None, dict[str, object]]:
    """Busca el mejor candidato dentro de un ambito concreto."""
    candidates = lap_scores.loc[scope_filter].copy()
    if candidates.empty:
        return None, {}

    ranked_candidates = ordenar_candidatos_referencia(
        enriquecer_candidatos_referencia(target_lap, candidates),
        scope=scope_name,
    )
    reference_lap = ranked_candidates.iloc[0].copy()
    return reference_lap, {
        "reference_match_scope": scope_name,
        "reference_match_score": construir_score_matching(reference_lap),
    }


def buscar_vuelta_referencia(
    target_lap: pd.Series, lap_scores: pd.DataFrame
) -> tuple[pd.Series | None, dict[str, object]]:
    """Busca una vuelta de referencia contextual con mismo piloto y contexto cercano.

    Recibe:
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        lap_scores: Tabla con puntuaciones agregadas por vuelta.

    Devuelve:
        Una `Series` con el resultado calculado o `None` y un diccionario con el detalle del matching.
    """
    base_filter = lap_scores["LapUID"] != target_lap["LapUID"]
    same_driver_filter = base_filter & (lap_scores["Driver"] == target_lap["Driver"])

    # Ambito 0: vecindad temporal dentro del mismo stint.
    # Criterio de "normalidad": anomaly_rate <= 2% en vez de max_severity=="normal".
    # Con q=0.99, el 98.9% de vueltas tienen al menos 1 sample anomalo, asi que
    # exigir severity perfecta descarta casi todos los candidatos. El 2% permite
    # vueltas con comportamiento global claramente normal (mean_score ~0.73 vs
    # ~2.0+ de las target).
    same_stint_filter = (
        same_driver_filter
        & (lap_scores["Year"] == target_lap["Year"])
        & (lap_scores["GP"] == target_lap["GP"])
        & (lap_scores["Stint"] == target_lap.get("Stint"))
        & (lap_scores["Compound"] == target_lap.get("Compound"))
        & (lap_scores["anomaly_rate"] <= 0.02)
    )

    if target_lap.get("FreshTyre") is not None and pd.notna(
        target_lap.get("FreshTyre")
    ):
        same_stint_filter = same_stint_filter & (
            lap_scores["FreshTyre"] == target_lap["FreshTyre"]
        )

    reference_lap, match_details = buscar_mejor_candidato_en_ambito(
        target_lap=target_lap,
        lap_scores=lap_scores,
        scope_name="same_driver_same_stint_adjacent",
        scope_filter=same_stint_filter,
    )
    if reference_lap is not None:
        return reference_lap, match_details

    scope_filters = [
        (
            "same_driver_same_year_gp",
            same_driver_filter
            & (lap_scores["Year"] == target_lap["Year"])
            & (lap_scores["GP"] == target_lap["GP"]),
        ),
        (
            "same_driver_same_gp",
            same_driver_filter & (lap_scores["GP"] == target_lap["GP"]),
        ),
    ]

    for scope_name, scope_filter in scope_filters:
        reference_lap, match_details = buscar_mejor_candidato_en_ambito(
            target_lap=target_lap,
            lap_scores=lap_scores,
            scope_name=scope_name,
            scope_filter=scope_filter,
        )
        if reference_lap is not None:
            return reference_lap, match_details

    return None, {
        "reference_match_scope": "not_found",
        "reference_match_score": "",
    }


def unir_muestras_vuelta(
    final_dataset: pd.DataFrame, anomaly_scores: pd.DataFrame, lap_uid: str
) -> pd.DataFrame:
    """Une telemetria y scores de anomalia para una vuelta usando claves locales.

    Recibe:
        final_dataset: DataFrame con la telemetria final ya cargada.
        anomaly_scores: Tabla con scores de anomalia por muestra.
        lap_uid: Identificador unico de la vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    telemetry = final_dataset.loc[final_dataset["LapUID"] == lap_uid].copy()
    scores = anomaly_scores.loc[anomaly_scores["LapUID"] == lap_uid].copy()

    if telemetry.empty or scores.empty:
        return pd.DataFrame()

    merge_keys = ["LapUID", "SampleInLap"]
    merged = telemetry.merge(
        scores[merge_keys + ["anomaly_score"]], on=merge_keys, how="inner"
    )
    if merged.empty:
        return merged

    sort_columns = [
        column for column in ["Distance", "SampleInLap"] if column in merged.columns
    ]
    merged = merged.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    return merged


def preparar_tabla_distancia(lap_samples: pd.DataFrame) -> pd.DataFrame:
    """Conserva distancias validas y fuerza un eje monotono para interpolar.

    Recibe:
        lap_samples: Muestras temporales de una vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    distance_frame = lap_samples.dropna(subset=["Distance"]).copy()
    if distance_frame.empty:
        return distance_frame

    distance_frame = distance_frame.sort_values("Distance", kind="mergesort")
    distance_frame = distance_frame.drop_duplicates(subset=["Distance"], keep="first")
    return distance_frame.reset_index(drop=True)


def interpolar_serie_referencia(
    anomaly_frame: pd.DataFrame,
    reference_frame: pd.DataFrame,
    column_name: str,
) -> np.ndarray:
    """Interpola una senal de referencia sobre la malla de distancia de la vuelta anomala.

    Recibe:
        anomaly_frame: `DataFrame` con la informacion que se procesa en `anomaly_frame`.
        reference_frame: Tabla de referencia que se quiere interpolar.
        column_name: Nombre de la columna o canal que se quiere tratar.

    Devuelve:
        Resultado tipado como `np.ndarray`.
    """
    if (
        column_name not in anomaly_frame.columns
        or column_name not in reference_frame.columns
    ):
        return np.full(len(anomaly_frame), np.nan)

    reference_valid = reference_frame.dropna(subset=[column_name]).copy()
    if len(reference_valid) < 2:
        return np.full(len(anomaly_frame), np.nan)

    return np.interp(
        anomaly_frame["Distance"].to_numpy(dtype=float),
        reference_valid["Distance"].to_numpy(dtype=float),
        reference_valid[column_name].to_numpy(dtype=float),
    )


def construir_tabla_alineada(
    anomaly_samples: pd.DataFrame, reference_samples: pd.DataFrame
) -> pd.DataFrame:
    """Alinea la vuelta de referencia con la vuelta anomala por interpolacion en distancia.

    Recibe:
        anomaly_samples: `DataFrame` con la informacion que se procesa en `anomaly_samples`.
        reference_samples: Muestras de la vuelta de referencia.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    anomaly_frame = preparar_tabla_distancia(anomaly_samples)
    reference_frame = preparar_tabla_distancia(reference_samples)

    if len(anomaly_frame) < 2 or len(reference_frame) < 2:
        return pd.DataFrame()

    aligned = pd.DataFrame()
    aligned["Distance"] = anomaly_frame["Distance"].to_numpy(dtype=float)

    for column_name in ["Speed", "Throttle", "Brake", "RPM", "anomaly_score", "X", "Y"]:
        if column_name in anomaly_frame.columns:
            aligned[f"anomaly_{column_name}"] = anomaly_frame[column_name].to_numpy()
        else:
            aligned[f"anomaly_{column_name}"] = np.nan

        aligned[f"reference_{column_name}"] = interpolar_serie_referencia(
            anomaly_frame=anomaly_frame,
            reference_frame=reference_frame,
            column_name=column_name,
        )

    aligned["speed_delta"] = aligned["anomaly_Speed"] - aligned["reference_Speed"]
    aligned["throttle_delta"] = (
        aligned["anomaly_Throttle"] - aligned["reference_Throttle"]
    )
    aligned["brake_delta"] = aligned["anomaly_Brake"] - aligned["reference_Brake"]
    return aligned


def guardar_figura_principal(
    aligned_frame: pd.DataFrame,
    target_lap: pd.Series,
    reference_lap: pd.Series,
    reference_mode: str,
    output_path: Path,
) -> None:
    """Guarda la figura principal de comparacion con telemetria y score de anomalia.

    Recibe:
        aligned_frame: Tabla ya alineada para generar figuras.
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        reference_lap: `Series` con los datos de entrada de `reference_lap`.
        reference_mode: Cadena de texto asociada a `reference_mode`.
        output_path: Ruta donde se guardara la figura.

    Devuelve:
        No devuelve ningun valor.
    """
    metric_rows = [
        ("Speed", "Speed (km/h)"),
        ("Throttle", "Throttle (%)"),
        ("Brake", "Brake"),
        ("RPM", "RPM"),
        ("anomaly_score", "Score de anomalía"),
    ]

    figure, axes = plt.subplots(
        len(metric_rows), 1, figsize=style.FIGSIZE_STACK, sharex=True
    )

    # Banda tenue centrada en la distancia con mayor score de anomalia, comun a
    # todos los paneles, para situar visualmente la region mas anomala.
    score_series = aligned_frame.get("anomaly_anomaly_score")
    peak_distance = None
    if score_series is not None and score_series.notna().any():
        peak_distance = float(aligned_frame.loc[score_series.idxmax(), "Distance"])
        distance_span = float(
            aligned_frame["Distance"].max() - aligned_frame["Distance"].min()
        )
        band_half_width = max(distance_span * 0.015, 1.0)

    for axis, (metric_name, axis_label) in zip(axes, metric_rows):
        if peak_distance is not None:
            axis.axvspan(
                peak_distance - band_half_width,
                peak_distance + band_half_width,
                color=style.COLOR_HIGHLIGHT,
                alpha=0.12,
                zorder=0,
                label="_nolegend_",
            )
        axis.plot(
            aligned_frame["Distance"],
            aligned_frame[f"anomaly_{metric_name}"],
            label=f"Vuelta anómala {target_lap['LapUID']}",
            linewidth=1.8,
            color=style.COLOR_ANOMALY,
        )
        axis.plot(
            aligned_frame["Distance"],
            aligned_frame[f"reference_{metric_name}"],
            label=f"Vuelta de referencia {reference_lap['LapUID']}",
            linewidth=1.5,
            color=style.COLOR_REFERENCE,
            alpha=0.9,
        )
        axis.set_ylabel(axis_label)

    reference_context = []
    for label, column_name in [
        ("Compound", "Compound"),
        ("FreshTyre", "FreshTyre"),
        ("Stint", "Stint"),
        ("TyreLife", "TyreLife"),
    ]:
        value = reference_lap.get(column_name, pd.NA)
        if valor_disponible(value):
            reference_context.append(f"{label}={value}")

    title_lines = [
        "Vuelta anómala frente a vuelta de referencia",
        (
            f"Driver={target_lap['Driver']} | GP={target_lap['GP']} | Year={target_lap['Year']} | "
            f"reference_scope={reference_mode}"
        ),
    ]
    if reference_context:
        title_lines.append(" | ".join(reference_context))

    axes[0].set_title("\n".join(title_lines))
    axes[-1].set_xlabel("Distancia (m)")

    handles, labels = axes[0].get_legend_handles_labels()
    if peak_distance is not None:
        handles.append(Patch(color=style.COLOR_HIGHLIGHT, alpha=0.12))
        labels.append("Región de score máximo")
    axes[0].legend(handles, labels, loc="upper right")

    figure.tight_layout()
    style.finalize(figure, output_path)


def guardar_figura_delta(
    aligned_frame: pd.DataFrame, target_lap: pd.Series, output_path: Path
) -> None:
    """Guarda la figura de deltas frente a la vuelta de referencia elegida.

    Recibe:
        aligned_frame: Tabla ya alineada para generar figuras.
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        output_path: Ruta donde se guardara la figura.

    Devuelve:
        No devuelve ningun valor.
    """
    metric_rows = [
        ("speed_delta", "Δ Speed (km/h)"),
        ("throttle_delta", "Δ Throttle (%)"),
        ("brake_delta", "Δ Brake"),
    ]

    figure, axes = plt.subplots(
        len(metric_rows), 1, figsize=style.FIGSIZE_STACK_SMALL, sharex=True
    )

    for axis, (column_name, axis_label) in zip(axes, metric_rows):
        axis.plot(
            aligned_frame["Distance"],
            aligned_frame[column_name],
            linewidth=1.6,
            color=style.COLOR_PRIMARY,
        )
        axis.axhline(
            0.0, color=style.COLOR_ZERO_LINE, linewidth=0.9, linestyle="--", alpha=0.7
        )
        axis.set_ylabel(axis_label)

    axes[0].set_title(
        f"Deltas de telemetría (anómala − referencia): {target_lap['LapUID']}"
    )
    axes[-1].set_xlabel("Distancia (m)")

    figure.tight_layout()
    style.finalize(figure, output_path)


def _calcular_transformacion_procrustes(
    anomaly_points: np.ndarray,
    reference_points: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
    """Calcula rotacion, escala y centros para alinear referencia contra anomalia."""
    if len(anomaly_points) < 2 or len(reference_points) < 2:
        return None

    anomaly_center = anomaly_points.mean(axis=0)
    reference_center = reference_points.mean(axis=0)
    anomaly_centered = anomaly_points - anomaly_center
    reference_centered = reference_points - reference_center

    anomaly_norm = float(np.linalg.norm(anomaly_centered))
    reference_norm = float(np.linalg.norm(reference_centered))
    if anomaly_norm == 0.0 or reference_norm == 0.0:
        return None

    anomaly_normalized = anomaly_centered / anomaly_norm
    reference_normalized = reference_centered / reference_norm
    u_matrix, _, vt_matrix = np.linalg.svd(reference_normalized.T @ anomaly_normalized)
    rotation_matrix = u_matrix @ vt_matrix
    scale = anomaly_norm / reference_norm
    return rotation_matrix, scale, reference_center, anomaly_center


def _aplicar_transformacion_procrustes(
    points: np.ndarray,
    rotation_matrix: np.ndarray,
    scale: float,
    reference_center: np.ndarray,
    anomaly_center: np.ndarray,
) -> np.ndarray:
    centered = points - reference_center
    return centered @ rotation_matrix * scale + anomaly_center


def alinear_trazado_referencia(
    aligned_frame: pd.DataFrame,
    track_reference_scope: str = "not_found",
) -> pd.DataFrame:
    """Alinea geometricamente la traza de referencia para el plot X/Y."""
    plot_frame = aligned_frame.copy()
    plot_frame["reference_plot_X"] = plot_frame.get("reference_X", np.nan)
    plot_frame["reference_plot_Y"] = plot_frame.get("reference_Y", np.nan)

    if track_reference_scope == "same_driver_same_year_gp":
        return plot_frame

    required_columns = ["anomaly_X", "anomaly_Y", "reference_X", "reference_Y"]
    if any(column not in plot_frame.columns for column in required_columns):
        return plot_frame

    valid_rows = plot_frame.dropna(subset=required_columns).copy()
    if len(valid_rows) < 2:
        return plot_frame

    anomaly_points = valid_rows[["anomaly_X", "anomaly_Y"]].to_numpy(dtype=float)
    reference_points = valid_rows[["reference_X", "reference_Y"]].to_numpy(dtype=float)

    transform = _calcular_transformacion_procrustes(
        anomaly_points=anomaly_points,
        reference_points=reference_points,
    )
    if transform is None:
        return plot_frame
    rotation_matrix, scale, reference_center, anomaly_center = transform

    all_reference = plot_frame[["reference_X", "reference_Y"]].to_numpy(dtype=float)
    valid_mask = ~np.isnan(all_reference).any(axis=1)
    if not valid_mask.any():
        return plot_frame

    transformed_reference = _aplicar_transformacion_procrustes(
        all_reference[valid_mask],
        rotation_matrix,
        scale,
        reference_center,
        anomaly_center,
    )

    plot_frame.loc[valid_mask, "reference_plot_X"] = transformed_reference[:, 0]
    plot_frame.loc[valid_mask, "reference_plot_Y"] = transformed_reference[:, 1]
    return plot_frame


def muestrear_trazado(
    track_frame: pd.DataFrame, x_column: str, y_column: str, sample_size: int
) -> np.ndarray:
    """Remuestrea una traza 2D sobre progreso normalizado para comparar formas."""
    if sample_size < 2 or track_frame.empty:
        return np.empty((0, 2), dtype=float)

    progress = np.linspace(0.0, 1.0, len(track_frame))
    target_progress = np.linspace(0.0, 1.0, sample_size)
    sampled_x = np.interp(
        target_progress, progress, track_frame[x_column].to_numpy(dtype=float)
    )
    sampled_y = np.interp(
        target_progress, progress, track_frame[y_column].to_numpy(dtype=float)
    )
    return np.column_stack([sampled_x, sampled_y])


def transformar_traza_referencia(
    anomaly_points: np.ndarray,
    reference_points: np.ndarray,
    full_reference_points: np.ndarray,
) -> np.ndarray | None:
    """Aplica una transformacion de similitud 2D a la traza de referencia."""
    if len(full_reference_points) < 2:
        return None

    transform = _calcular_transformacion_procrustes(
        anomaly_points=anomaly_points,
        reference_points=reference_points,
    )
    if transform is None:
        return None
    rotation_matrix, scale, reference_center, anomaly_center = transform
    return _aplicar_transformacion_procrustes(
        full_reference_points,
        rotation_matrix,
        scale,
        reference_center,
        anomaly_center,
    )


def calcular_error_trazado(
    anomaly_points: np.ndarray, reference_points: np.ndarray
) -> float:
    """Calcula un error medio simple entre dos trazas remuestreadas."""
    if (
        len(anomaly_points) == 0
        or len(reference_points) == 0
        or len(anomaly_points) != len(reference_points)
    ):
        return float("inf")

    return float(np.linalg.norm(anomaly_points - reference_points, axis=1).mean())


def construir_trazas_trazado(
    anomaly_samples: pd.DataFrame,
    reference_samples: pd.DataFrame,
    track_reference_scope: str = "not_found",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepara las trazas crudas para el plot X/Y y transforma la referencia si ayuda."""
    anomaly_track = preparar_tabla_distancia(anomaly_samples)
    anomaly_track = anomaly_track.dropna(
        subset=["X", "Y", "anomaly_score"]
    ).reset_index(drop=True)

    reference_track = preparar_tabla_distancia(reference_samples)
    reference_track = reference_track.dropna(subset=["X", "Y"]).reset_index(drop=True)
    reference_track = reference_track.copy()
    reference_track["reference_plot_X"] = reference_track["X"].to_numpy(dtype=float)
    reference_track["reference_plot_Y"] = reference_track["Y"].to_numpy(dtype=float)

    if anomaly_track.empty or reference_track.empty:
        return anomaly_track, reference_track

    if track_reference_scope == "same_driver_same_year_gp":
        return anomaly_track, reference_track

    sample_size = min(len(anomaly_track), len(reference_track), 150)
    if sample_size < 2:
        return anomaly_track, reference_track

    anomaly_points = muestrear_trazado(anomaly_track, "X", "Y", sample_size)
    raw_reference_points = muestrear_trazado(reference_track, "X", "Y", sample_size)
    transformed_full_reference = transformar_traza_referencia(
        anomaly_points,
        raw_reference_points,
        reference_track[["X", "Y"]].to_numpy(dtype=float),
    )
    if transformed_full_reference is None:
        return anomaly_track, reference_track

    transformed_reference_points = transformar_traza_referencia(
        anomaly_points,
        raw_reference_points,
        raw_reference_points,
    )
    raw_error = calcular_error_trazado(anomaly_points, raw_reference_points)
    transformed_error = calcular_error_trazado(
        anomaly_points, transformed_reference_points
    )

    if transformed_error < raw_error:
        reference_track["reference_plot_X"] = transformed_full_reference[:, 0]
        reference_track["reference_plot_Y"] = transformed_full_reference[:, 1]

    return anomaly_track, reference_track


def guardar_figura_trazado(
    anomaly_track_frame: pd.DataFrame,
    reference_track_frame: pd.DataFrame,
    target_lap: pd.Series,
    output_path: Path,
) -> bool:
    """Guarda un mapa simple del circuito coloreado por anomalia si hay X/Y.

    Recibe:
        anomaly_track_frame: Traza cruda de la vuelta anomala.
        reference_track_frame: Traza cruda o ajustada de la referencia visual.
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        output_path: Ruta donde se guardara la figura.

    Devuelve:
        Un valor booleano con el resultado.
    """
    required_anomaly_columns = ["X", "Y", "anomaly_score"]
    required_reference_columns = ["reference_plot_X", "reference_plot_Y"]
    if any(
        column not in anomaly_track_frame.columns for column in required_anomaly_columns
    ):
        return False
    if any(
        column not in reference_track_frame.columns
        for column in required_reference_columns
    ):
        return False
    if anomaly_track_frame.empty or reference_track_frame.empty:
        return False

    scores = anomaly_track_frame["anomaly_score"].to_numpy(dtype=float)
    score_min = float(np.nanmin(scores))
    score_max = float(np.nanmax(scores))
    # Tamano creciente con el score: los puntos de score bajo se hacen pequenos
    # (y en viridis quedan en tono morado, no negro) para que el cluster de
    # score alto destaque sobre el fondo y la traza de referencia.
    if score_max > score_min:
        normalized = (scores - score_min) / (score_max - score_min)
    else:
        normalized = np.zeros_like(scores)
    sizes = 8 + normalized * 70

    figure, axis = plt.subplots(figsize=style.FIGSIZE_TRACK)
    axis.plot(
        reference_track_frame["reference_plot_X"],
        reference_track_frame["reference_plot_Y"],
        color=style.COLOR_REFERENCE,
        linewidth=1.4,
        alpha=0.9,
        label="Traza de referencia",
    )
    scatter = axis.scatter(
        anomaly_track_frame["X"],
        anomaly_track_frame["Y"],
        c=scores,
        cmap=style.CMAP_SEQUENTIAL,
        s=sizes,
        alpha=0.9,
        edgecolors="none",
        zorder=3,
        label="Traza anómala",
    )

    peak_index = int(np.nanargmax(scores))
    axis.scatter(
        anomaly_track_frame["X"].iloc[peak_index],
        anomaly_track_frame["Y"].iloc[peak_index],
        marker="*",
        s=320,
        facecolor="none",
        edgecolor=style.COLOR_HIGHLIGHT,
        linewidths=2.0,
        zorder=5,
        label=f"Score máximo = {score_max:.1f}",
    )

    axis.set_title(f"Trazado coloreado por score de anomalía: {target_lap['LapUID']}")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_aspect("equal", adjustable="box")
    axis.legend(loc="best")
    figure.colorbar(scatter, ax=axis, label="Score de anomalía")

    figure.tight_layout()
    style.finalize(figure, output_path)
    return True


def inspeccionar_una_vuelta(
    target_lap: pd.Series,
    reference_lap: pd.Series | None,
    reference_mode: str,
    final_dataset: pd.DataFrame,
    anomaly_scores: pd.DataFrame,
    match_details: dict[str, object] | None = None,
    track_reference_lap: pd.Series | None = None,
    track_reference_scope: str = "not_found",
) -> dict[str, object]:
    """Genera artefactos visuales para una vuelta anomala y devuelve una fila resumen.

    Recibe:
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        reference_lap: `Series` con los datos de entrada de `reference_lap`.
        reference_mode: Cadena de texto asociada a `reference_mode`.
        final_dataset: DataFrame con la telemetria final ya cargada.
        anomaly_scores: Tabla con scores de anomalia por muestra.

    Devuelve:
        Un diccionario con los datos generados.
    """
    effective_match_details = match_details or {
        "reference_match_scope": reference_mode,
        "reference_match_score": "",
    }
    effective_track_reference_lap = (
        track_reference_lap if track_reference_lap is not None else reference_lap
    )
    effective_track_reference_scope = (
        track_reference_scope
        if track_reference_scope != "not_found"
        else (
            reference_mode if effective_track_reference_lap is not None else "not_found"
        )
    )
    summary_row = {
        "LapUID": target_lap["LapUID"],
        "Driver": target_lap["Driver"],
        "GP": target_lap["GP"],
        "Year": target_lap["Year"],
        "mean_anomaly_score": float(target_lap["mean_anomaly_score"]),
        "max_anomaly_score": float(target_lap["max_anomaly_score"]),
        "reference_lap_uid": (
            reference_lap["LapUID"] if reference_lap is not None else ""
        ),
        "reference_found": reference_lap is not None,
        "reference_mode": reference_mode,
        "reference_year": (
            reference_lap.get("Year", "") if reference_lap is not None else ""
        ),
        "reference_gp": (
            reference_lap.get("GP", "") if reference_lap is not None else ""
        ),
        "reference_lap_number": (
            reference_lap.get("LapNumber", "") if reference_lap is not None else ""
        ),
        "reference_compound": (
            reference_lap.get("Compound", "") if reference_lap is not None else ""
        ),
        "reference_tyre_life": (
            reference_lap.get("TyreLife", "") if reference_lap is not None else ""
        ),
        "reference_fresh_tyre": (
            reference_lap.get("FreshTyre", "") if reference_lap is not None else ""
        ),
        "reference_stint": (
            reference_lap.get("Stint", "") if reference_lap is not None else ""
        ),
        "reference_match_scope": effective_match_details["reference_match_scope"],
        "reference_match_score": effective_match_details["reference_match_score"],
        "track_reference_lap_uid": (
            effective_track_reference_lap["LapUID"]
            if effective_track_reference_lap is not None
            else ""
        ),
        "track_reference_scope": effective_track_reference_scope,
        "comparison_plot_file": "",
        "delta_plot_file": "",
        "track_plot_file": "",
    }

    anomaly_samples = unir_muestras_vuelta(
        final_dataset, anomaly_scores, str(target_lap["LapUID"])
    )

    if anomaly_samples.empty:
        print(
            f"Skipped {target_lap['LapUID']}: no telemetry + anomaly score samples found."
        )
        summary_row["reference_found"] = False
        return summary_row

    base_name = crear_nombre_seguro(str(target_lap["LapUID"]))
    comparison_path = ANOMALY_PLOTS_OUTPUT_DIR / f"{base_name}_comparison.png"
    delta_path = ANOMALY_PLOTS_OUTPUT_DIR / f"{base_name}_delta.png"
    track_path = ANOMALY_PLOTS_OUTPUT_DIR / f"{base_name}_track.png"

    if reference_lap is not None:
        reference_samples = unir_muestras_vuelta(
            final_dataset, anomaly_scores, str(reference_lap["LapUID"])
        )
        if reference_samples.empty:
            print(
                f"Skipped {target_lap['LapUID']}: reference lap {reference_lap['LapUID']} has no merged samples."
            )
            summary_row["reference_found"] = False
            reference_lap = None
        else:
            aligned_frame = construir_tabla_alineada(anomaly_samples, reference_samples)
            if aligned_frame.empty:
                print(
                    f"Skipped {target_lap['LapUID']}: could not align laps by Distance."
                )
                summary_row["reference_found"] = False
                reference_lap = None
            else:
                guardar_figura_principal(
                    aligned_frame,
                    target_lap,
                    reference_lap,
                    reference_mode,
                    comparison_path,
                )
                guardar_figura_delta(aligned_frame, target_lap, delta_path)
                summary_row["comparison_plot_file"] = str(comparison_path)
                summary_row["delta_plot_file"] = str(delta_path)

    if effective_track_reference_lap is not None:
        track_reference_samples = unir_muestras_vuelta(
            final_dataset, anomaly_scores, str(effective_track_reference_lap["LapUID"])
        )
        if not track_reference_samples.empty:
            anomaly_track_frame, reference_track_frame = construir_trazas_trazado(
                anomaly_samples,
                track_reference_samples,
                track_reference_scope=effective_track_reference_scope,
            )
            if not anomaly_track_frame.empty and not reference_track_frame.empty:
                has_track_plot = guardar_figura_trazado(
                    anomaly_track_frame,
                    reference_track_frame,
                    target_lap,
                    track_path,
                )
                summary_row["track_plot_file"] = (
                    str(track_path) if has_track_plot else ""
                )

    return summary_row


def ejecutar_inspeccion_anomalias() -> None:
    """Ejecuta una inspeccion visual offline simple de las vueltas mas anomalas.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 8 - VISUAL ANOMALY INSPECTION")
    style.apply_style()

    input_tables = cargar_tablas_entrada()
    if input_tables is None:
        return

    anomaly_scores, anomaly_by_lap = input_tables
    asegurar_directorios([ANOMALY_PLOTS_OUTPUT_DIR])

    top_laps = seleccionar_vueltas_anomalas_principales(anomaly_by_lap)
    if top_laps.empty:
        print(
            "Anomaly inspection skipped. No anomalous laps found in anomaly_by_lap.parquet."
        )
        return

    if not FINAL_DATASET_FILE.exists():
        print(
            f"Anomaly inspection skipped. Final dataset not found: {FINAL_DATASET_FILE}"
        )
        return

    lap_scores = construir_tabla_puntuacion_vueltas(anomaly_scores)
    lap_metadata = construir_tabla_metadata_vueltas(anomaly_by_lap, FINAL_DATASET_FILE)
    lap_scores = lap_scores.drop(
        columns=["Year", "GP", "Driver", "LapNumber"], errors="ignore"
    ).merge(
        lap_metadata[
            [
                "LapUID",
                "Year",
                "GP",
                "Driver",
                "LapNumber",
                "Stint",
                "Compound",
                "TyreLife",
                "FreshTyre",
                "max_severity",
                "anomaly_rate",
            ]
        ],
        on="LapUID",
        how="left",
    )
    top_laps = seleccionar_vueltas_anomalas_principales(lap_metadata)
    inspection_pairs, required_lap_uids = resolver_pares_inspeccion(
        top_laps, lap_scores
    )

    final_dataset = cargar_telemetria_requerida(FINAL_DATASET_FILE, required_lap_uids)
    missing_telemetry_columns = sorted(
        REQUIRED_TELEMETRY_COLUMNS - set(final_dataset.columns)
    )
    if missing_telemetry_columns:
        print(
            f"Anomaly inspection skipped. Missing columns in final dataset: {missing_telemetry_columns}"
        )
        return

    if required_lap_uids:
        anomaly_scores = anomaly_scores.loc[
            anomaly_scores["LapUID"].isin(required_lap_uids)
        ].copy()

    summary_rows: list[dict[str, object]] = []
    for (
        target_lap,
        reference_lap,
        match_details,
        track_reference_lap,
        track_reference_scope,
    ) in inspection_pairs:
        if reference_lap is None:
            print(
                f"Skipped {target_lap['LapUID']}: no reference lap found for "
                "same driver/same Year+GP or same driver/same GP."
            )
        summary_rows.append(
            inspeccionar_una_vuelta(
                target_lap=target_lap,
                reference_lap=reference_lap,
                reference_mode=str(match_details["reference_match_scope"]),
                final_dataset=final_dataset,
                anomaly_scores=anomaly_scores,
                match_details=match_details,
                track_reference_lap=track_reference_lap,
                track_reference_scope=track_reference_scope,
            )
        )

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(INSPECTION_SUMMARY_FILE, index=False)

    generated_plots = (
        int(summary_frame["reference_found"].fillna(False).sum())
        if not summary_frame.empty
        else 0
    )
    print(f"Saved anomaly inspection summary: {INSPECTION_SUMMARY_FILE}")
    print(
        f"Generated visual inspections for {generated_plots} laps in: {ANOMALY_PLOTS_OUTPUT_DIR}"
    )


if __name__ == "__main__":
    ejecutar_inspeccion_anomalias()
