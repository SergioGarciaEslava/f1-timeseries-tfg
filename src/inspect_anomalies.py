"""Fase 8: inspeccion visual offline de vueltas anomalas."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
import sys

try:
    from src import config
    from src.utils import asegurar_directorios, imprimir_fase, crear_nombre_seguro
except ModuleNotFoundError:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src import config
    from src.utils import asegurar_directorios, imprimir_fase, crear_nombre_seguro

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
ANOMALY_SCORES_FILE = config.ANOMALY_DIR / "anomaly_scores.parquet"
ANOMALY_BY_LAP_FILE = config.ANOMALY_DIR / "anomaly_by_lap.parquet"
INSPECTION_SUMMARY_FILE = config.ANOMALY_DIR / "inspected_anomalies_summary.csv"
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
    required_lap_columns = {"LapUID", "Driver", "GP", "Year", "mean_anomaly_score", "max_anomaly_score"}

    missing_scores = sorted(required_score_columns - set(anomaly_scores.columns))
    missing_laps = sorted(required_lap_columns - set(anomaly_by_lap.columns))

    if missing_scores:
        print(f"Anomaly inspection skipped. Missing columns in anomaly scores: {missing_scores}")
        return None
    if missing_laps:
        print(f"Anomaly inspection skipped. Missing columns in lap summary: {missing_laps}")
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


def cargar_telemetria_requerida(dataset_path: Path, lap_uids: list[str]) -> pd.DataFrame:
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


def construir_tabla_puntuacion_vueltas(anomaly_scores: pd.DataFrame) -> pd.DataFrame:
    """Construye estadisticos por vuelta a partir de scores por muestra.

    Recibe:
        anomaly_scores: Tabla con scores de anomalia por muestra.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    group_columns = [column for column in ["LapUID", "Year", "GP", "Driver", "LapNumber"] if column in anomaly_scores.columns]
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


def seleccionar_vueltas_anomalas_principales(anomaly_by_lap: pd.DataFrame) -> pd.DataFrame:
    """Selecciona las vueltas mas anomalas usando el ranking configurado.

    Recibe:
        anomaly_by_lap: Tabla resumen con scores agregados por vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    ranking = anomaly_by_lap.sort_values(
        ["mean_anomaly_score", "max_anomaly_score"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    return ranking.head(int(config.ANOMALY_PLOTS_TOP_LAPS)).copy()


def construir_fila_referencia_faltante(target_lap: pd.Series) -> dict[str, object]:
    """Construye una fila resumen cuando no se encuentra referencia para una vuelta.

    Recibe:
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.

    Devuelve:
        Un diccionario con los datos generados.
    """
    return {
        "LapUID": target_lap["LapUID"],
        "Driver": target_lap["Driver"],
        "GP": target_lap["GP"],
        "Year": target_lap["Year"],
        "mean_anomaly_score": float(target_lap["mean_anomaly_score"]),
        "max_anomaly_score": float(target_lap["max_anomaly_score"]),
        "reference_lap_uid": "",
        "reference_found": False,
        "reference_mode": "not_found",
        "comparison_plot_file": "",
        "delta_plot_file": "",
        "track_plot_file": "",
    }


def resolver_pares_inspeccion(
    top_laps: pd.DataFrame,
    lap_scores: pd.DataFrame,
) -> tuple[list[tuple[pd.Series, pd.Series, str]], list[dict[str, object]], list[str]]:
    """Resuelve referencias antes de cargar la telemetria necesaria para inspeccion.

    Recibe:
        top_laps: Tabla con las vueltas anomalas seleccionadas para inspeccion.
        lap_scores: Tabla con puntuaciones agregadas por vuelta.

    Devuelve:
        Una `Series` con el resultado calculado.
    """
    inspection_pairs: list[tuple[pd.Series, pd.Series, str]] = []
    summary_rows: list[dict[str, object]] = []
    required_lap_uids: list[str] = []

    for _, target_lap in top_laps.iterrows():
        reference_lap, reference_mode = buscar_vuelta_referencia(target_lap, lap_scores)
        if reference_lap is None:
            print(
                f"Skipped {target_lap['LapUID']}: no reference lap found for "
                "same driver/same GP or same driver/same Year."
            )
            summary_rows.append(construir_fila_referencia_faltante(target_lap))
            continue

        inspection_pairs.append((target_lap, reference_lap, reference_mode))
        required_lap_uids.extend([str(target_lap["LapUID"]), str(reference_lap["LapUID"])])

    deduplicated_laps = list(dict.fromkeys(required_lap_uids))
    return inspection_pairs, summary_rows, deduplicated_laps


def buscar_vuelta_referencia(target_lap: pd.Series, lap_scores: pd.DataFrame) -> tuple[pd.Series | None, str]:
    """Busca una vuelta de referencia con mismo piloto/GP y luego mismo piloto/ano.

    Recibe:
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        lap_scores: Tabla con puntuaciones agregadas por vuelta.

    Devuelve:
        Una `Series` con el resultado calculado o `None` si no hay resultado.
    """
    base_filter = lap_scores["LapUID"] != target_lap["LapUID"]

    same_driver_gp = lap_scores.loc[
        base_filter
        & (lap_scores["Driver"] == target_lap["Driver"])
        & (lap_scores["GP"] == target_lap["GP"])
    ]
    if not same_driver_gp.empty:
        return same_driver_gp.iloc[0], "same_driver_same_gp"

    same_driver_year = lap_scores.loc[
        base_filter
        & (lap_scores["Driver"] == target_lap["Driver"])
        & (lap_scores["Year"] == target_lap["Year"])
    ]
    if not same_driver_year.empty:
        return same_driver_year.iloc[0], "same_driver_same_year"

    return None, "not_found"


def unir_muestras_vuelta(final_dataset: pd.DataFrame, anomaly_scores: pd.DataFrame, lap_uid: str) -> pd.DataFrame:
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
    merged = telemetry.merge(scores[merge_keys + ["anomaly_score"]], on=merge_keys, how="inner")
    if merged.empty:
        return merged

    sort_columns = [column for column in ["Distance", "SampleInLap"] if column in merged.columns]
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
    if column_name not in anomaly_frame.columns or column_name not in reference_frame.columns:
        return np.full(len(anomaly_frame), np.nan)

    reference_valid = reference_frame.dropna(subset=[column_name]).copy()
    if len(reference_valid) < 2:
        return np.full(len(anomaly_frame), np.nan)

    return np.interp(
        anomaly_frame["Distance"].to_numpy(dtype=float),
        reference_valid["Distance"].to_numpy(dtype=float),
        reference_valid[column_name].to_numpy(dtype=float),
    )


def construir_tabla_alineada(anomaly_samples: pd.DataFrame, reference_samples: pd.DataFrame) -> pd.DataFrame:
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
    aligned["throttle_delta"] = aligned["anomaly_Throttle"] - aligned["reference_Throttle"]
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
        ("anomaly_score", "Anomaly score"),
    ]

    figure, axes = plt.subplots(len(metric_rows), 1, figsize=(14, 16), sharex=True)

    for axis, (metric_name, axis_label) in zip(axes, metric_rows):
        axis.plot(
            aligned_frame["Distance"],
            aligned_frame[f"anomaly_{metric_name}"],
            label=f"Anomalous lap {target_lap['LapUID']}",
            linewidth=1.8,
            color="#c0392b",
        )
        axis.plot(
            aligned_frame["Distance"],
            aligned_frame[f"reference_{metric_name}"],
            label=f"Reference lap {reference_lap['LapUID']}",
            linewidth=1.5,
            color="#34495e",
            alpha=0.9,
        )
        axis.set_ylabel(axis_label)
        axis.grid(alpha=0.25)

    axes[0].set_title(
        "Anomalous lap vs reference lap\n"
        f"Driver={target_lap['Driver']} | GP={target_lap['GP']} | Year={target_lap['Year']} | "
        f"reference_mode={reference_mode}"
    )
    axes[-1].set_xlabel("Distance")
    axes[0].legend(loc="upper right")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def guardar_figura_delta(aligned_frame: pd.DataFrame, target_lap: pd.Series, output_path: Path) -> None:
    """Guarda la figura de deltas frente a la vuelta de referencia elegida.

    Recibe:
        aligned_frame: Tabla ya alineada para generar figuras.
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        output_path: Ruta donde se guardara la figura.

    Devuelve:
        No devuelve ningun valor.
    """
    metric_rows = [
        ("speed_delta", "Speed delta"),
        ("throttle_delta", "Throttle delta"),
        ("brake_delta", "Brake delta"),
    ]

    figure, axes = plt.subplots(len(metric_rows), 1, figsize=(14, 10), sharex=True)

    for axis, (column_name, axis_label) in zip(axes, metric_rows):
        axis.plot(
            aligned_frame["Distance"],
            aligned_frame[column_name],
            linewidth=1.6,
            color="#d35400",
        )
        axis.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.7)
        axis.set_ylabel(axis_label)
        axis.grid(alpha=0.25)

    axes[0].set_title(f"Telemetry deltas for {target_lap['LapUID']}")
    axes[-1].set_xlabel("Distance")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def guardar_figura_trazado(aligned_frame: pd.DataFrame, target_lap: pd.Series, output_path: Path) -> bool:
    """Guarda un mapa simple del circuito coloreado por anomalia si hay X/Y.

    Recibe:
        aligned_frame: Tabla ya alineada para generar figuras.
        target_lap: Fila que describe la vuelta anomala que se quiere inspeccionar.
        output_path: Ruta donde se guardara la figura.

    Devuelve:
        Un valor booleano con el resultado.
    """
    required_columns = ["anomaly_X", "anomaly_Y", "anomaly_anomaly_score"]
    if any(column not in aligned_frame.columns for column in required_columns):
        return False

    track_frame = aligned_frame.dropna(subset=["anomaly_X", "anomaly_Y"]).copy()
    if track_frame.empty:
        return False

    figure, axis = plt.subplots(figsize=(10, 8))
    axis.plot(
        aligned_frame["reference_X"],
        aligned_frame["reference_Y"],
        color="#95a5a6",
        linewidth=1.4,
        alpha=0.9,
        label="Reference trace",
    )
    scatter = axis.scatter(
        track_frame["anomaly_X"],
        track_frame["anomaly_Y"],
        c=track_frame["anomaly_anomaly_score"],
        cmap="inferno",
        s=18,
        label="Anomalous trace",
    )
    axis.set_title(f"Track view colored by anomaly score: {target_lap['LapUID']}")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.15)
    axis.legend(loc="best")
    figure.colorbar(scatter, ax=axis, label="Anomaly score")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return True


def inspeccionar_una_vuelta(
    target_lap: pd.Series,
    reference_lap: pd.Series,
    reference_mode: str,
    final_dataset: pd.DataFrame,
    anomaly_scores: pd.DataFrame,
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
    summary_row = {
        "LapUID": target_lap["LapUID"],
        "Driver": target_lap["Driver"],
        "GP": target_lap["GP"],
        "Year": target_lap["Year"],
        "mean_anomaly_score": float(target_lap["mean_anomaly_score"]),
        "max_anomaly_score": float(target_lap["max_anomaly_score"]),
        "reference_lap_uid": reference_lap["LapUID"],
        "reference_found": True,
        "reference_mode": reference_mode,
        "comparison_plot_file": "",
        "delta_plot_file": "",
        "track_plot_file": "",
    }

    anomaly_samples = unir_muestras_vuelta(final_dataset, anomaly_scores, str(target_lap["LapUID"]))
    reference_samples = unir_muestras_vuelta(final_dataset, anomaly_scores, str(reference_lap["LapUID"]))

    if anomaly_samples.empty:
        print(f"Skipped {target_lap['LapUID']}: no telemetry + anomaly score samples found.")
        summary_row["reference_found"] = False
        return summary_row

    if reference_samples.empty:
        print(f"Skipped {target_lap['LapUID']}: reference lap {reference_lap['LapUID']} has no merged samples.")
        summary_row["reference_found"] = False
        return summary_row

    aligned_frame = construir_tabla_alineada(anomaly_samples, reference_samples)
    if aligned_frame.empty:
        print(f"Skipped {target_lap['LapUID']}: could not align laps by Distance.")
        summary_row["reference_found"] = False
        return summary_row

    base_name = crear_nombre_seguro(str(target_lap["LapUID"]))
    comparison_path = config.ANOMALY_PLOTS_OUTPUT_DIR / f"{base_name}_comparison.png"
    delta_path = config.ANOMALY_PLOTS_OUTPUT_DIR / f"{base_name}_delta.png"
    track_path = config.ANOMALY_PLOTS_OUTPUT_DIR / f"{base_name}_track.png"

    guardar_figura_principal(aligned_frame, target_lap, reference_lap, reference_mode, comparison_path)
    guardar_figura_delta(aligned_frame, target_lap, delta_path)
    has_track_plot = guardar_figura_trazado(aligned_frame, target_lap, track_path)

    summary_row["comparison_plot_file"] = str(comparison_path)
    summary_row["delta_plot_file"] = str(delta_path)
    summary_row["track_plot_file"] = str(track_path) if has_track_plot else ""
    return summary_row


def ejecutar_inspeccion_anomalias() -> None:
    """Ejecuta una inspeccion visual offline simple de las vueltas mas anomalas.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 8 - VISUAL ANOMALY INSPECTION")

    if config.ANOMALY_REFERENCE_MODE != "same_driver_same_gp":
        print(
            "Unsupported ANOMALY_REFERENCE_MODE. "
            "Falling back to same_driver_same_gp with same_driver_same_year fallback."
        )

    input_tables = cargar_tablas_entrada()
    if input_tables is None:
        return

    anomaly_scores, anomaly_by_lap = input_tables
    asegurar_directorios([config.ANOMALY_PLOTS_OUTPUT_DIR])

    top_laps = seleccionar_vueltas_anomalas_principales(anomaly_by_lap)
    if top_laps.empty:
        print("Anomaly inspection skipped. No anomalous laps found in anomaly_by_lap.parquet.")
        return

    lap_scores = construir_tabla_puntuacion_vueltas(anomaly_scores)
    inspection_pairs, summary_rows, required_lap_uids = resolver_pares_inspeccion(top_laps, lap_scores)

    if not FINAL_DATASET_FILE.exists():
        print(f"Anomaly inspection skipped. Final dataset not found: {FINAL_DATASET_FILE}")
        return

    final_dataset = cargar_telemetria_requerida(FINAL_DATASET_FILE, required_lap_uids)
    missing_telemetry_columns = sorted(REQUIRED_TELEMETRY_COLUMNS - set(final_dataset.columns))
    if missing_telemetry_columns:
        print(f"Anomaly inspection skipped. Missing columns in final dataset: {missing_telemetry_columns}")
        return

    if required_lap_uids:
        anomaly_scores = anomaly_scores.loc[anomaly_scores["LapUID"].isin(required_lap_uids)].copy()

    for target_lap, reference_lap, reference_mode in inspection_pairs:
        summary_rows.append(
            inspeccionar_una_vuelta(
                target_lap=target_lap,
                reference_lap=reference_lap,
                reference_mode=reference_mode,
                final_dataset=final_dataset,
                anomaly_scores=anomaly_scores,
            )
        )

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(INSPECTION_SUMMARY_FILE, index=False)

    generated_plots = int(summary_frame["reference_found"].fillna(False).sum()) if not summary_frame.empty else 0
    print(f"Saved anomaly inspection summary: {INSPECTION_SUMMARY_FILE}")
    print(f"Generated visual inspections for {generated_plots} laps in: {config.ANOMALY_PLOTS_OUTPUT_DIR}")


if __name__ == "__main__":
    ejecutar_inspeccion_anomalias()
