"""Fase 2: construye el dataset base (target + fisicas + rolling) por bloques."""

from __future__ import annotations

import gc
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.config import config
from src.data._summary import escribir_resumen
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
from src.data.features import (
    anadir_columna_objetivo,
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
)
from src.data.parquet_io import EscritorParquetPorBloques
from src.data.quality import marcar_calidad_telemetria_vuelta
from src.utils import imprimir_fase, listar_archivos_parquet

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
GC_INTERVAL_LAPS = 200


def construir_datos_base_vuelta(lap_data: pd.DataFrame) -> pd.DataFrame:
    """Construye target y variables derivadas para una vuelta."""
    lap_data_sorted = lap_data.sort_values("SampleInLap").copy()

    lap_with_target = anadir_columna_objetivo(
        lap_data_sorted,
        sample_rate_hz=config.signal.sample_rate_hz,
        target_seconds=config.signal.target_seconds,
    )
    lap_with_physics = anadir_variables_fisicas(
        lap_with_target,
        sample_rate_hz=config.signal.sample_rate_hz,
    )
    lap_with_rolling = anadir_variables_ventana_movil(
        lap_with_physics,
        sample_rate_hz=config.signal.sample_rate_hz,
        window_seconds=config.signal.rolling_window_seconds,
    )
    lap_with_quality = marcar_calidad_telemetria_vuelta(
        lap_with_rolling,
        target_column=config.train.target_column,
        target_seconds=config.signal.target_seconds,
        sample_rate_hz=config.signal.sample_rate_hz,
    )

    lap_ready = lap_with_quality.dropna(subset=[config.train.target_column])
    return normalizar_tipos_y_valores_faltantes(lap_ready)


def procesar_archivo_raw(
    raw_file: Path, writer: EscritorParquetPorBloques
) -> tuple[int, int, int]:
    """Procesa un parquet raw y escribe las vueltas validas en el writer."""
    processed_laps = 0
    skipped_target_nan = 0
    skipped_exception = 0
    raw_data = pd.read_parquet(raw_file)

    for lap_uid, lap_data in raw_data.groupby("LapUID", sort=False):
        if lap_data.empty:
            continue

        try:
            processed_lap = construir_datos_base_vuelta(lap_data)
        except Exception as error:
            print(f"  Vuelta {lap_uid} descartada ({error})")
            skipped_exception += 1
            continue

        if processed_lap.empty:
            skipped_target_nan += 1
            continue

        writer.escribir(processed_lap)
        processed_laps += 1

    return processed_laps, skipped_target_nan, skipped_exception


def construir_dataset_base() -> Path | None:
    """Construye el dataset base y lo guarda por bloques en parquet."""
    imprimir_fase("PHASE 2 - BUILD BASE DATASET")
    print(
        f"Parametros: sample_rate_hz={config.signal.sample_rate_hz} | "
        f"target_seconds={config.signal.target_seconds} | "
        f"rolling_window_seconds={config.signal.rolling_window_seconds}"
    )

    raw_files = listar_archivos_parquet(config.paths.raw_data_dir)
    if not raw_files:
        print(f"No se encontraron parquet raw en {config.paths.raw_data_dir}")
        return None

    writer = EscritorParquetPorBloques(BASE_DATASET_FILE)
    total_processed_laps = 0
    total_skipped_target_nan = 0
    total_skipped_exception = 0

    try:
        for raw_file in raw_files:
            print(f"Procesando raw file: {raw_file.name}")
            processed, skipped_nan, skipped_exception = procesar_archivo_raw(
                raw_file, writer
            )
            total_processed_laps += processed
            total_skipped_target_nan += skipped_nan
            total_skipped_exception += skipped_exception

            if total_processed_laps % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if total_processed_laps == 0 or not writer.finalizar():
            print("No se pudo procesar ninguna vuelta.")
            return None
    except Exception:
        writer.descartar()
        raise

    print(f"Dataset base guardado en: {BASE_DATASET_FILE}")
    print(f"Filas: {writer.rows_written:,} | Vueltas: {total_processed_laps:,}")
    columns_seen: list[str] = []
    if BASE_DATASET_FILE.exists():
        columns_seen = pq.ParquetFile(BASE_DATASET_FILE).schema.names

    summary_path = config.paths.artifacts_dir / "base_dataset_summary.json"
    escribir_resumen(
        summary_path,
        phase="build_base",
        scopes=["signal", "train"],
        body={
            "rows": writer.rows_written,
            "laps_processed": total_processed_laps,
            "laps_skipped_target_nan": total_skipped_target_nan,
            "laps_skipped_exception": total_skipped_exception,
            "columns": columns_seen,
            "n_columns": len(columns_seen),
        },
    )
    print(f"Resumen guardado: {summary_path}")
    return BASE_DATASET_FILE


if __name__ == "__main__":
    construir_dataset_base()
