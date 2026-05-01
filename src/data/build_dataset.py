"""Constructores de datasets para la fase 2 y la fase 4."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import tsfel

from src.config import config
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
from src.data.features import (
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
    anadir_columna_objetivo,
    extraer_variables_tsfel_por_vuelta,
)
from src.data.parquet_io import (
    _EscritorParquetPorBloques,
    _iterar_vueltas_desde_parquet,
)
from src.utils import listar_archivos_parquet, imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
GC_INTERVAL_LAPS = 200


def construir_datos_base_vuelta(lap_data: pd.DataFrame) -> pd.DataFrame:
    """Construye target y variables derivadas para una vuelta.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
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

    lap_ready = lap_with_rolling.dropna(subset=[config.train.target_column])
    return normalizar_tipos_y_valores_faltantes(lap_ready)


def procesar_archivo_raw(raw_file: Path, writer: _EscritorParquetPorBloques) -> int:
    """Procesa un parquet raw y escribe las vueltas validas en el writer.

    Recibe:
        raw_file: Ruta del fichero raw que se va a procesar.
        writer: Escritor incremental que persiste el dataset en parquet.

    Devuelve:
        Un entero con el resultado.
    """
    processed_laps = 0
    raw_data = pd.read_parquet(raw_file)

    for lap_uid, lap_data in raw_data.groupby("LapUID", sort=False):
        if lap_data.empty:
            continue

        try:
            processed_lap = construir_datos_base_vuelta(lap_data)
        except Exception as error:
            print(f"  Vuelta {lap_uid} descartada ({error})")
            continue

        if processed_lap.empty:
            continue

        writer.escribir(processed_lap)
        processed_laps += 1

    return processed_laps


def construir_dataset_base() -> Path | None:
    """Construye el dataset base y lo guarda por bloques en parquet.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        La ruta generada o utilizada por la funcion o `None` si no hay resultado.
    """
    imprimir_fase("PHASE 2 - BUILD BASE DATASET")

    raw_files = listar_archivos_parquet(config.paths.raw_data_dir)
    if not raw_files:
        print(f"No se encontraron parquet raw en {config.paths.raw_data_dir}")
        return None

    writer = _EscritorParquetPorBloques(BASE_DATASET_FILE)
    total_processed_laps = 0

    try:
        for raw_file in raw_files:
            print(f"Procesando raw file: {raw_file.name}")
            total_processed_laps += procesar_archivo_raw(raw_file, writer)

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
    return BASE_DATASET_FILE


def cargar_variables_tsfel_seleccionadas() -> list[str] | None:
    """Carga la lista de variables TSFEL seleccionadas si existe.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una lista de cadenas con el resultado o `None` si no hay resultado.
    """
    if not SELECTED_TSFEL_FILE.exists():
        print(
            "No existe selected_tsfel_features.json. Se usaran todas las variables TSFEL."
        )
        return None

    with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as file:
        selected_features = json.load(file)

    if not isinstance(selected_features, list):
        return None

    print(f"Usando {len(selected_features)} variables TSFEL seleccionadas")
    return selected_features


def construir_datos_finales_vuelta(
    lap_data: pd.DataFrame,
    selected_features: list[str] | None,
    tsfel_config: dict,
) -> pd.DataFrame:
    """Anade TSFEL a una vuelta del dataset base.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        selected_features: Lista opcional de variables TSFEL ya seleccionadas.
        tsfel_config: Diccionario asociado a `tsfel_config`.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    lap_data_sorted = lap_data.sort_values("SampleInLap").reset_index(drop=True)
    tsfel_data = extraer_variables_tsfel_por_vuelta(
        lap_data_sorted,
        selected_features=selected_features,
        feature_config=tsfel_config,
    )
    lap_with_tsfel = lap_data_sorted.join(tsfel_data, how="left")
    return normalizar_tipos_y_valores_faltantes(lap_with_tsfel)


def construir_dataset_final() -> Path | None:
    """Construye el dataset final y lo guarda por bloques en parquet.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        La ruta generada o utilizada por la funcion o `None` si no hay resultado.
    """
    imprimir_fase("PHASE 4 - BUILD FINAL DATASET")

    if not BASE_DATASET_FILE.exists():
        print(f"No existe el dataset base: {BASE_DATASET_FILE}")
        return None

    selected_features = cargar_variables_tsfel_seleccionadas()
    tsfel_config = tsfel.get_features_by_domain("statistical")
    writer = _EscritorParquetPorBloques(FINAL_DATASET_FILE)

    processed_laps = 0
    column_count = 0
    print("Anadiendo TSFEL vuelta a vuelta...")

    try:
        for lap_index, (lap_uid, lap_data) in enumerate(
            _iterar_vueltas_desde_parquet(BASE_DATASET_FILE), start=1
        ):
            try:
                final_lap_data = construir_datos_finales_vuelta(
                    lap_data,
                    selected_features=selected_features,
                    tsfel_config=tsfel_config,
                )
            except Exception as error:
                print(f"  Vuelta {lap_uid} descartada en fase 4 (TSFEL: {error})")
                continue

            writer.escribir(final_lap_data)
            processed_laps += 1
            column_count = len(final_lap_data.columns)

            if lap_index % 20 == 0:
                print(f"  Vueltas procesadas: {lap_index}")
            if lap_index % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if processed_laps == 0 or not writer.finalizar():
            print("No hay vueltas disponibles para construir el dataset final.")
            return None
    except Exception:
        writer.descartar()
        raise

    print(f"Dataset final guardado en: {FINAL_DATASET_FILE}")
    print(f"Filas: {writer.rows_written:,} | Columnas: {column_count}")
    return FINAL_DATASET_FILE


if __name__ == "__main__":
    print("Este modulo agrupa la logica de construccion de datasets.")
    print("Usa main.py para ejecutar fases concretas segun los flags de config.")
