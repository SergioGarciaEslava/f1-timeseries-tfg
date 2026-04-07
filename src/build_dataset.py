"""Constructores de datasets para la fase 2 y la fase 4."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tsfel

from src import config
from src.data_pipeline import (
    add_physical_features,
    add_rolling_features,
    add_target_column,
    extract_tsfel_features_for_lap,
)
from src.utils import ensure_directories, list_parquet_files, print_phase


BASE_DATASET_FILE = config.INTERIM_DATA_DIR / "base_dataset.parquet"
FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
SELECTED_TSFEL_FILE = config.FEATURE_SELECTION_DIR / "selected_tsfel_features.json"
PARQUET_READ_BATCH_ROWS = 50_000
PARQUET_WRITE_BATCH_ROWS = 25_000
GC_INTERVAL_LAPS = 200


class _ParquetChunkWriter:
    """Escribe parquet por bloques para no retener todo el dataset en memoria."""

    def __init__(self, output_file: Path, target_rows: int = PARQUET_WRITE_BATCH_ROWS):
        self.output_file = output_file
        self.temp_file = output_file.with_name(f"{output_file.stem}.tmp{output_file.suffix}")
        self.writer: pq.ParquetWriter | None = None
        self.rows_written = 0
        self.target_rows = target_rows
        self.pending_chunks: list[pd.DataFrame] = []
        self.pending_rows = 0

    def _flush_pending(self) -> None:
        """Vuelca a disco los bloques acumulados."""
        if not self.pending_chunks:
            return

        ensure_directories([self.output_file.parent])
        if len(self.pending_chunks) == 1:
            combined_chunk = self.pending_chunks[0]
        else:
            combined_chunk = pd.concat(self.pending_chunks, ignore_index=True)

        table = pa.Table.from_pandas(combined_chunk, preserve_index=False)

        if self.writer is None:
            if self.temp_file.exists():
                self.temp_file.unlink()
            self.writer = pq.ParquetWriter(self.temp_file, table.schema)

        self.writer.write_table(table)
        self.rows_written += len(combined_chunk)
        self.pending_chunks = []
        self.pending_rows = 0

    def write(self, data: pd.DataFrame) -> None:
        """Anade un bloque al buffer de escritura."""
        if data.empty:
            return

        self.pending_chunks.append(data)
        self.pending_rows += len(data)

        if self.pending_rows >= self.target_rows:
            self._flush_pending()

    def finalize(self) -> bool:
        """Cierra el writer y promociona el temporal a salida final."""
        self._flush_pending()

        if self.writer is None:
            if self.temp_file.exists():
                self.temp_file.unlink()
            return False

        self.writer.close()
        self.temp_file.replace(self.output_file)
        self.writer = None
        return True

    def discard(self) -> None:
        """Limpia el estado parcial si ocurre un error."""
        self.pending_chunks = []
        self.pending_rows = 0

        if self.writer is not None:
            self.writer.close()
            self.writer = None

        if self.temp_file.exists():
            self.temp_file.unlink()


def _combine_lap_parts(lap_parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Une fragmentos de una misma vuelta leidos en varios lotes parquet."""
    if len(lap_parts) == 1:
        return lap_parts[0].reset_index(drop=True)

    return pd.concat(lap_parts, ignore_index=True)


def _iter_laps_from_parquet(parquet_file: Path):
    """Devuelve vueltas completas aunque el parquet se lea por lotes."""
    parquet = pq.ParquetFile(parquet_file)
    current_lap_uid = None
    current_lap_parts: list[pd.DataFrame] = []

    for batch in parquet.iter_batches(batch_size=PARQUET_READ_BATCH_ROWS):
        batch_data = batch.to_pandas()
        if batch_data.empty:
            continue

        for lap_uid, lap_data in batch_data.groupby("LapUID", sort=False):
            if current_lap_uid is None:
                current_lap_uid = lap_uid
                current_lap_parts = [lap_data.copy()]
                continue

            if lap_uid == current_lap_uid:
                current_lap_parts.append(lap_data.copy())
                continue

            yield current_lap_uid, _combine_lap_parts(current_lap_parts)
            current_lap_uid = lap_uid
            current_lap_parts = [lap_data.copy()]

    if current_lap_uid is not None:
        yield current_lap_uid, _combine_lap_parts(current_lap_parts)


def _to_binary(value) -> int:
    """Convierte valores booleanos habituales a 0 o 1."""
    if pd.isna(value):
        return 0
    if isinstance(value, bool):
        return int(value)

    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "t"}:
        return 1
    if text in {"0", "false", "no", "n", "f", ""}:
        return 0

    try:
        return int(float(value) != 0.0)
    except (TypeError, ValueError):
        return 0


def normalize_types_and_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Rellena ausentes sin mezclar tipos incompatibles."""
    normalized_data = data.copy().ffill()

    if "Rainfall" in normalized_data.columns:
        normalized_data["Rainfall"] = normalized_data["Rainfall"].apply(_to_binary).astype("int8")

    numeric_columns = normalized_data.select_dtypes(include=["number"]).columns
    if len(numeric_columns) > 0:
        normalized_data[numeric_columns] = normalized_data[numeric_columns].fillna(0)

    object_columns = normalized_data.select_dtypes(include=["object"]).columns
    for column_name in object_columns:
        normalized_data[column_name] = normalized_data[column_name].fillna("Unknown")

    bool_columns = normalized_data.select_dtypes(include=["bool"]).columns
    for column_name in bool_columns:
        normalized_data[column_name] = normalized_data[column_name].fillna(False).astype("int8")

    return normalized_data


def build_base_lap_data(lap_data: pd.DataFrame) -> pd.DataFrame:
    """Construye target y variables derivadas para una vuelta."""
    lap_data_sorted = lap_data.sort_values("SampleInLap").copy()

    lap_with_target = add_target_column(
        lap_data_sorted,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        target_seconds=config.TARGET_SECONDS,
    )
    lap_with_physics = add_physical_features(
        lap_with_target,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
    )
    lap_with_rolling = add_rolling_features(
        lap_with_physics,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        window_seconds=config.ROLLING_WINDOW_SECONDS,
    )

    lap_ready = lap_with_rolling.dropna(subset=[config.TARGET_COLUMN])
    return normalize_types_and_missing_values(lap_ready)


def process_raw_file(raw_file: Path, writer: _ParquetChunkWriter) -> int:
    """Procesa un parquet raw y escribe las vueltas validas en el writer."""
    processed_laps = 0
    raw_data = pd.read_parquet(raw_file)

    for lap_uid, lap_data in raw_data.groupby("LapUID", sort=False):
        if lap_data.empty:
            continue

        try:
            processed_lap = build_base_lap_data(lap_data)
        except Exception as error:
            print(f"  Vuelta {lap_uid} descartada ({error})")
            continue

        if processed_lap.empty:
            continue

        writer.write(processed_lap)
        processed_laps += 1

    return processed_laps


def build_base_dataset() -> Path | None:
    """Construye el dataset base y lo guarda por bloques en parquet."""
    print_phase("PHASE 2 - BUILD BASE DATASET")

    raw_files = list_parquet_files(config.RAW_DATA_DIR)
    if not raw_files:
        print(f"No se encontraron parquet raw en {config.RAW_DATA_DIR}")
        return None

    writer = _ParquetChunkWriter(BASE_DATASET_FILE)
    total_processed_laps = 0

    try:
        for raw_file in raw_files:
            print(f"Procesando raw file: {raw_file.name}")
            total_processed_laps += process_raw_file(raw_file, writer)

            if total_processed_laps % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if total_processed_laps == 0 or not writer.finalize():
            print("No se pudo procesar ninguna vuelta.")
            return None
    except Exception:
        writer.discard()
        raise

    print(f"Dataset base guardado en: {BASE_DATASET_FILE}")
    print(f"Filas: {writer.rows_written:,} | Vueltas: {total_processed_laps:,}")
    return BASE_DATASET_FILE


def load_selected_tsfel_features() -> list[str] | None:
    """Carga la lista de variables TSFEL seleccionadas si existe."""
    if not SELECTED_TSFEL_FILE.exists():
        print("No existe selected_tsfel_features.json. Se usaran todas las variables TSFEL.")
        return None

    with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as file:
        selected_features = json.load(file)

    if not isinstance(selected_features, list):
        return None

    print(f"Usando {len(selected_features)} variables TSFEL seleccionadas")
    return selected_features


def build_final_lap_data(
    lap_data: pd.DataFrame,
    selected_features: list[str] | None,
    tsfel_config: dict,
) -> pd.DataFrame:
    """Anade TSFEL a una vuelta del dataset base."""
    lap_data_sorted = lap_data.sort_values("SampleInLap").copy()
    tsfel_data = extract_tsfel_features_for_lap(
        lap_data_sorted,
        selected_features=selected_features,
        feature_config=tsfel_config,
    )
    lap_with_tsfel = lap_data_sorted.join(tsfel_data, how="left")
    return normalize_types_and_missing_values(lap_with_tsfel)


def build_final_dataset() -> Path | None:
    """Construye el dataset final y lo guarda por bloques en parquet."""
    print_phase("PHASE 4 - BUILD FINAL DATASET")

    if not BASE_DATASET_FILE.exists():
        print(f"No existe el dataset base: {BASE_DATASET_FILE}")
        return None

    selected_features = load_selected_tsfel_features()
    tsfel_config = tsfel.get_features_by_domain("statistical")
    writer = _ParquetChunkWriter(FINAL_DATASET_FILE)

    processed_laps = 0
    column_count = 0
    print("Anadiendo TSFEL vuelta a vuelta...")

    try:
        for lap_index, (lap_uid, lap_data) in enumerate(_iter_laps_from_parquet(BASE_DATASET_FILE), start=1):
            try:
                final_lap_data = build_final_lap_data(
                    lap_data,
                    selected_features=selected_features,
                    tsfel_config=tsfel_config,
                )
            except Exception as error:
                print(f"  Vuelta {lap_uid} descartada en fase 4 (TSFEL: {error})")
                continue

            writer.write(final_lap_data)
            processed_laps += 1
            column_count = len(final_lap_data.columns)

            if lap_index % 20 == 0:
                print(f"  Vueltas procesadas: {lap_index}")
            if lap_index % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if processed_laps == 0 or not writer.finalize():
            print("No hay vueltas disponibles para construir el dataset final.")
            return None
    except Exception:
        writer.discard()
        raise

    print(f"Dataset final guardado en: {FINAL_DATASET_FILE}")
    print(f"Filas: {writer.rows_written:,} | Columnas: {column_count}")
    return FINAL_DATASET_FILE


if __name__ == "__main__":
    print("Ejecutando fase 2 y fase 4 desde build_dataset.py")
    print("Si prefieres, tambien puedes lanzar:")
    print("  - python src/build_base_dataset.py")
    print("  - python src/build_final_dataset.py")
    build_base_dataset()
    build_final_dataset()
