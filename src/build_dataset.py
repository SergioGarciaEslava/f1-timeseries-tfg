"""Shared dataset builders for phase 2 (base) and phase 4 (final)."""

from __future__ import annotations

import gc
import json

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
    """Write parquet data incrementally to avoid holding full datasets in memory."""

    def __init__(self, output_file, target_rows: int = PARQUET_WRITE_BATCH_ROWS):
        self.output_file = output_file
        self.temp_file = output_file.with_name(f"{output_file.stem}.tmp{output_file.suffix}")
        self.writer: pq.ParquetWriter | None = None
        self.rows_written = 0
        self.target_rows = target_rows
        self.pending_chunks: list[pd.DataFrame] = []
        self.pending_rows = 0

    def _flush_pending(self) -> None:
        """Write buffered rows as one parquet row group."""
        if not self.pending_chunks:
            return

        ensure_directories([self.output_file.parent])
        if len(self.pending_chunks) == 1:
            combined = self.pending_chunks[0]
        else:
            combined = pd.concat(self.pending_chunks, ignore_index=True)

        table = pa.Table.from_pandas(combined, preserve_index=False)

        if self.writer is None:
            if self.temp_file.exists():
                self.temp_file.unlink()
            self.writer = pq.ParquetWriter(self.temp_file, table.schema)

        self.writer.write_table(table)
        self.rows_written += len(combined)
        self.pending_chunks = []
        self.pending_rows = 0

    def write(self, data: pd.DataFrame) -> None:
        """Append one chunk to the parquet output."""
        if data.empty:
            return

        self.pending_chunks.append(data)
        self.pending_rows += len(data)

        if self.pending_rows >= self.target_rows:
            self._flush_pending()

    def finalize(self) -> bool:
        """Close the writer and atomically replace the target parquet."""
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
        """Remove partially written parquet output after an error."""
        self.pending_chunks = []
        self.pending_rows = 0
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.temp_file.exists():
            self.temp_file.unlink()


def _combine_lap_parts(lap_parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge partial lap chunks from parquet batches into one DataFrame."""
    if len(lap_parts) == 1:
        return lap_parts[0].reset_index(drop=True)
    return pd.concat(lap_parts, ignore_index=True)


def _iter_laps_from_parquet(parquet_file):
    """Yield one full lap at a time from a parquet file using streaming reads."""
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

        del batch_data

    if current_lap_uid is not None:
        yield current_lap_uid, _combine_lap_parts(current_lap_parts)


def _to_binary(value) -> int:
    """Convert common boolean-like values to 0/1."""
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
    """Fill missing values without mixing incompatible data types."""
    clean_data = data.copy().ffill()

    # Rainfall is binary in FastF1 weather data; keep it explicitly numeric.
    if "Rainfall" in clean_data.columns:
        clean_data["Rainfall"] = clean_data["Rainfall"].apply(_to_binary).astype("int8")

    numeric_cols = clean_data.select_dtypes(include=["number"]).columns
    if len(numeric_cols) > 0:
        clean_data[numeric_cols] = clean_data[numeric_cols].fillna(0)

    object_cols = clean_data.select_dtypes(include=["object"]).columns
    for col in object_cols:
        clean_data[col] = clean_data[col].fillna("Unknown")

    bool_cols = clean_data.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        clean_data[col] = clean_data[col].fillna(False).astype("int8")

    return clean_data


def build_base_lap_data(lap_data: pd.DataFrame) -> pd.DataFrame:
    """Create target and hand-crafted features for one lap."""
    lap_data = lap_data.sort_values("SampleInLap").copy()

    lap_data = add_target_column(
        lap_data,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        target_seconds=config.TARGET_SECONDS,
    )
    lap_data = add_physical_features(lap_data, sample_rate_hz=config.SAMPLE_RATE_HZ)
    lap_data = add_rolling_features(
        lap_data,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        window_seconds=config.ROLLING_WINDOW_SECONDS,
    )

    lap_data = lap_data.dropna(subset=[config.TARGET_COLUMN])
    lap_data = normalize_types_and_missing_values(lap_data)
    return lap_data


def build_base_dataset():
    """Build the base dataset and save it incrementally to parquet."""
    print_phase("PHASE 2 - BUILD BASE DATASET")

    raw_files = list_parquet_files(config.RAW_DATA_DIR)
    if not raw_files:
        print(f"No raw parquet files found in {config.RAW_DATA_DIR}")
        return None

    writer = _ParquetChunkWriter(BASE_DATASET_FILE)
    processed_laps = 0

    try:
        for raw_file in raw_files:
            print(f"Processing raw file: {raw_file.name}")
            raw_data = pd.read_parquet(raw_file)

            for lap_uid, lap_data in raw_data.groupby("LapUID", sort=False):
                if lap_data.empty:
                    continue
                try:
                    processed_lap = build_base_lap_data(lap_data)
                    if processed_lap.empty:
                        continue
                    writer.write(processed_lap)
                    processed_laps += 1
                    del processed_lap
                except Exception as error:
                    print(f"  Lap {lap_uid} skipped ({error})")

            del raw_data
            if processed_laps % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if processed_laps == 0 or not writer.finalize():
            print("No laps were processed.")
            return None

    except Exception:
        writer.discard()
        raise

    print(f"Saved base dataset: {BASE_DATASET_FILE}")
    print(f"Rows: {writer.rows_written:,} | Laps: {processed_laps:,}")

    return BASE_DATASET_FILE


def load_selected_tsfel_features() -> list[str] | None:
    """Load selected TSFEL feature names if selection phase already ran."""
    if not SELECTED_TSFEL_FILE.exists():
        print("Selected TSFEL file not found. Final dataset will include all TSFEL features.")
        return None

    with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as file:
        selected_features = json.load(file)

    if not isinstance(selected_features, list):
        return None

    print(f"Using {len(selected_features)} selected TSFEL features")
    return selected_features


def build_final_dataset():
    """Build the final dataset and save it incrementally to parquet."""
    print_phase("PHASE 4 - BUILD FINAL DATASET")

    if not BASE_DATASET_FILE.exists():
        print(f"Base dataset not found: {BASE_DATASET_FILE}")
        return None

    selected_features = load_selected_tsfel_features()

    tsfel_cfg = tsfel.get_features_by_domain("statistical")
    writer = _ParquetChunkWriter(FINAL_DATASET_FILE)
    print("Adding TSFEL features lap by lap...")

    processed_laps = 0
    column_count = 0

    try:
        for idx, (lap_uid, lap_data) in enumerate(_iter_laps_from_parquet(BASE_DATASET_FILE), start=1):
            lap_data = lap_data.sort_values("SampleInLap").copy()

            try:
                tsfel_data = extract_tsfel_features_for_lap(
                    lap_data,
                    selected_features=selected_features,
                    feature_config=tsfel_cfg,
                )
            except Exception as error:
                print(f"  Lap {lap_uid} skipped in phase 4 (TSFEL error: {error})")
                continue

            lap_with_tsfel = lap_data.join(tsfel_data, how="left")
            lap_with_tsfel = normalize_types_and_missing_values(lap_with_tsfel)

            writer.write(lap_with_tsfel)
            processed_laps += 1
            column_count = len(lap_with_tsfel.columns)
            del tsfel_data
            del lap_with_tsfel
            del lap_data

            if idx % 20 == 0:
                print(f"  Processed laps: {idx}")
            if idx % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if processed_laps == 0 or not writer.finalize():
            print("No laps available to build final dataset.")
            return None

    except Exception:
        writer.discard()
        raise

    print(f"Saved final dataset: {FINAL_DATASET_FILE}")
    print(f"Rows: {writer.rows_written:,} | Columns: {column_count}")

    return FINAL_DATASET_FILE


if __name__ == "__main__":
    print("Running phase 2 + phase 4 from build_dataset.py")
    print("For a clearer flow, you can also run:")
    print("  - python src/build_base_dataset.py")
    print("  - python src/build_final_dataset.py")
    build_base_dataset()
    build_final_dataset()
