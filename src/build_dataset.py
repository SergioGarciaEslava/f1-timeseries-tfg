"""Shared dataset builders for phase 2 (base) and phase 4 (final)."""

from __future__ import annotations

import json

import pandas as pd
import tsfel

from src import config
from src.data_pipeline import (
    add_physical_features,
    add_rolling_features,
    add_target_column,
    extract_tsfel_features_for_lap,
)
from src.utils import list_parquet_files, print_phase


BASE_DATASET_FILE = config.INTERIM_DATA_DIR / "base_dataset.parquet"
FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
SELECTED_TSFEL_FILE = config.FEATURE_SELECTION_DIR / "selected_tsfel_features.json"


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


def build_base_dataset() -> pd.DataFrame:
    """Build base dataset from extracted raw parquet files."""
    print_phase("PHASE 2 - BUILD BASE DATASET")

    raw_files = list_parquet_files(config.RAW_DATA_DIR)
    if not raw_files:
        print(f"No raw parquet files found in {config.RAW_DATA_DIR}")
        return pd.DataFrame()

    all_chunks: list[pd.DataFrame] = []

    for raw_file in raw_files:
        print(f"Processing raw file: {raw_file.name}")
        raw_data = pd.read_parquet(raw_file)

        for lap_uid, lap_data in raw_data.groupby("LapUID", sort=False):
            if lap_data.empty:
                continue
            try:
                processed_lap = build_base_lap_data(lap_data)
                all_chunks.append(processed_lap)
            except Exception as error:
                print(f"  Lap {lap_uid} skipped ({error})")

    if not all_chunks:
        print("No laps were processed.")
        return pd.DataFrame()

    base_dataset = pd.concat(all_chunks, ignore_index=True)
    base_dataset.to_parquet(BASE_DATASET_FILE, index=False)

    print(f"Saved base dataset: {BASE_DATASET_FILE}")
    print(f"Rows: {len(base_dataset):,} | Laps: {base_dataset['LapUID'].nunique()}")

    return base_dataset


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


def build_final_dataset() -> pd.DataFrame:
    """Build final dataset by adding TSFEL features to the base dataset."""
    print_phase("PHASE 4 - BUILD FINAL DATASET")

    if not BASE_DATASET_FILE.exists():
        print(f"Base dataset not found: {BASE_DATASET_FILE}")
        return pd.DataFrame()

    base_dataset = pd.read_parquet(BASE_DATASET_FILE)
    selected_features = load_selected_tsfel_features()

    tsfel_cfg = tsfel.get_features_by_domain("statistical")
    final_chunks: list[pd.DataFrame] = []

    total_laps = base_dataset["LapUID"].nunique()
    print(f"Adding TSFEL features to {total_laps} laps...")

    for idx, (lap_uid, lap_data) in enumerate(base_dataset.groupby("LapUID", sort=False), start=1):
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

        final_chunks.append(lap_with_tsfel)

        if idx % 20 == 0 or idx == total_laps:
            print(f"  Processed laps: {idx}/{total_laps}")

    if not final_chunks:
        print("No laps available to build final dataset.")
        return pd.DataFrame()

    final_dataset = pd.concat(final_chunks, ignore_index=True)
    final_dataset = normalize_types_and_missing_values(final_dataset)
    final_dataset.to_parquet(FINAL_DATASET_FILE, index=False)

    print(f"Saved final dataset: {FINAL_DATASET_FILE}")
    print(f"Rows: {len(final_dataset):,} | Columns: {len(final_dataset.columns)}")

    return final_dataset


if __name__ == "__main__":
    print("Running phase 2 + phase 4 from build_dataset.py")
    print("For a clearer flow, you can also run:")
    print("  - python src/build_base_dataset.py")
    print("  - python src/build_final_dataset.py")
    build_base_dataset()
    build_final_dataset()
