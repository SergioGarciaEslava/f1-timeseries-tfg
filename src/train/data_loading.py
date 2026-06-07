"""Carga, seleccion de columnas y split por vuelta para entrenamiento."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import config
from src.train.preprocessing import DROP_COLUMNS, normalizar_tabla

FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
TSFEL_RANKING_FILE = config.paths.feature_selection_dir / "tsfel_feature_ranking.csv"
SPLIT_INFO_FILE = config.paths.artifacts_dir / "train_test_laps.json"

TRAIN_TSFEL_MAX_FEATURES = config.tsfel.max_features


def obtener_filtros_dataset(
    lap_ids: list[str] | None = None,
) -> list[tuple[str, str, object]] | None:
    """Construye filtros parquet para el subconjunto pedido."""
    if not lap_ids:
        return None
    return [("LapUID", "in", lap_ids)]


def cargar_metadatos_division(lap_ids: list[str]) -> pd.DataFrame:
    """Carga filas por vuelta sin leer todo el dataset."""
    metadata = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID", "Year", config.train.target_column],
        filters=obtener_filtros_dataset(lap_ids),
    )
    metadata = metadata.replace([np.inf, -np.inf], np.nan)
    metadata = metadata.dropna(subset=[config.train.target_column])

    return (
        metadata.groupby("LapUID", sort=False)
        .agg(
            Year=("Year", "first"),
            row_count=(config.train.target_column, "size"),
        )
        .reset_index()
    )


def cargar_nombres_tsfel_clasificados() -> list[str] | None:
    """Carga las variables TSFEL seleccionadas para recortar entrenamiento."""
    if SELECTED_TSFEL_FILE.exists():
        with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as file:
            selected_features = json.load(file)
        if isinstance(selected_features, list):
            feature_names = [str(feature) for feature in selected_features]
            if feature_names:
                return feature_names

    if TSFEL_RANKING_FILE.exists():
        ranking = pd.read_csv(TSFEL_RANKING_FILE)
        if "feature" in ranking.columns:
            feature_names = ranking["feature"].dropna().astype(str).tolist()
            if feature_names:
                return feature_names

    return None


def split_lap_ids(lap_metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split cronologico por LapUID: test queda al final del eje temporal."""
    unique_laps = (
        lap_metadata[["LapUID", "Year"]]
        .drop_duplicates("LapUID")
        .sort_values(["Year", "LapUID"], kind="mergesort")
    )
    if len(unique_laps) < 2:
        raise ValueError(
            "Se necesitan al menos 2 vueltas para hacer el split train/test."
        )

    test_lap_count = max(1, int(round(len(unique_laps) * config.train.test_lap_ratio)))
    test_lap_count = min(test_lap_count, len(unique_laps) - 1)

    train_laps = unique_laps.iloc[:-test_lap_count]["LapUID"].tolist()
    test_laps = unique_laps.iloc[-test_lap_count:]["LapUID"].tolist()
    return sorted(train_laps), sorted(test_laps)


def dividir_por_vuelta() -> tuple[list[str], list[str]]:
    """Divide el dataset en train y test usando grupos completos de LapUID."""
    # Split por vuelta completa para evitar leakage entre muestras de la misma serie.
    lap_metadata = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID", "Year"],
        filters=obtener_filtros_dataset(),
    )
    return split_lap_ids(lap_metadata)


def construir_folds_temporales(
    data: pd.DataFrame, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Crea folds expansivos por vuelta, siempre validando contra vueltas posteriores."""
    laps = (
        data[["LapUID", "Year"]]
        .drop_duplicates("LapUID")
        .sort_values(["Year", "LapUID"], kind="mergesort")["LapUID"]
        .to_numpy()
    )
    if len(laps) < 2:
        return []
    chunks = np.array_split(laps, min(n_splits, len(laps) - 1) + 1)
    folds = []
    for index in range(1, len(chunks)):
        train_laps = set(np.concatenate(chunks[:index]))
        val_laps = set(chunks[index])
        train_idx = np.flatnonzero(data["LapUID"].isin(train_laps).to_numpy())
        val_idx = np.flatnonzero(data["LapUID"].isin(val_laps).to_numpy())
        folds.append((train_idx, val_idx))
    return folds


def guardar_informacion_division(
    train_laps: list[str],
    test_laps: list[str],
    train_rows: int,
    test_rows: int,
    sampled_train_rows: int,
    sampled_test_rows: int,
    sampled_train_laps: list[str],
    sampled_test_laps: list[str],
) -> None:
    """Guarda el split por vueltas y el muestreo aplicado."""
    split_info = {
        "train_laps": train_laps,
        "test_laps": test_laps,
        "sampled_train_laps": sampled_train_laps,
        "sampled_test_laps": sampled_test_laps,
        "train_lap_count": int(len(train_laps)),
        "test_lap_count": int(len(test_laps)),
        "sampled_train_lap_count": int(len(sampled_train_laps)),
        "sampled_test_lap_count": int(len(sampled_test_laps)),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "sampled_train_rows": int(sampled_train_rows),
        "sampled_test_rows": int(sampled_test_rows),
        "train_tsfel_max_features": TRAIN_TSFEL_MAX_FEATURES,
    }

    with open(SPLIT_INFO_FILE, "w", encoding="utf-8") as file:
        json.dump(split_info, file, indent=2)


def obtener_columnas_entrenamiento() -> list[str]:
    """Lee el esquema parquet y descarta columnas que no usa entrenamiento."""
    schema_columns = pq.ParquetFile(FINAL_DATASET_FILE).schema.names
    columns = [column for column in schema_columns if column not in DROP_COLUMNS]

    if not TRAIN_TSFEL_MAX_FEATURES:
        return columns

    ranked_tsfel_features = cargar_nombres_tsfel_clasificados()
    if not ranked_tsfel_features:
        print("Se ignora el limite TSFEL: no existe ranking o seleccion previa.")
        return columns

    selected_tsfel = set(ranked_tsfel_features[:TRAIN_TSFEL_MAX_FEATURES])
    trimmed_columns: list[str] = []

    for column_name in columns:
        if column_name in selected_tsfel:
            trimmed_columns.append(column_name)
            continue
        if column_name in ranked_tsfel_features:
            continue
        trimmed_columns.append(column_name)

    print(
        f"Entrenando con {len(selected_tsfel):,} variables TSFEL "
        f"(seleccion guardada, limite {TRAIN_TSFEL_MAX_FEATURES})."
    )
    return trimmed_columns


def cargar_tabla_division(lap_ids: list[str], columns: list[str]) -> pd.DataFrame:
    """Carga un split desde parquet sin materializar el dataset completo."""
    data = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=columns,
        filters=obtener_filtros_dataset(lap_ids),
    )
    return normalizar_tabla(data)


def muestrear_vueltas_por_ano(
    lap_metadata: pd.DataFrame,
    max_rows: int | None,
    split_name: str,
) -> tuple[list[str], int]:
    """Recorta por vueltas completas y mantiene representacion de cada ano."""
    total_rows = int(lap_metadata["row_count"].sum()) if not lap_metadata.empty else 0
    if max_rows is None or total_rows <= max_rows:
        return sorted(lap_metadata["LapUID"].astype(str).tolist()), total_rows

    print(
        f"El split {split_name} se reduce de {total_rows:,} a unas {max_rows:,} filas "
        "muestreando vueltas completas y manteniendo anos."
    )

    selected_laps: list[str] = []
    selected_rows = 0
    remaining_groups: list[pd.DataFrame] = []

    for year_offset, (_year, year_frame) in enumerate(
        lap_metadata.groupby("Year", sort=True), start=1
    ):
        year_rows = int(year_frame["row_count"].sum())
        year_target = max(1, int(round(max_rows * year_rows / total_rows)))
        shuffled = year_frame.sample(
            frac=1.0, random_state=config.train.random_state + year_offset
        ).reset_index(drop=True)
        year_laps: list[str] = []
        year_selected_rows = 0
        # Vuelta completa: cortar a mitad rompe la continuidad temporal y TSFEL.
        for _, row in shuffled.iterrows():
            if year_laps and year_selected_rows >= year_target:
                break
            year_laps.append(str(row["LapUID"]))
            year_selected_rows += int(row["row_count"])

        selected_laps.extend(year_laps)
        selected_rows += year_selected_rows
        remaining_groups.append(year_frame[~year_frame["LapUID"].isin(year_laps)])

    if selected_rows < max_rows and remaining_groups:
        remaining_laps = pd.concat(remaining_groups, ignore_index=True)
        shuffled = remaining_laps.sample(
            frac=1.0, random_state=config.train.random_state + 10_000
        ).reset_index(drop=True)
        for _, row in shuffled.iterrows():
            if selected_laps and selected_rows >= max_rows:
                break
            selected_laps.append(str(row["LapUID"]))
            selected_rows += int(row["row_count"])

    return sorted(set(selected_laps)), selected_rows
