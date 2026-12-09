"""Carga, seleccion de columnas y split por vuelta para entrenamiento."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

from src.config import config
from src.data.quality import filtrar_muestras_calidad_limpia
from src.data.splitting import (
    SPLIT_ASSIGNMENT_FILE,
    SPLIT_METADATA_COLUMNS,
    cargar_asignacion_vueltas,
    dividir_vueltas_cronologicamente,
)
from src.train.artifact_paths import FINAL_DATASET_FILE, SPLIT_INFO_FILE
from src.train.preprocessing import (
    DROP_COLUMNS,
    PREDICTION_INFO_COLUMNS,
    normalizar_tabla,
)

SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
TSFEL_RANKING_FILE = config.paths.feature_selection_dir / "tsfel_feature_ranking.csv"

TRAIN_TSFEL_MAX_FEATURES = config.tsfel.max_features


def _nombres_esquema_final() -> list[str]:
    return pq.ParquetFile(FINAL_DATASET_FILE).schema.names


def _columnas_metadatos_split() -> list[str]:
    schema_names = set(_nombres_esquema_final())
    return [column for column in SPLIT_METADATA_COLUMNS if column in schema_names]


def obtener_filtros_dataset(
    lap_ids: list[str] | None = None,
) -> list[tuple[str, str, object]] | None:
    """Construye filtros parquet para el subconjunto pedido."""
    if not lap_ids:
        return None
    return [("LapUID", "in", lap_ids)]


def _leer_parquet_split(
    lap_ids: list[str],
    columns: list[str],
    solo_calidad_limpia: bool = False,
) -> pd.DataFrame:
    """Lee un subconjunto de vueltas y aplica el filtro de calidad limpia si existe."""
    schema_names = set(_nombres_esquema_final())
    filtrar_calidad = solo_calidad_limpia and "quality_is_clean" in schema_names
    read_columns = list(columns)
    if filtrar_calidad and "quality_is_clean" not in read_columns:
        read_columns.append("quality_is_clean")

    data = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=read_columns,
        filters=obtener_filtros_dataset(lap_ids),
    )
    if filtrar_calidad:
        data = filtrar_muestras_calidad_limpia(data)
        if "quality_is_clean" not in columns:
            data = data.drop(columns=["quality_is_clean"])
    return data


def cargar_metadatos_division(
    lap_ids: list[str],
    solo_calidad_limpia: bool = False,
) -> pd.DataFrame:
    """Carga filas por vuelta sin leer todo el dataset."""
    if not lap_ids:
        return pd.DataFrame(columns=["LapUID", "Year", "row_count"])

    metadata = _leer_parquet_split(
        lap_ids,
        ["LapUID", "Year", config.train.target_column],
        solo_calidad_limpia=solo_calidad_limpia,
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
            return [str(feature) for feature in selected_features]

    if TSFEL_RANKING_FILE.exists():
        ranking = pd.read_csv(TSFEL_RANKING_FILE)
        if "feature" in ranking.columns:
            feature_names = ranking["feature"].dropna().astype(str).tolist()
            if feature_names:
                return feature_names

    return None


def dividir_por_vuelta() -> tuple[list[str], list[str], list[str]]:
    """Divide el dataset en train, calibracion y test por grupos de LapUID."""
    # Split por vuelta completa para evitar leakage entre muestras de la misma serie.
    lap_metadata = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=_columnas_metadatos_split(),
        filters=obtener_filtros_dataset(),
    )
    available_laps = set(lap_metadata["LapUID"].astype(str).unique())
    persisted = cargar_asignacion_vueltas(
        SPLIT_ASSIGNMENT_FILE,
        available_laps=available_laps,
    )
    if persisted is not None:
        train_laps, calibration_laps, test_laps = persisted
        if train_laps and test_laps:
            return train_laps, calibration_laps, test_laps
    return dividir_vueltas_cronologicamente(lap_metadata)


def construir_folds_groupkfold(
    data: pd.DataFrame, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Crea folds GroupKFold por LapUID: ninguna vuelta cae a la vez en train y val."""
    # GroupKFold es determinista (sin shuffle ni random_state): conserva la
    # reproducibilidad mientras garantiza que cada vuelta completa queda en un solo pliegue.
    groups = data["LapUID"].to_numpy()
    n_groups = pd.unique(groups).size
    if n_groups < 2:
        return []
    splits = min(n_splits, n_groups)
    return list(GroupKFold(n_splits=splits).split(data, groups=groups))


def guardar_informacion_division(
    train_laps: list[str],
    test_laps: list[str],
    train_rows: int,
    test_rows: int,
    sampled_train_rows: int,
    sampled_test_rows: int,
    sampled_train_laps: list[str],
    sampled_test_laps: list[str],
    calibration_laps: list[str] | None = None,
    sampled_calibration_laps: list[str] | None = None,
    calibration_rows: int | None = None,
    sampled_calibration_rows: int | None = None,
    calibration_source_split: str | None = None,
) -> None:
    """Guarda el split por vueltas y el muestreo aplicado."""
    calibration_laps = calibration_laps or []
    sampled_calibration_laps = sampled_calibration_laps or []
    effective_calibration_source = calibration_source_split or (
        "calibration" if sampled_calibration_laps else "train"
    )
    split_info = {
        "train_laps": train_laps,
        "calibration_laps": calibration_laps,
        "test_laps": test_laps,
        "sampled_train_laps": sampled_train_laps,
        "sampled_calibration_laps": sampled_calibration_laps,
        "sampled_test_laps": sampled_test_laps,
        "calibration_source_split": effective_calibration_source,
        "train_lap_count": int(len(train_laps)),
        "calibration_lap_count": int(len(calibration_laps)),
        "test_lap_count": int(len(test_laps)),
        "sampled_train_lap_count": int(len(sampled_train_laps)),
        "sampled_calibration_lap_count": int(len(sampled_calibration_laps)),
        "sampled_test_lap_count": int(len(sampled_test_laps)),
        "train_rows": int(train_rows),
        "calibration_rows": int(calibration_rows or 0),
        "test_rows": int(test_rows),
        "sampled_train_rows": int(sampled_train_rows),
        "sampled_calibration_rows": int(sampled_calibration_rows or 0),
        "sampled_test_rows": int(sampled_test_rows),
        "train_tsfel_max_features": TRAIN_TSFEL_MAX_FEATURES,
    }

    with open(SPLIT_INFO_FILE, "w", encoding="utf-8") as file:
        json.dump(split_info, file, indent=2)


def obtener_columnas_entrenamiento() -> list[str]:
    """Lee el esquema parquet y descarta columnas que no usa entrenamiento."""
    schema_columns = _nombres_esquema_final()
    # Conservamos PREDICTION_INFO_COLUMNS (p.ej. SampleInLap) al leer el parquet
    # para los metadatos de predictions.parquet; preparar_variables las excluye de X.
    columns = [
        column
        for column in schema_columns
        if column not in DROP_COLUMNS or column in PREDICTION_INFO_COLUMNS
    ]

    if not TRAIN_TSFEL_MAX_FEATURES:
        return columns

    ranked_tsfel_features = cargar_nombres_tsfel_clasificados()
    if ranked_tsfel_features is None:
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


def cargar_tabla_division(
    lap_ids: list[str],
    columns: list[str],
    solo_calidad_limpia: bool = False,
) -> pd.DataFrame:
    """Carga un split desde parquet sin materializar el dataset completo."""
    if not lap_ids:
        return pd.DataFrame()
    return normalizar_tabla(_leer_parquet_split(lap_ids, columns, solo_calidad_limpia))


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
