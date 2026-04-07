"""Fase 3: selecciona variables TSFEL con filtros simples."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import tsfel
from sklearn.feature_selection import mutual_info_regression

from src import config
from src.data_pipeline import extract_tsfel_features_for_lap
from src.utils import print_phase


BASE_DATASET_FILE = config.INTERIM_DATA_DIR / "base_dataset.parquet"
RANKING_FILE = config.FEATURE_SELECTION_DIR / "tsfel_feature_ranking.csv"
SELECTED_FEATURES_FILE = config.FEATURE_SELECTION_DIR / "selected_tsfel_features.json"
SUMMARY_FILE = config.FEATURE_SELECTION_DIR / "feature_selection_summary.json"


def sample_laps(base_data: pd.DataFrame, max_laps: int) -> pd.DataFrame:
    """Toma una muestra aleatoria controlada de vueltas para limitar el uso de RAM."""
    lap_ids = base_data["LapUID"].drop_duplicates()

    if len(lap_ids) <= max_laps:
        selected_laps = lap_ids
    else:
        selected_laps = lap_ids.sample(max_laps, random_state=config.RANDOM_STATE)

    return base_data[base_data["LapUID"].isin(selected_laps)].copy()


def build_tsfel_matrix(sample_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extrae variables TSFEL vuelta a vuelta y devuelve matriz de variables y target."""
    tsfel_cfg = tsfel.get_features_by_domain("statistical")

    feature_chunks: list[pd.DataFrame] = []
    target_chunks: list[pd.Series] = []

    total_laps = sample_data["LapUID"].nunique()
    for idx, (lap_uid, lap_data) in enumerate(sample_data.groupby("LapUID", sort=False), start=1):
        lap_data = lap_data.sort_values("SampleInLap")

        try:
            tsfel_data = extract_tsfel_features_for_lap(
                lap_data,
                selected_features=None,
                feature_config=tsfel_cfg,
            )
        except Exception as error:
            print(f"  Lap {lap_uid} skipped in phase 3 (TSFEL error: {error})")
            continue

        if tsfel_data.empty:
            continue

        y = lap_data.loc[tsfel_data.index, config.TARGET_COLUMN]
        valid_mask = y.notna()

        tsfel_data = tsfel_data.loc[valid_mask]
        y = y.loc[valid_mask]

        if tsfel_data.empty:
            continue

        feature_chunks.append(tsfel_data)
        target_chunks.append(y)

        if idx % 20 == 0 or idx == total_laps:
            print(f"  TSFEL laps processed: {idx}/{total_laps}")

    if not feature_chunks:
        return pd.DataFrame(), pd.Series(dtype=float)

    features = pd.concat(feature_chunks, axis=0)
    target = pd.concat(target_chunks, axis=0)
    return features, target


def clean_feature_matrix(features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Elimina columnas con demasiados NaN o constantes y rellena los NaN restantes."""
    initial_columns = len(features.columns)

    nan_ratio = features.isna().mean()
    keep_nan = nan_ratio[nan_ratio <= config.TSFEL_MAX_NAN_RATIO].index
    features = features[keep_nan]

    nunique = features.nunique(dropna=False)
    keep_non_constant = nunique[nunique > 1].index
    features = features[keep_non_constant]

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True))
    features = features.fillna(0)

    summary = {
        "initial_tsfel_columns": initial_columns,
        "after_nan_filter": len(keep_nan),
        "after_constant_filter": len(features.columns),
    }
    return features, summary


def correlation_filter(features: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list[str]]:
    """Elimina una variable de cada par con correlacion alta."""
    if features.empty:
        return features, []

    corr_matrix = features.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    columns_to_drop = [col for col in upper.columns if (upper[col] > threshold).any()]
    filtered = features.drop(columns=columns_to_drop)

    return filtered, columns_to_drop


def rank_and_select_features(features: pd.DataFrame, target: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Ordena variables con MI y correlacion con el target y selecciona el mejor subconjunto."""
    if features.empty:
        return pd.DataFrame(columns=["feature", "mutual_information", "abs_correlation_with_target"]), []

    mi_scores = mutual_info_regression(features, target, random_state=config.RANDOM_STATE)

    ranking = pd.DataFrame(
        {
            "feature": features.columns,
            "mutual_information": mi_scores,
            "abs_correlation_with_target": features.apply(lambda col: col.corr(target)).abs().values,
        }
    ).sort_values("mutual_information", ascending=False)

    selected = ranking[ranking["mutual_information"] >= config.TSFEL_MIN_MUTUAL_INFO]["feature"].tolist()

    if not selected:
        selected = ranking.head(config.TSFEL_MAX_FEATURES)["feature"].tolist()
    else:
        selected = selected[: config.TSFEL_MAX_FEATURES]

    return ranking, selected


def run_tsfel_feature_selection() -> None:
    """Ejecuta la seleccion de variables TSFEL y guarda ranking y seleccion final."""
    print_phase("PHASE 3 - TSFEL FEATURE SELECTION")

    if not BASE_DATASET_FILE.exists():
        print(f"Base dataset not found: {BASE_DATASET_FILE}")
        return

    base_data = pd.read_parquet(BASE_DATASET_FILE)
    sample_data = sample_laps(base_data, config.TSFEL_SELECTION_MAX_LAPS)

    print(f"Sample rows: {len(sample_data):,}")
    print(f"Sample laps: {sample_data['LapUID'].nunique()}")

    tsfel_features, target = build_tsfel_matrix(sample_data)
    if tsfel_features.empty:
        print("TSFEL extraction returned no data.")
        return

    tsfel_features, clean_summary = clean_feature_matrix(tsfel_features)
    if tsfel_features.empty:
        print("No TSFEL features left after NaN/constant filtering.")
        return

    tsfel_features, dropped_by_corr = correlation_filter(
        tsfel_features,
        threshold=config.TSFEL_CORRELATION_THRESHOLD,
    )
    if tsfel_features.empty:
        print("No TSFEL features left after correlation filtering.")
        return

    ranking, selected = rank_and_select_features(tsfel_features, target.loc[tsfel_features.index])

    ranking.to_csv(RANKING_FILE, index=False)
    with open(SELECTED_FEATURES_FILE, "w", encoding="utf-8") as file:
        json.dump(selected, file, indent=2)

    summary = {
        "sample_rows": int(len(sample_data)),
        "sample_laps": int(sample_data["LapUID"].nunique()),
        "clean_summary": clean_summary,
        "dropped_by_correlation": len(dropped_by_corr),
        "final_ranked_features": int(len(ranking)),
        "selected_features": int(len(selected)),
        "selected_feature_names": selected,
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Saved ranking: {RANKING_FILE}")
    print(f"Saved selected features: {SELECTED_FEATURES_FILE}")
    print(f"Saved summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    run_tsfel_feature_selection()
