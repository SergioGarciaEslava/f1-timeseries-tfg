"""Fase 3: selecciona variables TSFEL con selección greedy guiada por MI."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from functools import partial
import json
import math
import multiprocessing

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_selection import mutual_info_regression

from src.config import config
from src.data._summary import escribir_resumen
from src.data.features import (
    _obtener_config_tsfel_estadistica,
    extraer_variables_tsfel_por_vuelta,
)
from src.data.quality import COLUMNAS_CALIDAD_DATOS
from src.data.splitting import (
    SPLIT_ASSIGNMENT_FILE,
    SPLIT_METADATA_COLUMNS,
    dividir_vueltas_cronologicamente,
    guardar_asignacion_vueltas,
)
from src.utils import imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
RANKING_FILE = config.paths.feature_selection_dir / "tsfel_feature_ranking.csv"
SELECTED_FEATURES_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
SUMMARY_FILE = config.paths.feature_selection_dir / "feature_selection_summary.json"

METADATA_COLUMNS = [
    "LapUID",
    "Year",
    "GP",
    "Driver",
    "Team",
    "Compound",
    "FreshTyre",
    "LapNumber",
    "SampleInLap",
    "Time",
    "SessionTime",
    "Date",
    "ElapsedTime",
    "Distance",
    "X",
    "Y",
    "y_physics_baseline",
    "y_speed_next",
]


def seleccionar_laps_muestra(lap_ids: pd.Series, max_laps: int) -> pd.Series:
    """Selecciona LapUID reproducibles para limitar la muestra TSFEL."""
    unique_laps = lap_ids.drop_duplicates()
    if len(unique_laps) <= max_laps:
        return unique_laps
    return unique_laps.sample(max_laps, random_state=config.train.random_state)


MIN_LAPS_FOR_PARALLEL = 24
MAX_LAP_ERROR_RATIO = 0.10

VueltaSeleccion = tuple[
    pd.DataFrame | None, pd.Series | None, pd.DataFrame | None, str | None
]


def _extraer_vuelta_seleccion(
    lap_item: tuple[str, pd.DataFrame],
    present_existing_columns: list[str],
    target_column: str,
    tsfel_cfg: dict,
    extraction_params: dict,
) -> VueltaSeleccion:
    """Extrae TSFEL de una vuelta y devuelve `(features, target, existentes, error)`.

    `extraction_params` (ventana, paso, frecuencia y senales) se calcula en el
    proceso padre para no depender del `config` reimportado en workers `spawn`.
    """
    lap_uid, lap_data = lap_item
    lap_sorted = lap_data.sort_values("SampleInLap").reset_index(drop=True)
    try:
        tsfel_data = extraer_variables_tsfel_por_vuelta(
            lap_sorted,
            selected_features=None,
            feature_config=tsfel_cfg,
            **extraction_params,
        )
    except Exception as error:
        return (
            None,
            None,
            None,
            f"  Lap {lap_uid} skipped in phase 3 (TSFEL error: {error})",
        )

    if tsfel_data.empty:
        return None, None, None, None

    aligned_rows = lap_sorted.iloc[tsfel_data.index]
    valid_mask = aligned_rows[target_column].notna().to_numpy()
    # Filtramos filas sucias despues de extraer ventanas TSFEL para no
    # unir artificialmente muestras separadas por un apagon del feed.
    if "quality_is_clean" in aligned_rows.columns:
        valid_mask &= (aligned_rows["quality_is_clean"] == 1).to_numpy()
    if not valid_mask.any():
        return None, None, None, None

    aligned_rows = aligned_rows.iloc[valid_mask].reset_index(drop=True)
    existing = (
        aligned_rows[present_existing_columns] if present_existing_columns else None
    )
    return (
        tsfel_data.iloc[valid_mask].reset_index(drop=True),
        aligned_rows[target_column],
        existing,
        None,
    )


def construir_matriz_tsfel_con_contexto(
    sample_data: pd.DataFrame,
    existing_feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Extrae TSFEL y devuelve, alineadas, features, target y variables existentes.

    Recibe:
        sample_data: DataFrame muestreado para la seleccion de variables.
        existing_feature_columns: Columnas base/rolling que se alinean a las filas TSFEL.

    Devuelve:
        `(features_tsfel, target, existing_features)`.
    """
    tsfel_cfg = copy.deepcopy(_obtener_config_tsfel_estadistica())
    target_column = config.train.target_column
    input_columns = [
        column for column in config.tsfel.input_columns if column in sample_data
    ]
    extraction_params = {
        "window_size": max(
            2,
            int(round(config.tsfel.window_meters / config.signal.grid_step_meters)),
        ),
        "step_size": int(config.tsfel.step),
        "spatial_frequency": 1.0 / config.signal.grid_step_meters,
        "input_columns": input_columns,
    }
    present_existing_columns = [
        column
        for column in (existing_feature_columns or [])
        if column in sample_data.columns
    ]
    needed_columns = list(
        dict.fromkeys(
            [
                "LapUID",
                "SampleInLap",
                *input_columns,
                target_column,
                "quality_is_clean",
                *present_existing_columns,
            ]
        )
    )
    sample_data = sample_data[[c for c in needed_columns if c in sample_data]]

    grouped_laps = [
        (str(lap_uid), lap_data)
        for lap_uid, lap_data in sample_data.groupby("LapUID", sort=False)
    ]
    total_laps = len(grouped_laps)
    if total_laps == 0:
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame()

    extract_lap = partial(
        _extraer_vuelta_seleccion,
        present_existing_columns=present_existing_columns,
        target_column=target_column,
        tsfel_cfg=tsfel_cfg,
        extraction_params=extraction_params,
    )
    parallel_workers = config.pipeline.parallel_workers
    use_parallel = parallel_workers > 1 and total_laps >= MIN_LAPS_FOR_PARALLEL

    feature_chunks: list[pd.DataFrame] = []
    target_chunks: list[pd.Series] = []
    existing_chunks: list[pd.DataFrame] = []
    errors: list[str] = []
    progress_every = max(1, total_laps // 10)

    def recoger(results) -> None:
        # map conserva el orden de entrada: mutual_info_regression(random_state)
        # recibe la misma matriz en secuencial y en paralelo.
        for processed, (features, target, existing, error) in enumerate(results, 1):
            if error is not None:
                print(error)
                errors.append(error)
            if features is not None:
                feature_chunks.append(features)
                target_chunks.append(target)
                if existing is not None:
                    existing_chunks.append(existing)
            if processed % progress_every == 0 or processed == total_laps:
                print(f"  TSFEL laps processed: {processed}/{total_laps}")

    if use_parallel:
        chunksize = math.ceil(total_laps / (parallel_workers * 2))
        with ProcessPoolExecutor(
            max_workers=parallel_workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            recoger(executor.map(extract_lap, grouped_laps, chunksize=chunksize))
    else:
        recoger(map(extract_lap, grouped_laps))

    if len(errors) > MAX_LAP_ERROR_RATIO * total_laps:
        raise RuntimeError(
            f"TSFEL fallo en {len(errors)}/{total_laps} vueltas "
            f"(> {MAX_LAP_ERROR_RATIO:.0%}); probable error sistematico. "
            f"Primer error: {errors[0].strip()}"
        )

    if not feature_chunks:
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame()

    features = pd.concat(feature_chunks, axis=0, ignore_index=True)
    target = pd.concat(target_chunks, axis=0, ignore_index=True)
    existing_features = (
        pd.concat(existing_chunks, axis=0, ignore_index=True)
        if existing_chunks
        else pd.DataFrame()
    )
    return features, target, existing_features


def _resumen_por_signal(feature_names: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in feature_names:
        signal = name.split("_", 1)[0]
        counts[signal] = counts.get(signal, 0) + 1
    return counts


def limpiar_matriz_variables(features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Elimina columnas con demasiados NaN o constantes y rellena los NaN restantes.

    Recibe:
        features: Matriz de variables sobre la que se aplican filtros o rankings.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    initial_columns = list(features.columns)
    print(f"TSFEL columnas iniciales: {len(initial_columns)}")

    nan_ratio = features.isna().mean()
    dropped_by_nan = nan_ratio[nan_ratio > config.tsfel.max_nan_ratio].index.tolist()
    keep_nan = nan_ratio[nan_ratio <= config.tsfel.max_nan_ratio].index
    features = features[keep_nan]
    print(
        f"Tras filtro NaN (>{config.tsfel.max_nan_ratio * 100:.0f}%): "
        f"{len(features.columns)}"
    )

    nunique = features.nunique(dropna=False)
    dropped_by_constant = nunique[nunique <= 1].index.tolist()
    keep_non_constant = nunique[nunique > 1].index
    features = features[keep_non_constant]
    print(f"Tras filtro constantes: {len(features.columns)}")

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True))
    features = features.fillna(0)

    summary = {
        "initial_tsfel_columns": len(initial_columns),
        "after_nan_filter": len(keep_nan),
        "after_constant_filter": len(features.columns),
        "dropped_by_nan_count": len(dropped_by_nan),
        "dropped_by_constant_count": len(dropped_by_constant),
        "dropped_by_constant_per_signal": _resumen_por_signal(dropped_by_constant),
        "initial_per_signal": _resumen_por_signal(initial_columns),
    }
    return features, summary


def _limpiar_variables_existentes(existing_features: pd.DataFrame) -> pd.DataFrame:
    """Limpia, imputa y descarta constantes de las variables base/rolling."""
    existing = existing_features.select_dtypes(include=[np.number]).copy()
    if existing.empty:
        return existing
    existing = existing.replace([np.inf, -np.inf], np.nan)
    existing = existing.fillna(existing.median(numeric_only=True)).fillna(0)
    return existing.loc[:, existing.nunique() > 1]


def _matriz_correlacion_con_existentes(
    features: pd.DataFrame,
    candidates: list[str],
    existing_features: pd.DataFrame,
) -> pd.DataFrame:
    """Correlacion absoluta entre candidatas TSFEL y variables ya existentes."""
    candidate_matrix = features[candidates].reset_index(drop=True)
    existing_matrix = existing_features.reset_index(drop=True)
    rows = min(len(candidate_matrix), len(existing_matrix))
    if rows < 2:
        return pd.DataFrame(0.0, index=candidates, columns=existing_matrix.columns)

    cand_values = candidate_matrix.iloc[:rows].to_numpy(dtype=float)
    exist_values = existing_matrix.iloc[:rows].to_numpy(dtype=float)
    cand_centered = cand_values - cand_values.mean(axis=0, keepdims=True)
    exist_centered = exist_values - exist_values.mean(axis=0, keepdims=True)
    cand_norm = np.linalg.norm(cand_centered, axis=0, keepdims=True)
    exist_norm = np.linalg.norm(exist_centered, axis=0, keepdims=True)
    denom = cand_norm.T @ exist_norm

    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.abs((cand_centered.T @ exist_centered) / denom)
    corr = np.nan_to_num(corr, nan=0.0)
    return pd.DataFrame(corr, index=candidates, columns=existing_matrix.columns)


def seleccionar_por_mi_y_correlacion(
    features: pd.DataFrame,
    target: pd.Series,
    max_features: int,
    corr_threshold: float,
    min_mi: float = 0.0,
    candidate_multiplier: int = 5,
    existing_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], dict]:
    """Selecciona features TSFEL con greedy guiado por MI.

    Calcula MI para todas las features limpias. Después limita las candidatas
    a las mejores por MI antes de calcular correlación, para reducir RAM. Si se
    reciben variables base/rolling, se descarta cualquier TSFEL redundante con
    ellas antes de comprobar la correlación entre las propias TSFEL.
    """
    if features.empty:
        return pd.DataFrame(columns=["feature", "mutual_information"]), [], {}

    print(f"Features entering MI: {features.shape}")

    mi_scores = mutual_info_regression(
        features,
        target,
        random_state=config.train.random_state,
    )

    ranking = pd.DataFrame(
        {
            "feature": features.columns,
            "mutual_information": mi_scores,
        }
    ).sort_values("mutual_information", ascending=False, ignore_index=True)

    candidates_after_min_mi = ranking[ranking["mutual_information"] >= min_mi][
        "feature"
    ].tolist()
    dropped_by_min_mi = len(ranking) - len(candidates_after_min_mi)

    candidates = candidates_after_min_mi or ranking["feature"].tolist()
    max_candidates_for_corr = max_features * candidate_multiplier
    candidates = candidates[:max_candidates_for_corr]

    print(f"Candidates used for correlation: {len(candidates)}")

    corr_matrix = features[candidates].corr().abs()
    corr_with_existing = pd.DataFrame()
    if existing_features is not None and not existing_features.empty:
        cleaned_existing = _limpiar_variables_existentes(existing_features)
        if not cleaned_existing.empty:
            corr_with_existing = _matriz_correlacion_con_existentes(
                features, candidates, cleaned_existing
            )

    selected: list[str] = []
    dropped_by_corr: list[dict] = []
    dropped_by_existing_corr: list[dict] = []

    for feature in candidates:
        if len(selected) >= max_features:
            break

        if not corr_with_existing.empty:
            existing_corrs = corr_with_existing.loc[feature]
            max_existing_corr = float(existing_corrs.max())
            if max_existing_corr >= corr_threshold:
                dropped_by_existing_corr.append(
                    {
                        "feature": feature,
                        "max_corr": max_existing_corr,
                        "vs": str(existing_corrs.idxmax()),
                    }
                )
                continue

        if selected:
            corrs = corr_matrix.loc[feature, selected]
            max_corr_with_selected = float(corrs.max())
            if max_corr_with_selected >= corr_threshold:
                dropped_by_corr.append(
                    {
                        "feature": feature,
                        "max_corr": max_corr_with_selected,
                        "vs": str(corrs.idxmax()),
                    }
                )
                continue

        selected.append(feature)

    diagnostics = {
        "dropped_by_min_mi_count": int(dropped_by_min_mi),
        "dropped_by_corr_count": len(dropped_by_corr),
        "dropped_by_corr_examples": dropped_by_corr[:10],
        "dropped_by_existing_corr_count": len(dropped_by_existing_corr),
        "dropped_by_existing_corr_examples": dropped_by_existing_corr[:10],
    }

    return ranking, selected, diagnostics


def ejecutar_seleccion_tsfel() -> None:
    """Ejecuta la seleccion de variables TSFEL y guarda ranking y seleccion final.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 3 - TSFEL FEATURE SELECTION")
    config.paths.feature_selection_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Parametros: window_meters={config.tsfel.window_meters} | "
        f"step={config.tsfel.step} | max_features={config.tsfel.max_features} | "
        f"corr_threshold={config.tsfel.correlation_threshold} | "
        f"min_mi={config.tsfel.min_mutual_info} | "
        f"max_nan_ratio={config.tsfel.max_nan_ratio}"
    )

    if not BASE_DATASET_FILE.exists():
        print(f"Base dataset not found: {BASE_DATASET_FILE}")
        return

    schema_arrow = pq.ParquetFile(BASE_DATASET_FILE).schema_arrow
    schema_names = schema_arrow.names
    metadata_columns = [
        column for column in SPLIT_METADATA_COLUMNS if column in schema_names
    ]
    lap_metadata = pd.read_parquet(BASE_DATASET_FILE, columns=metadata_columns)
    # Restringimos la seleccion a vueltas de train y persistimos la asignacion
    # por LapUID para que fase 5 no pueda desplazar vueltas de train a
    # calibracion o test si fase 4 descarta vueltas cortas.
    train_lap_ids, calibration_lap_ids, test_lap_ids = dividir_vueltas_cronologicamente(
        lap_metadata
    )
    guardar_asignacion_vueltas(
        SPLIT_ASSIGNMENT_FILE,
        train_lap_ids,
        calibration_lap_ids,
        test_lap_ids,
    )
    selected_laps = seleccionar_laps_muestra(
        pd.Series(train_lap_ids, name="LapUID"),
        max_laps=config.tsfel.selection_max_laps,
    )

    excluded_columns = set(METADATA_COLUMNS) | set(COLUMNAS_CALIDAD_DATOS)
    excluded_columns.add(config.train.target_column)
    existing_feature_columns = [
        field.name
        for field in schema_arrow
        if field.name not in excluded_columns
        and (pa.types.is_integer(field.type) or pa.types.is_floating(field.type))
    ]

    required_columns = list(
        dict.fromkeys(
            [
                "LapUID",
                "SampleInLap",
                config.train.target_column,
                *config.tsfel.input_columns,
                *existing_feature_columns,
            ]
        )
    )
    if "quality_is_clean" in schema_names:
        required_columns.append("quality_is_clean")
    sample_data = pd.read_parquet(
        BASE_DATASET_FILE,
        columns=required_columns,
        filters=[("LapUID", "in", selected_laps.tolist())],
    )

    print(f"Sample rows: {len(sample_data):,}")
    print(f"Sample laps: {sample_data['LapUID'].nunique()}")

    tsfel_features, target, existing_features = construir_matriz_tsfel_con_contexto(
        sample_data,
        existing_feature_columns=existing_feature_columns,
    )
    if tsfel_features.empty:
        print("TSFEL extraction returned no data.")
        return
    print(f"TSFEL matrix rows: {len(tsfel_features):,}")
    print(f"Target rows: {len(target):,}")

    tsfel_features, clean_summary = limpiar_matriz_variables(tsfel_features)
    if tsfel_features.empty:
        print("No TSFEL features left after NaN/constant filtering.")
        return

    ranking, selected, selection_diagnostics = seleccionar_por_mi_y_correlacion(
        tsfel_features,
        target,
        max_features=config.tsfel.max_features,
        corr_threshold=config.tsfel.correlation_threshold,
        min_mi=config.tsfel.min_mutual_info,
        candidate_multiplier=5,
        existing_features=existing_features,
    )

    ranking.to_csv(RANKING_FILE, index=False)
    with open(SELECTED_FEATURES_FILE, "w", encoding="utf-8") as file:
        json.dump(selected, file, indent=2)

    candidates_count = int(
        len(ranking[ranking["mutual_information"] >= config.tsfel.min_mutual_info])
    )

    mi_values = ranking["mutual_information"]
    mi_distribution = {
        "min": float(mi_values.min()),
        "p25": float(mi_values.quantile(0.25)),
        "p50": float(mi_values.quantile(0.50)),
        "p75": float(mi_values.quantile(0.75)),
        "max": float(mi_values.max()),
    }

    if selected:
        selected_corr = tsfel_features[selected].corr().abs()
        upper_mask = np.triu(np.ones(selected_corr.shape, dtype=bool), k=1)
        upper = selected_corr.where(upper_mask).stack()
        pairs_above = {
            "0.70": int((upper > 0.70).sum()),
            "0.80": int((upper > 0.80).sum()),
            "0.90": int((upper > 0.90).sum()),
        }
        max_pair = upper.idxmax() if not upper.empty else None
        max_corr_among_selected = float(upper.max()) if not upper.empty else None
    else:
        pairs_above = {"0.70": 0, "0.80": 0, "0.90": 0}
        max_pair = None
        max_corr_among_selected = None

    body = {
        "sample_rows": int(len(sample_data)),
        "sample_laps": int(sample_data["LapUID"].nunique()),
        "clean_summary": clean_summary,
        "candidates_after_min_mi": candidates_count,
        "mi_distribution": mi_distribution,
        "selection_diagnostics": selection_diagnostics,
        "selected_features": int(len(selected)),
        "selected_per_signal": _resumen_por_signal(selected),
        "selected_pairs_above_corr": pairs_above,
        "selected_max_corr_pair": list(max_pair) if max_pair is not None else None,
        "selected_max_corr_value": max_corr_among_selected,
        "selected_feature_names": selected,
    }

    escribir_resumen(
        SUMMARY_FILE,
        phase="feature_selection",
        scopes=["signal", "tsfel"],
        body=body,
    )

    print(f"Saved ranking: {RANKING_FILE}")
    print(f"Saved selected features: {SELECTED_FEATURES_FILE}")
    print(f"Resumen guardado: {SUMMARY_FILE}")


if __name__ == "__main__":
    ejecutar_seleccion_tsfel()
