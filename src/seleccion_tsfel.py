"""Fase 3: selecciona variables TSFEL con filtros simples."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import tsfel
from sklearn.feature_selection import mutual_info_regression

from src import config
from src.pipeline_datos import extraer_variables_tsfel_por_vuelta
from src.utils_rutas import imprimir_fase


BASE_DATASET_FILE = config.INTERIM_DATA_DIR / "base_dataset.parquet"
RANKING_FILE = config.FEATURE_SELECTION_DIR / "tsfel_feature_ranking.csv"
SELECTED_FEATURES_FILE = config.FEATURE_SELECTION_DIR / "selected_tsfel_features.json"
SUMMARY_FILE = config.FEATURE_SELECTION_DIR / "feature_selection_summary.json"


def muestrear_vueltas(datos_base: pd.DataFrame, max_laps: int) -> pd.DataFrame:
    """Toma una muestra aleatoria controlada de vueltas para limitar el uso de RAM.

    Recibe:
        datos_base: DataFrame base sobre el que se hace el muestreo.
        max_laps: Numero maximo de vueltas que se quiere conservar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    identificadores_vuelta = datos_base["LapUID"].drop_duplicates()

    if len(identificadores_vuelta) <= max_laps:
        vueltas_seleccionadas = identificadores_vuelta
    else:
        vueltas_seleccionadas = identificadores_vuelta.sample(max_laps, random_state=config.RANDOM_STATE)

    return datos_base[datos_base["LapUID"].isin(vueltas_seleccionadas)].copy()


def construir_matriz_tsfel(datos_muestra: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extrae variables TSFEL vuelta a vuelta y devuelve matriz de variables y target.

    Recibe:
        datos_muestra: DataFrame muestreado para la seleccion de variables.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    configuracion_tsfel = tsfel.get_features_by_domain("statistical")

    bloques_variables: list[pd.DataFrame] = []
    bloques_objetivo: list[pd.Series] = []

    total_vueltas = datos_muestra["LapUID"].nunique()
    for indice, (identificador_vuelta, datos_vuelta) in enumerate(
        datos_muestra.groupby("LapUID", sort=False),
        start=1,
    ):
        datos_vuelta = datos_vuelta.sort_values("SampleInLap")

        try:
            variables_tsfel = extraer_variables_tsfel_por_vuelta(
                datos_vuelta,
                selected_features=None,
                feature_config=configuracion_tsfel,
            )
        except Exception as error:
            print(f"  Lap {identificador_vuelta} skipped in phase 3 (TSFEL error: {error})")
            continue

        if variables_tsfel.empty:
            continue

        objetivo_vuelta = datos_vuelta.loc[variables_tsfel.index, config.TARGET_COLUMN]
        mascara_valida = objetivo_vuelta.notna()

        variables_tsfel = variables_tsfel.loc[mascara_valida]
        objetivo_vuelta = objetivo_vuelta.loc[mascara_valida]

        if variables_tsfel.empty:
            continue

        bloques_variables.append(variables_tsfel)
        bloques_objetivo.append(objetivo_vuelta)

        if indice % 20 == 0 or indice == total_vueltas:
            print(f"  TSFEL laps processed: {indice}/{total_vueltas}")

    if not bloques_variables:
        return pd.DataFrame(), pd.Series(dtype=float)

    matriz_variables = pd.concat(bloques_variables, axis=0)
    serie_objetivo = pd.concat(bloques_objetivo, axis=0)
    return matriz_variables, serie_objetivo


def limpiar_matriz_variables(features: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Elimina columnas con demasiados NaN o constantes y rellena los NaN restantes.

    Recibe:
        features: Matriz de variables sobre la que se aplican filtros o rankings.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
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


def filtrar_por_correlacion(features: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list[str]]:
    """Elimina una variable de cada par con correlacion alta.

    Recibe:
        features: Matriz de variables sobre la que se aplican filtros o rankings.
        threshold: Umbral numerico que se usa en el filtrado.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if features.empty:
        return features, []

    corr_matrix = features.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    columns_to_drop = [col for col in upper.columns if (upper[col] > threshold).any()]
    filtered = features.drop(columns=columns_to_drop)

    return filtered, columns_to_drop


def clasificar_y_seleccionar_variables(features: pd.DataFrame, target: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Ordena variables con MI y correlacion con el target y selecciona el mejor subconjunto.

    Recibe:
        features: Matriz de variables sobre la que se aplican filtros o rankings.
        target: Serie objetivo asociada a la matriz de variables.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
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


def ejecutar_seleccion_tsfel() -> None:
    """Ejecuta la seleccion de variables TSFEL y guarda ranking y seleccion final.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 3 - TSFEL FEATURE SELECTION")

    if not BASE_DATASET_FILE.exists():
        print(f"Base dataset not found: {BASE_DATASET_FILE}")
        return

    base_data = pd.read_parquet(BASE_DATASET_FILE)
    sample_data = muestrear_vueltas(base_data, config.TSFEL_SELECTION_MAX_LAPS)

    print(f"Sample rows: {len(sample_data):,}")
    print(f"Sample laps: {sample_data['LapUID'].nunique()}")

    tsfel_features, target = construir_matriz_tsfel(sample_data)
    if tsfel_features.empty:
        print("TSFEL extraction returned no data.")
        return

    tsfel_features, clean_summary = limpiar_matriz_variables(tsfel_features)
    if tsfel_features.empty:
        print("No TSFEL features left after NaN/constant filtering.")
        return

    tsfel_features, dropped_by_corr = filtrar_por_correlacion(
        tsfel_features,
        threshold=config.TSFEL_CORRELATION_THRESHOLD,
    )
    if tsfel_features.empty:
        print("No TSFEL features left after correlation filtering.")
        return

    ranking, selected = clasificar_y_seleccionar_variables(tsfel_features, target.loc[tsfel_features.index])

    ranking.to_csv(RANKING_FILE, index=False)
    with open(SELECTED_FEATURES_FILE, "w", encoding="utf-8") as file:
        json.dump(selected, file, indent=2)

    summary = {
        "sample_rows": int(len(sample_data)),
        "muestrear_vueltas": int(sample_data["LapUID"].nunique()),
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
    ejecutar_seleccion_tsfel()
