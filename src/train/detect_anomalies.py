"""Fase 7: deteccion de anomalias con residuales de prediccion."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import config
from src.data.parquet_io import EscritorParquetPorBloques
from src.data.quality import COLUMNAS_CALIDAD_DATOS
from src.train.artifact_paths import (
    ANOMALY_SCORES_FILE,
    DRIVER_SUMMARY_FILE,
    FINAL_DATASET_FILE,
    GP_SUMMARY_FILE,
    LAP_SUMMARY_FILE,
    SUMMARY_FILE,
    THRESHOLDS_FILE,
    TOP_SAMPLES_FILE,
)
from src.train.models import predecir_features_modelo
from src.train.preprocessing import normalizar_tabla, reconstruir_matriz_features
from src.utils import asegurar_directorios

ANOMALY_SCORE_BATCH_ROWS = config.anomaly.score_batch_rows
ANOMALY_SCORE_WRITE_ROWS = config.anomaly.score_write_rows
SCORED_SPLIT_NAME = "scored"
SEVERITY_RANK = {"normal": 0, "warning": 1, "high": 2}
RANK_SEVERITY = {rank: severity for severity, rank in SEVERITY_RANK.items()}
PUNTUACION_METADATA_COLUMNS = [
    "Year",
    "GP",
    "Driver",
    "LapUID",
    "LapNumber",
    "SampleInLap",
]
ANOMALY_RESULT_DTYPES = {
    "Year": "Int16",
    "GP": "string",
    "Driver": "string",
    "LapUID": "string",
    "LapNumber": "Int16",
    "SampleInLap": "Int16",
    "RowIndex": "Int64",
    "split": "string",
    "y_true": "float32",
    "y_hat": "float64",
    "prediction_error": "float64",
    "absolute_error": "float64",
    "residual": "float64",
    "anomaly_score": "float64",
    "threshold": "float64",
    "visual_warning_threshold": "float64",
    "is_anomaly": "boolean",
    "severity": "string",
}
ANOMALY_RESULT_DTYPES.update({column: "Int8" for column in COLUMNAS_CALIDAD_DATOS})


def _guardar_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


class _ResumenPuntuacionAnomalias:
    """Contadores ligeros calculados durante la puntuacion incremental.

    Los agregados por vuelta/piloto/GP se generan con `agregar_resumenes_desde_parquet`
    leyendo el parquet final, no en linea.
    """

    def __init__(self) -> None:
        self.total_samples = 0
        self.total_anomalies = 0
        self.scored_years: set[int] = set()

    def actualizar(self, scores: pd.DataFrame) -> None:
        if scores.empty:
            return
        self.total_samples += len(scores)
        self.total_anomalies += int(scores["is_anomaly"].sum())
        if "Year" in scores.columns:
            self.scored_years.update(
                int(year) for year in scores["Year"].dropna().unique()
            )


SUMMARY_COLUMNS = [
    "LapUID",
    "Year",
    "GP",
    "Driver",
    "LapNumber",
    "SampleInLap",
    "anomaly_score",
    "is_anomaly",
    "severity",
]


def agregar_resumenes_desde_parquet(
    scores_file: Path,
    top_file: Path,
    lap_file: Path,
    driver_file: Path,
    gp_file: Path,
    top_n: int,
) -> tuple[int, int, list[int]]:
    """Lee anomaly_scores.parquet y genera top + agregados por vuelta/piloto/GP.

    Devuelve (total_samples, total_anomalies, scored_years) para que el caller
    los persista en thresholds.json sin volver a tocar el parquet.
    """
    scores = pd.read_parquet(scores_file, columns=SUMMARY_COLUMNS)

    total_samples = int(len(scores))
    total_anomalies = int(scores["is_anomaly"].sum())
    scored_years = sorted(int(year) for year in scores["Year"].dropna().unique())
    report_scores = filtrar_muestras_reportables(scores)

    top = report_scores.sort_values("anomaly_score", ascending=False).head(top_n)
    top.to_parquet(top_file, index=False)

    lap_summary = _agregar_por_vuelta(report_scores)
    lap_summary.to_parquet(lap_file, index=False)

    driver_summary = _agregar_simple(
        report_scores, ["Driver", "Year"], "mean_anomaly_score"
    )
    driver_summary.to_parquet(driver_file, index=False)

    gp_summary = _agregar_simple(report_scores, ["Year", "GP"], "mean_anomaly_score")
    gp_summary.to_parquet(gp_file, index=False)

    return total_samples, total_anomalies, scored_years


def filtrar_muestras_reportables(scores: pd.DataFrame) -> pd.DataFrame:
    """Excluye borde inicial de vuelta solo para rankings e inspeccion visual."""
    min_sample = int(config.anomaly.report_min_sample_in_lap)
    if min_sample <= 0 or "SampleInLap" not in scores.columns:
        return scores

    return scores.loc[scores["SampleInLap"].astype("Int64") >= min_sample].copy()


def _agregar_por_vuelta(scores: pd.DataFrame) -> pd.DataFrame:
    """Agrega por LapUID con max_severity y top_sample_in_lap."""
    keys = ["LapUID", "Year", "GP", "Driver", "LapNumber"]
    base = (
        scores.groupby(keys, dropna=False)
        .agg(
            max_anomaly_score=("anomaly_score", "max"),
            anomaly_count=("is_anomaly", "sum"),
            sample_count=("anomaly_score", "size"),
            mean_anomaly_score=("anomaly_score", "mean"),
        )
        .reset_index()
    )
    base["anomaly_rate"] = base["anomaly_count"] / base["sample_count"]

    top_idx = scores.groupby(keys, dropna=False)["anomaly_score"].idxmax()
    top_rows = scores.loc[top_idx, keys + ["SampleInLap"]].rename(
        columns={"SampleInLap": "top_sample_in_lap"}
    )

    severity_rank = scores.assign(_rank=scores["severity"].map(SEVERITY_RANK).fillna(0))
    max_severity = (
        severity_rank.groupby(keys, dropna=False)["_rank"].max().reset_index()
    )
    max_severity["max_severity"] = (
        max_severity["_rank"].fillna(0).astype(int).map(RANK_SEVERITY)
    )
    max_severity = max_severity.drop(columns=["_rank"])

    summary = base.merge(top_rows, on=keys, how="left").merge(
        max_severity, on=keys, how="left"
    )
    return summary.sort_values("max_anomaly_score", ascending=False).reset_index(
        drop=True
    )


def _agregar_simple(
    scores: pd.DataFrame,
    keys: list[str],
    sort_column: str,
) -> pd.DataFrame:
    """Agregacion plana por piloto o GP (sin severidad)."""
    summary = (
        scores.groupby(keys, dropna=False)
        .agg(
            max_anomaly_score=("anomaly_score", "max"),
            anomaly_count=("is_anomaly", "sum"),
            sample_count=("anomaly_score", "size"),
            mean_anomaly_score=("anomaly_score", "mean"),
        )
        .reset_index()
    )
    summary["anomaly_rate"] = summary["anomaly_count"] / summary["sample_count"]
    return summary.sort_values(sort_column, ascending=False).reset_index(drop=True)


def iterar_tablas_puntuacion_completa(
    columns: list[str],
    batch_size: int = ANOMALY_SCORE_BATCH_ROWS,
):
    """Lee el dataset final por lotes sin aplicar el filtro de TRAIN_YEARS."""
    parquet = pq.ParquetFile(FINAL_DATASET_FILE)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        data = normalizar_tabla(batch.to_pandas())
        if not data.empty:
            yield data


def construir_columnas_puntuacion_con_contrato(contrato: dict) -> list[str]:
    """Columnas necesarias para reconstruir features y calcular residuales."""
    columns = list(contrato["training_columns"])
    columns.append(contrato["target_column"])
    columns.extend(PUNTUACION_METADATA_COLUMNS)
    try:
        schema_columns = set(pq.ParquetFile(FINAL_DATASET_FILE).schema.names)
    except Exception:
        schema_columns = set()
    columns.extend(
        column for column in COLUMNAS_CALIDAD_DATOS if column in schema_columns
    )
    return list(dict.fromkeys(columns))


def construir_info_puntuacion(data: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla de metadatos para resultados de puntuacion."""
    info = pd.DataFrame(index=data.index)

    for col in PUNTUACION_METADATA_COLUMNS:
        if col in data.columns:
            info[col] = data[col]
        else:
            info[col] = np.nan

    # Las flags de calidad viajan como metadatos al parquet de scores, pero
    # nunca entran en reconstruir_matriz_features.
    for col in COLUMNAS_CALIDAD_DATOS:
        if col in data.columns:
            info[col] = data[col]

    info["RowIndex"] = data.index
    return info.reset_index(drop=True)


def construir_entradas_puntuacion_con_contrato(
    score_data: pd.DataFrame,
    contrato: dict,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Como construir_entradas_puntuacion pero usando el contrato persistido.

    Reutiliza reconstruir_matriz_features para garantizar que el OHE de scoring
    coincide exactamente con el de train (categorias congeladas, columnas
    reindexadas).
    """
    target_col = contrato["target_column"]
    y_score = score_data[target_col].astype("float32").reset_index(drop=True)
    score_features = reconstruir_matriz_features(score_data, contrato)
    score_info = construir_info_puntuacion(score_data)
    return score_features, y_score, score_info


def normalizar_schema_resultados_puntuacion(results: pd.DataFrame) -> pd.DataFrame:
    """Fija dtypes de salida para que todos los lotes Parquet compartan schema."""
    normalized = results.copy()
    for column, dtype in ANOMALY_RESULT_DTYPES.items():
        if column in normalized.columns:
            normalized[column] = normalized[column].astype(dtype)
    return normalized


def construir_resultados_puntuacion(
    score_info: pd.DataFrame,
    y_score: pd.Series,
    y_hat_score: np.ndarray,
    threshold: float,
    visual_warning_threshold: float | None = None,
) -> pd.DataFrame:
    """Une metadatos, prediccion y score de anomalia para un lote."""
    if visual_warning_threshold is None:
        visual_warning_threshold = threshold

    prediction_error = y_hat_score - y_score.to_numpy()
    absolute_error = np.abs(prediction_error)
    results = score_info.copy()
    results["split"] = SCORED_SPLIT_NAME
    results["y_true"] = y_score.to_numpy()
    results["y_hat"] = y_hat_score
    # El signo conserva la direccion del fallo: positivo significa que el modelo esperaba mas distancia.
    results["prediction_error"] = prediction_error
    results["absolute_error"] = absolute_error
    results["residual"] = absolute_error
    results["anomaly_score"] = absolute_error
    results["threshold"] = float(threshold)
    results["visual_warning_threshold"] = float(visual_warning_threshold)
    results["is_anomaly"] = results["anomaly_score"] > threshold
    results["severity"] = clasificar_severidad(
        results["anomaly_score"].to_numpy(),
        visual_warning_threshold=float(visual_warning_threshold),
        threshold=float(threshold),
    )
    return normalizar_schema_resultados_puntuacion(ordenar_temporalmente(results))


def clasificar_severidad(
    score: np.ndarray,
    visual_warning_threshold: float,
    threshold: float,
) -> np.ndarray:
    """Mapea scores a normal/warning/high segun los cuantiles: warning > visual_warning_threshold, high > threshold."""
    score_values = np.asarray(score, dtype=float)
    severity = np.full(score_values.shape, "normal", dtype=object)
    severity[score_values > visual_warning_threshold] = "warning"
    severity[score_values > threshold] = "high"
    return severity


def calcular_umbrales(train_scores: np.ndarray) -> tuple[float, float]:
    """Calcula umbral visual y umbral de anomalia sobre scores de train."""
    if train_scores.size == 0:
        raise ValueError("Cannot compute thresholds with empty train score array.")

    warning_quantile = float(config.anomaly.warning_quantile)
    if warning_quantile <= 0 or warning_quantile >= 1:
        print("Invalid ANOMALY_WARNING_QUANTILE, falling back to 0.95.")
        warning_quantile = 0.95

    visual_warning_threshold = float(np.quantile(train_scores, warning_quantile))
    threshold = calcular_umbral(train_scores)
    return visual_warning_threshold, threshold


def calcular_umbral(train_scores: np.ndarray) -> float:
    """El cuantil umbral se calcula solo sobre train para no contaminarlo con el sesgo de test."""
    if train_scores.size == 0:
        raise ValueError("Cannot compute threshold with empty train score array.")

    if config.anomaly.threshold_method != "quantile":
        print("Unsupported threshold method. Falling back to quantile.")

    quantile = float(config.anomaly.threshold_quantile)
    if quantile <= 0 or quantile >= 1:
        print("Invalid ANOMALY_THRESHOLD_QUANTILE, falling back to 0.99.")
        quantile = 0.99

    return float(np.quantile(train_scores, quantile))


def ordenar_temporalmente(data: pd.DataFrame) -> pd.DataFrame:
    """Ordena por las claves temporales configuradas si estan presentes.

    Recibe:
        data: DataFrame con los datos que se quieren procesar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    sort_columns = [
        col for col in config.anomaly.time_sort_columns if col in data.columns
    ]
    if not sort_columns:
        return data.sort_index(kind="mergesort").reset_index(drop=True)
    return data.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)


def puntuar_dataset_completo(
    model_name: str,
    model: Any,
    contrato: dict,
    threshold: float,
    visual_warning_threshold: float | None = None,
) -> _ResumenPuntuacionAnomalias:
    """Puntua todo el dataset (train + test) por lotes para que el dashboard
    pueda filtrar por split sin recarga."""
    if visual_warning_threshold is None:
        visual_warning_threshold = threshold

    scaler_path = config.paths.models_dir / "linear_scaler.joblib"
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None

    writer = EscritorParquetPorBloques(
        ANOMALY_SCORES_FILE, target_rows=ANOMALY_SCORE_WRITE_ROWS
    )
    summary = _ResumenPuntuacionAnomalias()
    scoring_columns = construir_columnas_puntuacion_con_contrato(contrato)

    try:
        for score_data in iterar_tablas_puntuacion_completa(scoring_columns):
            x_score, y_score, score_info = construir_entradas_puntuacion_con_contrato(
                score_data, contrato
            )
            y_hat_score = predecir_features_modelo(model, x_score, scaler=scaler)
            score_results = construir_resultados_puntuacion(
                score_info,
                y_score,
                y_hat_score,
                threshold=threshold,
                visual_warning_threshold=visual_warning_threshold,
            )

            summary.actualizar(score_results)
            writer.escribir(score_results)

            del score_data, x_score, y_score, score_info, y_hat_score, score_results
            gc.collect()

        writer.finalizar()
    except Exception:
        writer.descartar()
        raise

    total, anomalies, years = agregar_resumenes_desde_parquet(
        scores_file=ANOMALY_SCORES_FILE,
        top_file=TOP_SAMPLES_FILE,
        lap_file=LAP_SUMMARY_FILE,
        driver_file=DRIVER_SUMMARY_FILE,
        gp_file=GP_SUMMARY_FILE,
        top_n=config.anomaly.top_n,
    )
    # Sobreescribimos con los valores autoritativos del parquet final por si la
    # contabilidad incremental se desincronizo (ej. lotes vacios filtrados).
    summary.total_samples = total
    summary.total_anomalies = anomalies
    summary.scored_years = set(years)
    return summary
