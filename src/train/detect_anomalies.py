"""Fase 7: deteccion de anomalias con residuales y eventos de drift con ADWIN."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import config
from src.train.models import predecir_features_modelo
from src.train.preprocessing import CATEGORICAL_COLUMNS, normalizar_tabla
from src.utils import asegurar_directorios

try:
    from river import drift as river_drift
except Exception as error:  # pragma: no cover - depends on local env.
    river_drift = None
    RIVER_IMPORT_ERROR = str(error)
else:
    RIVER_IMPORT_ERROR = ""


FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"

ANOMALY_SCORES_FILE = config.paths.anomaly_dir / "anomaly_scores.parquet"
DRIFT_EVENTS_FILE = config.paths.anomaly_dir / "drift_events.json"
THRESHOLDS_FILE = config.paths.anomaly_dir / "thresholds.json"
SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_summary.json"

TOP_SAMPLES_FILE = config.paths.anomaly_dir / "top_anomalous_samples.parquet"
LAP_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_lap.parquet"
DRIVER_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_driver.parquet"
GP_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_gp.parquet"
ANOMALY_SCORE_BATCH_ROWS = config.anomaly.score_batch_rows
ANOMALY_SCORE_WRITE_ROWS = config.anomaly.score_write_rows
SCORED_SPLIT_NAME = "scored"
SEVERITY_RANK = {"normal": 0, "warning": 1, "high": 2}
RANK_SEVERITY = {rank: severity for severity, rank in SEVERITY_RANK.items()}


def _a_valor_json(value: Any) -> Any:
    """Convierte escalares de numpy y pandas a valores compatibles con JSON.

    Recibe:
        value: Valor que se quiere convertir a un formato JSON seguro.

    Devuelve:
        El valor calculado por la funcion.
    """
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        if np.isnan(number):
            return None
        return number
    if pd.isna(value):
        return None
    return value


def _guardar_json(path: Path, payload: Any) -> None:
    """Escribe un JSON con una indentacion legible.

    Recibe:
        path: Ruta del fichero que se quiere escribir o leer.
        payload: Contenido que se quiere guardar en formato JSON.

    Devuelve:
        No devuelve ningun valor.
    """
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


class _EscritorParquetIncremental:
    """Escribe resultados parquet sin retener todas las puntuaciones en memoria."""

    def __init__(self, output_file: Path, target_rows: int = ANOMALY_SCORE_WRITE_ROWS):
        """Prepara un escritor incremental con un fichero temporal asociado."""
        self.output_file = output_file
        self.temp_file = output_file.with_name(
            f"{output_file.stem}.tmp{output_file.suffix}"
        )
        self.target_rows = target_rows
        self.pending_chunks: list[pd.DataFrame] = []
        self.pending_rows = 0
        self.rows_written = 0
        self.writer: pq.ParquetWriter | None = None

    def _volcar_pendiente(self) -> None:
        """Escribe los chunks pendientes cuando alcanzan el tamano objetivo."""
        if not self.pending_chunks:
            return

        asegurar_directorios([self.output_file.parent])
        chunk = pd.concat(self.pending_chunks, ignore_index=True)
        table = pa.Table.from_pandas(chunk, preserve_index=False)

        if self.writer is None:
            if self.temp_file.exists():
                self.temp_file.unlink()
            self.writer = pq.ParquetWriter(self.temp_file, table.schema)

        self.writer.write_table(table)
        self.rows_written += len(chunk)
        self.pending_chunks = []
        self.pending_rows = 0

    def escribir(self, data: pd.DataFrame) -> None:
        """Anade un bloque de resultados al buffer de escritura."""
        if data.empty:
            return

        self.pending_chunks.append(data)
        self.pending_rows += len(data)
        if self.pending_rows >= self.target_rows:
            self._volcar_pendiente()

    def finalizar(self) -> int:
        """Cierra el parquet y devuelve el numero de filas escritas."""
        self._volcar_pendiente()

        if self.writer is None:
            if self.temp_file.exists():
                self.temp_file.unlink()
            if self.output_file.exists():
                self.output_file.unlink()
            return 0

        self.writer.close()
        self.writer = None
        self.temp_file.replace(self.output_file)
        return self.rows_written

    def descartar(self) -> None:
        """Elimina el fichero temporal si falla la puntuacion incremental."""
        self.pending_chunks = []
        self.pending_rows = 0

        if self.writer is not None:
            self.writer.close()
            self.writer = None

        if self.temp_file.exists():
            self.temp_file.unlink()


class _ResumenPuntuacionAnomalias:
    """Acumula resumenes por lote sin cargar todo anomaly_scores.parquet."""

    def __init__(self) -> None:
        """Inicializa los acumuladores de muestras, vueltas, pilotos y GP."""
        self.total_samples = 0
        self.total_anomalies = 0
        self.scored_years: set[int] = set()
        self.top_samples = pd.DataFrame()
        self.lap_partials: list[pd.DataFrame] = []
        self.driver_partials: list[pd.DataFrame] = []
        self.gp_partials: list[pd.DataFrame] = []

    def actualizar(self, scores: pd.DataFrame) -> None:
        """Incorpora un bloque de puntuaciones a los acumuladores."""
        if scores.empty:
            return

        self.total_samples += len(scores)
        self.total_anomalies += int(scores["is_anomaly"].sum())
        if "Year" in scores.columns:
            self.scored_years.update(
                int(year) for year in scores["Year"].dropna().unique()
            )

        top_samples = scores.sort_values("anomaly_score", ascending=False).head(
            config.anomaly.top_n
        )
        self.top_samples = (
            pd.concat([self.top_samples, top_samples], ignore_index=True)
            .sort_values("anomaly_score", ascending=False)
            .head(config.anomaly.top_n)
        )

        self._acumular_grupo(
            scores,
            ["LapUID", "Year", "GP", "Driver", "LapNumber"],
            self.lap_partials,
        )
        self._acumular_grupo(scores, ["Driver", "Year"], self.driver_partials)
        self._acumular_grupo(scores, ["Year", "GP"], self.gp_partials)

    def _acumular_grupo(
        self,
        scores: pd.DataFrame,
        columns: list[str],
        partials: list[pd.DataFrame],
    ) -> None:
        """Agrega un bloque para una granularidad concreta."""
        group_columns = [column for column in columns if column in scores.columns]
        if not group_columns:
            return

        partial = (
            scores.groupby(group_columns, dropna=False)
            .agg(
                score_sum=("anomaly_score", "sum"),
                max_anomaly_score=("anomaly_score", "max"),
                anomaly_count=("is_anomaly", "sum"),
                sample_count=("anomaly_score", "size"),
            )
            .reset_index()
        )

        if "LapUID" in group_columns and {"SampleInLap", "severity"} <= set(
            scores.columns
        ):
            ranked_scores = scores.assign(
                severity_rank=scores["severity"].map(SEVERITY_RANK).fillna(0)
            )
            top_rows = ranked_scores.loc[
                ranked_scores.groupby(group_columns, dropna=False)[
                    "anomaly_score"
                ].idxmax()
            ][group_columns + ["SampleInLap"]].rename(
                columns={"SampleInLap": "top_sample_in_lap"}
            )
            max_severity = (
                ranked_scores.groupby(group_columns, dropna=False)["severity_rank"]
                .max()
                .reset_index()
            )
            partial = partial.merge(top_rows, on=group_columns, how="left").merge(
                max_severity, on=group_columns, how="left"
            )

        partials.append(partial)

    def _combinar_grupos(
        self,
        partials: list[pd.DataFrame],
        columns: list[str],
        sort_column: str,
    ) -> pd.DataFrame:
        """Une los agregados parciales y calcula medias finales."""
        if not partials:
            return pd.DataFrame()

        combined = pd.concat(partials, ignore_index=True)
        group_columns = [column for column in columns if column in combined.columns]
        summary = (
            combined.groupby(group_columns, dropna=False)
            .agg(
                score_sum=("score_sum", "sum"),
                max_anomaly_score=("max_anomaly_score", "max"),
                anomaly_count=("anomaly_count", "sum"),
                sample_count=("sample_count", "sum"),
            )
            .reset_index()
        )

        if {"top_sample_in_lap", "severity_rank"} <= set(combined.columns):
            top_rows = combined.loc[
                combined.groupby(group_columns, dropna=False)[
                    "max_anomaly_score"
                ].idxmax()
            ][group_columns + ["top_sample_in_lap"]]
            max_severity = (
                combined.groupby(group_columns, dropna=False)["severity_rank"]
                .max()
                .reset_index()
            )
            max_severity["max_severity"] = (
                max_severity["severity_rank"].fillna(0).astype(int).map(RANK_SEVERITY)
            )
            summary = summary.merge(top_rows, on=group_columns, how="left").merge(
                max_severity[group_columns + ["max_severity"]],
                on=group_columns,
                how="left",
            )

        summary["mean_anomaly_score"] = summary["score_sum"] / summary["sample_count"]
        summary = summary.drop(columns=["score_sum"])
        summary["anomaly_rate"] = summary["anomaly_count"] / summary["sample_count"]
        return summary.sort_values(sort_column, ascending=False).reset_index(drop=True)

    def guardar_resumenes(self) -> None:
        """Persiste top samples y agregados por vuelta, piloto y GP."""
        self.top_samples.to_parquet(TOP_SAMPLES_FILE, index=False)

        lap_summary = self._combinar_grupos(
            self.lap_partials,
            ["LapUID", "Year", "GP", "Driver", "LapNumber"],
            "max_anomaly_score",
        )
        lap_summary.to_parquet(LAP_SUMMARY_FILE, index=False)

        driver_summary = self._combinar_grupos(
            self.driver_partials,
            ["Driver", "Year"],
            "mean_anomaly_score",
        )
        driver_summary.to_parquet(DRIVER_SUMMARY_FILE, index=False)

        gp_summary = self._combinar_grupos(
            self.gp_partials,
            ["Year", "GP"],
            "mean_anomaly_score",
        )
        gp_summary.to_parquet(GP_SUMMARY_FILE, index=False)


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


def construir_info_puntuacion(data: pd.DataFrame) -> pd.DataFrame:
    """Construye la tabla de metadatos para resultados de puntuacion."""
    metadata_cols = ["Year", "GP", "Driver", "LapUID", "LapNumber", "SampleInLap"]
    info = pd.DataFrame(index=data.index)

    for col in metadata_cols:
        if col in data.columns:
            info[col] = data[col]
        else:
            info[col] = np.nan

    info["RowIndex"] = data.index
    return info.reset_index(drop=True)


def construir_entradas_puntuacion(
    score_data: pd.DataFrame,
    reference_columns: pd.Index,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Prepara un lote de datos para puntuarlo con las columnas entrenadas."""
    drop_columns = ["LapUID", config.train.target_column]
    score_features = score_data.drop(
        columns=[col for col in drop_columns if col in score_data.columns]
    )
    y_score = (
        score_data[config.train.target_column].astype("float32").reset_index(drop=True)
    )

    use_categorical = [
        col for col in CATEGORICAL_COLUMNS if col in score_features.columns
    ]
    for column_name in use_categorical:
        score_features[column_name] = (
            score_features[column_name].astype("string").fillna("Unknown")
        )

    score_features = pd.get_dummies(
        score_features, columns=use_categorical, drop_first=False, dtype=np.int8
    )
    score_features = score_features.reindex(columns=reference_columns, fill_value=0)
    score_info = construir_info_puntuacion(score_data)
    return score_features, y_score, score_info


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
    return ordenar_temporalmente(results)


def clasificar_severidad(
    score: np.ndarray,
    visual_warning_threshold: float,
    threshold: float,
) -> np.ndarray:
    """Clasifica scores en categorias visuales derivadas de umbrales."""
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
    """Calcula el umbral de anomalias con la regla configurada.

    Recibe:
        train_scores: Array de puntuaciones o residuos del entrenamiento.

    Devuelve:
        Un valor numerico con el resultado.
    """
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


def construir_detectores_drift() -> dict[str, Any]:
    """Construye los detectores de drift configurados.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Un diccionario con los datos generados.
    """
    detector_builders: list[tuple[bool, str, Any]] = []
    detector_builders.append(
        (
            config.anomaly.use_adwin,
            "ADWIN",
            lambda: river_drift.ADWIN(
                delta=config.anomaly.adwin_delta, clock=config.anomaly.adwin_clock
            ),
        )
    )
    detector_builders.append(
        (
            config.anomaly.use_kswin,
            "KSWIN",
            lambda: river_drift.KSWIN(
                alpha=config.anomaly.kswin_alpha,
                window_size=config.anomaly.kswin_window_size,
                stat_size=config.anomaly.kswin_stat_size,
            ),
        )
    )
    detector_builders.append(
        (
            config.anomaly.use_pagehinkley,
            "PageHinkley",
            lambda: river_drift.PageHinkley(
                min_instances=config.anomaly.pagehinkley_min_instances,
                delta=config.anomaly.pagehinkley_delta,
                threshold=config.anomaly.pagehinkley_threshold,
            ),
        )
    )

    if any(enabled for enabled, _, _ in detector_builders) and river_drift is None:
        print(f"River is not available; drift detectors disabled: {RIVER_IMPORT_ERROR}")
        return {}

    detectors: dict[str, Any] = {}
    for enabled, detector_name, builder in detector_builders:
        if not enabled:
            continue
        try:
            detectors[detector_name] = builder()
        except Exception as error:
            print(f"Could not initialize {detector_name}: {error}")

    return detectors


def detectar_eventos_drift(test_scores: pd.DataFrame) -> list[dict[str, Any]]:
    """Ejecuta los detectores de drift sobre la secuencia ordenada de scores en test.

    Recibe:
        test_scores: DataFrame con puntuaciones de anomalia en test.

    Devuelve:
        Una lista con los elementos resultantes.
    """
    detectors = construir_detectores_drift()
    if not detectors:
        return []

    events: list[dict[str, Any]] = []
    failed_detectors: set[str] = set()
    actualizar_eventos_drift(test_scores, detectors, events, failed_detectors, 0)
    return events


def actualizar_eventos_drift(
    test_scores: pd.DataFrame,
    detectors: dict[str, Any],
    events: list[dict[str, Any]],
    failed_detectors: set[str],
    start_index: int,
) -> int:
    """Actualiza detectores de drift con un bloque de puntuaciones ordenadas."""
    for stream_index, row in test_scores.iterrows():
        global_stream_index = start_index + int(stream_index)
        score = float(row["anomaly_score"])

        for detector_name, detector in detectors.items():
            if detector_name in failed_detectors:
                continue

            try:
                detector.update(score)
            except Exception as error:
                print(f"Detector {detector_name} failed during update: {error}")
                failed_detectors.add(detector_name)
                continue

            if getattr(detector, "drift_detected", False):
                event = {
                    "detector": detector_name,
                    "stream_index": global_stream_index,
                    "RowIndex": _a_valor_json(row.get("RowIndex")),
                    "Year": _a_valor_json(row.get("Year")),
                    "GP": _a_valor_json(row.get("GP")),
                    "Driver": _a_valor_json(row.get("Driver")),
                    "LapUID": _a_valor_json(row.get("LapUID")),
                    "SampleInLap": _a_valor_json(row.get("SampleInLap")),
                    "anomaly_score": _a_valor_json(row.get("anomaly_score")),
                }
                events.append(event)

    return start_index + len(test_scores)


def puntuar_dataset_completo(
    model_name: str,
    model: Any,
    reference_columns: pd.Index,
    training_columns: list[str],
    threshold: float,
    visual_warning_threshold: float | None = None,
) -> tuple[_ResumenPuntuacionAnomalias, list[dict[str, Any]]]:
    """Puntua todas las filas del dataset final por lotes y escribe el parquet."""
    if visual_warning_threshold is None:
        visual_warning_threshold = threshold

    writer = _EscritorParquetIncremental(ANOMALY_SCORES_FILE)
    summary = _ResumenPuntuacionAnomalias()
    detectors = construir_detectores_drift()
    drift_events: list[dict[str, Any]] = []
    failed_detectors: set[str] = set()
    stream_index = 0

    try:
        for score_data in iterar_tablas_puntuacion_completa(training_columns):
            x_score, y_score, score_info = construir_entradas_puntuacion(
                score_data, reference_columns
            )
            y_hat_score = predecir_features_modelo(model, x_score)
            score_results = construir_resultados_puntuacion(
                score_info,
                y_score,
                y_hat_score,
                threshold=threshold,
                visual_warning_threshold=visual_warning_threshold,
            )

            if detectors:
                stream_index = actualizar_eventos_drift(
                    score_results,
                    detectors,
                    drift_events,
                    failed_detectors,
                    stream_index,
                )

            summary.actualizar(score_results)
            writer.escribir(score_results)

            del score_data, x_score, y_score, score_info, y_hat_score, score_results
            gc.collect()

        writer.finalizar()
    except Exception:
        writer.descartar()
        raise

    summary.guardar_resumenes()
    return summary, drift_events
