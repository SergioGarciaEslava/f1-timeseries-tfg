"""Fase 7: deteccion de anomalias con residuales y eventos de drift con ADWIN."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from src import config
from src.train_baseline import (
    CATEGORICAL_COLUMNS,
    TEST_MAX_ROWS,
    TRAIN_MAX_ROWS,
    TRAIN_YEARS,
    obtener_filtros_dataset,
    obtener_columnas_entrenamiento,
    cargar_tabla_division,
    cargar_metadatos_division,
    muestrear_vueltas_por_ano,
)
from src.utils import asegurar_directorios, imprimir_fase

try:
    from river import drift as river_drift
except Exception as error:  # pragma: no cover - depends on local env.
    river_drift = None
    RIVER_IMPORT_ERROR = str(error)
else:
    RIVER_IMPORT_ERROR = ""


FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
SPLIT_INFO_FILE = config.ARTIFACTS_DIR / "train_test_laps.json"
MODEL_RESULTS_FILE = config.ARTIFACTS_DIR / "model_results.csv"

ANOMALY_SCORES_FILE = config.ANOMALY_DIR / "anomaly_scores.parquet"
DRIFT_EVENTS_FILE = config.ANOMALY_DIR / "drift_events.json"
THRESHOLDS_FILE = config.ANOMALY_DIR / "thresholds.json"
SUMMARY_FILE = config.ANOMALY_DIR / "anomaly_summary.json"

TOP_SAMPLES_FILE = config.ANOMALY_DIR / "top_anomalous_samples.parquet"
LAP_SUMMARY_FILE = config.ANOMALY_DIR / "anomaly_by_lap.parquet"
DRIVER_SUMMARY_FILE = config.ANOMALY_DIR / "anomaly_by_driver.parquet"
GP_SUMMARY_FILE = config.ANOMALY_DIR / "anomaly_by_gp.parquet"
ANOMALY_SCORE_BATCH_ROWS = getattr(config, "ANOMALY_SCORE_BATCH_ROWS", 50_000)
ANOMALY_SCORE_WRITE_ROWS = getattr(config, "ANOMALY_SCORE_WRITE_ROWS", 100_000)
SCORED_SPLIT_NAME = "scored"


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
            config.ANOMALY_TOP_N
        )
        self.top_samples = (
            pd.concat([self.top_samples, top_samples], ignore_index=True)
            .sort_values("anomaly_score", ascending=False)
            .head(config.ANOMALY_TOP_N)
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


def resolver_nombre_modelo() -> str | None:
    """Resuelve el nombre del modelo que se usara para puntuar anomalias.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una cadena con el resultado o `None` si no hay resultado.
    """
    if config.ANOMALY_MODEL_NAME != "best":
        return config.ANOMALY_MODEL_NAME

    if MODEL_RESULTS_FILE.exists():
        try:
            metrics = pd.read_csv(MODEL_RESULTS_FILE).sort_values("RMSE")
            for model_name in metrics["model"].astype(str).tolist():
                model_path = config.MODELS_DIR / f"{model_name}.joblib"
                if model_path.exists():
                    return model_name
        except Exception as error:
            print(
                f"Could not read model_results.csv, fallback to first available model: {error}"
            )

    model_paths = sorted(
        path
        for path in config.MODELS_DIR.glob("*.joblib")
        if path.stem != "linear_scaler"
    )
    if not model_paths:
        return None
    return model_paths[0].stem


def cargar_modelo(model_name: str) -> Any | None:
    """Carga desde disco un artefacto de modelo sklearn ya entrenado.

    Recibe:
        model_name: Nombre del modelo que se quiere usar.

    Devuelve:
        El valor calculado por la funcion o `None` si no hay resultado.
    """
    model_path = config.MODELS_DIR / f"{model_name}.joblib"
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return None
    try:
        return joblib.load(model_path)
    except Exception as error:
        print(f"Could not load model artifact {model_path}: {error}")
        return None


def normalizar_tabla_modelo(data: pd.DataFrame) -> pd.DataFrame:
    """Aplica la misma limpieza ligera usada al cargar splits de entrenamiento."""
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[config.TARGET_COLUMN]).copy()

    for column_name in data.select_dtypes(include=["bool"]).columns:
        data[column_name] = data[column_name].astype("int8")

    float_columns = data.select_dtypes(include=["float64"]).columns
    if len(float_columns) > 0:
        data[float_columns] = data[float_columns].astype("float32")

    int_columns = data.select_dtypes(include=["int64"]).columns
    for column_name in int_columns:
        data[column_name] = pd.to_numeric(data[column_name], downcast="integer")

    for column_name in data.select_dtypes(include=["object"]).columns:
        fill_value = "" if column_name == "LapUID" else "Unknown"
        data[column_name] = data[column_name].fillna(fill_value)

    for column_name in CATEGORICAL_COLUMNS:
        if column_name in data.columns:
            data[column_name] = data[column_name].astype("string").fillna("Unknown")

    return data.fillna(0)


def iterar_tablas_puntuacion_completa(
    columns: list[str],
    batch_size: int = ANOMALY_SCORE_BATCH_ROWS,
):
    """Lee el dataset final por lotes sin aplicar el filtro de TRAIN_YEARS."""
    parquet = pq.ParquetFile(FINAL_DATASET_FILE)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        data = normalizar_tabla_modelo(batch.to_pandas())
        if not data.empty:
            yield data


def cargar_o_crear_vueltas_division() -> tuple[list[str], list[str], str]:
    """Reutiliza el split de vueltas si existe o lo reconstruye por LapUID.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    if SPLIT_INFO_FILE.exists():
        try:
            with open(SPLIT_INFO_FILE, "r", encoding="utf-8") as file:
                split_info = json.load(file)

            saved_train_years = split_info.get("train_years")
            if (
                TRAIN_YEARS
                and saved_train_years
                and list(TRAIN_YEARS) != list(saved_train_years)
            ):
                raise ValueError("Saved split years do not match current TRAIN_YEARS.")

            train_laps = split_info.get("sampled_train_laps") or split_info.get(
                "train_laps", []
            )
            test_laps = split_info.get("sampled_test_laps") or split_info.get(
                "test_laps", []
            )

            valid_train_laps = list(
                dict.fromkeys(str(lap_uid) for lap_uid in train_laps)
            )
            valid_test_laps = list(dict.fromkeys(str(lap_uid) for lap_uid in test_laps))

            if "sampled_train_laps" not in split_info and TRAIN_MAX_ROWS is not None:
                train_metadata = cargar_metadatos_division(valid_train_laps)
                valid_train_laps, _ = muestrear_vueltas_por_ano(
                    train_metadata, TRAIN_MAX_ROWS, "train"
                )

            if "sampled_test_laps" not in split_info and TEST_MAX_ROWS is not None:
                test_metadata = cargar_metadatos_division(valid_test_laps)
                valid_test_laps, _ = muestrear_vueltas_por_ano(
                    test_metadata, TEST_MAX_ROWS, "test"
                )

            if valid_train_laps and valid_test_laps:
                return valid_train_laps, valid_test_laps, "saved_split"

            print(
                "Saved split file exists but does not match current dataset. Rebuilding split."
            )
        except Exception as error:
            print(f"Could not read split info. Rebuilding split: {error}")

    lap_ids = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID"],
        filters=obtener_filtros_dataset(),
    )["LapUID"].drop_duplicates()

    lap_count = len(lap_ids)
    if lap_count < 2:
        raise ValueError(
            "At least 2 different LapUID values are required for anomaly detection."
        )

    test_lap_count = max(1, int(round(lap_count * config.TEST_LAP_RATIO)))
    test_lap_count = min(test_lap_count, lap_count - 1)

    train_laps, test_laps = train_test_split(
        lap_ids,
        test_size=test_lap_count,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )

    split_info = {
        "train_laps": sorted(train_laps.tolist()),
        "test_laps": sorted(test_laps.tolist()),
        "train_lap_count": int(len(train_laps)),
        "test_lap_count": int(len(test_laps)),
        "split_method": "train_test_split",
        "train_years": list(TRAIN_YEARS) if TRAIN_YEARS else None,
    }
    _guardar_json(SPLIT_INFO_FILE, split_info)

    return sorted(train_laps.tolist()), sorted(test_laps.tolist()), "train_test_split"


def construir_entradas_modelo(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame
]:
    """Construye matrices train/test y metadatos con supuestos minimos.

    Recibe:
        train_data: DataFrame del subconjunto de entrenamiento.
        test_data: DataFrame del subconjunto de test.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    drop_columns = ["LapUID", config.TARGET_COLUMN]
    train_features = train_data.drop(
        columns=[col for col in drop_columns if col in train_data.columns]
    )
    test_features = test_data.drop(
        columns=[col for col in drop_columns if col in test_data.columns]
    )

    y_train = train_data[config.TARGET_COLUMN].astype("float32")
    y_test = test_data[config.TARGET_COLUMN].astype("float32")

    use_categorical = [
        col for col in CATEGORICAL_COLUMNS if col in train_features.columns
    ]

    for column_name in use_categorical:
        train_values = train_features[column_name].astype("string").fillna("Unknown")
        test_values = test_features[column_name].astype("string").fillna("Unknown")
        categories = pd.Index(train_values.unique()).union(
            pd.Index(test_values.unique())
        )

        train_features[column_name] = pd.Categorical(
            train_values, categories=categories
        )
        test_features[column_name] = pd.Categorical(test_values, categories=categories)

    train_features = pd.get_dummies(
        train_features, columns=use_categorical, drop_first=False, dtype=np.int8
    )
    test_features = pd.get_dummies(
        test_features, columns=use_categorical, drop_first=False, dtype=np.int8
    )
    test_features = test_features.reindex(columns=train_features.columns, fill_value=0)

    metadata_cols = ["Year", "GP", "Driver", "LapUID", "LapNumber", "SampleInLap"]

    def build_info_frame(data: pd.DataFrame) -> pd.DataFrame:
        """Implementa la logica de `build_info_frame`.

        Recibe:
            data: DataFrame con los datos que se quieren procesar.

        Devuelve:
            Un `DataFrame` con el resultado de la operacion.
        """
        info = pd.DataFrame(index=data.index)
        for col in metadata_cols:
            if col in data.columns:
                info[col] = data[col]
            else:
                info[col] = np.nan
        info["RowIndex"] = data.index
        return info.reset_index(drop=True)

    train_info = build_info_frame(train_data)
    test_info = build_info_frame(test_data)

    return (
        train_features,
        test_features,
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        train_info,
        test_info,
    )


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
    drop_columns = ["LapUID", config.TARGET_COLUMN]
    score_features = score_data.drop(
        columns=[col for col in drop_columns if col in score_data.columns]
    )
    y_score = score_data[config.TARGET_COLUMN].astype("float32").reset_index(drop=True)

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
) -> pd.DataFrame:
    """Une metadatos, prediccion y score de anomalia para un lote."""
    score_values = np.abs(y_score.to_numpy() - y_hat_score)
    results = score_info.copy()
    results["split"] = SCORED_SPLIT_NAME
    results["y_true"] = y_score.to_numpy()
    results["y_hat"] = y_hat_score
    results["residual"] = score_values
    results["anomaly_score"] = score_values
    results["is_anomaly"] = results["anomaly_score"] > threshold
    return ordenar_temporalmente(results)


def predecir_con_modelo(
    model_name: str,
    model: Any,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera predicciones de train y test con scaler opcional para el modelo lineal.

    Recibe:
        model_name: Nombre del modelo que se quiere usar.
        model: Instancia del modelo que se quiere entrenar o usar.
        x_train: Matriz de entrenamiento sin escalar o ya codificada.
        x_test: Matriz de test sin escalar o ya codificada.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    y_hat_train = predecir_features_modelo(model_name, model, x_train)
    y_hat_test = predecir_features_modelo(model_name, model, x_test)
    return y_hat_train, y_hat_test


def predecir_features_modelo(
    model_name: str,
    model: Any,
    features: pd.DataFrame,
) -> np.ndarray:
    """Genera predicciones para una matriz ya alineada al modelo entrenado."""

    scaler_path = config.MODELS_DIR / "linear_scaler.joblib"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        model_input = scaler.transform(features)
    else:
        print("Linear scaler not found. Continuing without scaler.")
        model_input = features
    return np.asarray(model.predict(model_input), dtype=float)


def calcular_umbral(train_scores: np.ndarray) -> float:
    """Calcula el umbral de anomalias con la regla configurada.

    Recibe:
        train_scores: Array de puntuaciones o residuos del entrenamiento.

    Devuelve:
        Un valor numerico con el resultado.
    """
    if train_scores.size == 0:
        raise ValueError("Cannot compute threshold with empty train score array.")

    if config.ANOMALY_THRESHOLD_METHOD != "quantile":
        print("Unsupported threshold method. Falling back to quantile.")

    quantile = float(config.ANOMALY_THRESHOLD_QUANTILE)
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
        col for col in config.ANOMALY_TIME_SORT_COLUMNS if col in data.columns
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
            config.ANOMALY_USE_ADWIN,
            "ADWIN",
            lambda: river_drift.ADWIN(
                delta=config.ADWIN_DELTA, clock=config.ADWIN_CLOCK
            ),
        )
    )
    detector_builders.append(
        (
            config.ANOMALY_USE_KSWIN,
            "KSWIN",
            lambda: river_drift.KSWIN(
                alpha=config.KSWIN_ALPHA,
                window_size=config.KSWIN_WINDOW_SIZE,
                stat_size=config.KSWIN_STAT_SIZE,
            ),
        )
    )
    detector_builders.append(
        (
            config.ANOMALY_USE_PAGEHINKLEY,
            "PageHinkley",
            lambda: river_drift.PageHinkley(
                min_instances=config.PAGEHINKLEY_MIN_INSTANCES,
                delta=config.PAGEHINKLEY_DELTA,
                threshold=config.PAGEHINKLEY_THRESHOLD,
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
) -> tuple[_ResumenPuntuacionAnomalias, list[dict[str, Any]]]:
    """Puntua todas las filas del dataset final por lotes y escribe el parquet."""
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
            y_hat_score = predecir_features_modelo(model_name, model, x_score)
            score_results = construir_resultados_puntuacion(
                score_info, y_score, y_hat_score, threshold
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


def guardar_tablas_resumen(test_scores: pd.DataFrame) -> None:
    """Guarda tablas resumen sencillas para muestras, vueltas, pilotos y GP.

    Recibe:
        test_scores: DataFrame con puntuaciones de anomalia en test.

    Devuelve:
        No devuelve ningun valor.
    """
    top_samples = test_scores.sort_values("anomaly_score", ascending=False).head(
        config.ANOMALY_TOP_N
    )
    top_samples.to_parquet(TOP_SAMPLES_FILE, index=False)

    if "LapUID" in test_scores.columns:
        lap_group_cols = [
            col
            for col in ["LapUID", "Year", "GP", "Driver", "LapNumber"]
            if col in test_scores.columns
        ]
        lap_summary = (
            test_scores.groupby(lap_group_cols, dropna=False)
            .agg(
                mean_anomaly_score=("anomaly_score", "mean"),
                max_anomaly_score=("anomaly_score", "max"),
                anomaly_count=("is_anomaly", "sum"),
                sample_count=("anomaly_score", "size"),
            )
            .reset_index()
            .sort_values("max_anomaly_score", ascending=False)
        )
        lap_summary.to_parquet(LAP_SUMMARY_FILE, index=False)

    if "Driver" in test_scores.columns:
        driver_group_cols = [
            col for col in ["Driver", "Year"] if col in test_scores.columns
        ]
        driver_summary = (
            test_scores.groupby(driver_group_cols, dropna=False)
            .agg(
                mean_anomaly_score=("anomaly_score", "mean"),
                max_anomaly_score=("anomaly_score", "max"),
                anomaly_count=("is_anomaly", "sum"),
                sample_count=("anomaly_score", "size"),
            )
            .reset_index()
            .sort_values("mean_anomaly_score", ascending=False)
        )
        driver_summary["anomaly_rate"] = (
            driver_summary["anomaly_count"] / driver_summary["sample_count"]
        )
        driver_summary.to_parquet(DRIVER_SUMMARY_FILE, index=False)

    if "GP" in test_scores.columns:
        gp_group_cols = [col for col in ["Year", "GP"] if col in test_scores.columns]
        gp_summary = (
            test_scores.groupby(gp_group_cols, dropna=False)
            .agg(
                mean_anomaly_score=("anomaly_score", "mean"),
                max_anomaly_score=("anomaly_score", "max"),
                anomaly_count=("is_anomaly", "sum"),
                sample_count=("anomaly_score", "size"),
            )
            .reset_index()
            .sort_values("mean_anomaly_score", ascending=False)
        )
        gp_summary["anomaly_rate"] = (
            gp_summary["anomaly_count"] / gp_summary["sample_count"]
        )
        gp_summary.to_parquet(GP_SUMMARY_FILE, index=False)


def ejecutar_deteccion_anomalias() -> None:
    """Ejecuta deteccion de anomalias por residual y deteccion de drift con ADWIN.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 7 - ANOMALY DETECTION")
    asegurar_directorios([config.ANOMALY_DIR])

    if config.ANOMALY_SCORE_TYPE != "absolute_residual":
        print("Unsupported ANOMALY_SCORE_TYPE. Falling back to absolute_residual.")

    if not FINAL_DATASET_FILE.exists():
        print(f"Final dataset not found: {FINAL_DATASET_FILE}")
        return

    model_name = resolver_nombre_modelo()
    if model_name is None:
        print(f"No model artifact found in: {config.MODELS_DIR}")
        return

    model = cargar_modelo(model_name)
    if model is None:
        return

    try:
        train_laps, test_laps, split_source = cargar_o_crear_vueltas_division()
    except Exception as error:
        print(f"Could not build train/test split: {error}")
        return

    training_columns = obtener_columnas_entrenamiento()
    train_data = cargar_tabla_division(train_laps, training_columns)
    test_data = cargar_tabla_division(test_laps, training_columns)

    if train_data.empty or test_data.empty:
        print("Train or test split is empty. Anomaly phase skipped.")
        return

    try:
        x_train, x_test, y_train, y_test, _train_info, _test_info = (
            construir_entradas_modelo(train_data, test_data)
        )
        del train_data
        del test_data
        gc.collect()
        y_hat_train, _ = predecir_con_modelo(model_name, model, x_train, x_test)
    except Exception as error:
        print(f"Could not generate predictions for anomaly detection: {error}")
        return

    train_scores = np.abs(y_train.to_numpy() - y_hat_train)

    try:
        threshold = calcular_umbral(train_scores)
    except Exception as error:
        print(f"Could not compute anomaly threshold: {error}")
        return

    try:
        summary, drift_events = puntuar_dataset_completo(
            model_name=model_name,
            model=model,
            reference_columns=x_train.columns,
            training_columns=training_columns,
            threshold=threshold,
        )
    except Exception as error:
        print(f"Could not score complete dataset for anomaly detection: {error}")
        return

    _guardar_json(DRIFT_EVENTS_FILE, drift_events)

    thresholds_payload = {
        "model_name": model_name,
        "score_type": "absolute_residual",
        "method": "quantile",
        "quantile": float(config.ANOMALY_THRESHOLD_QUANTILE),
        "threshold": threshold,
        "split_source": split_source,
        "threshold_source": "sampled_train_laps",
        "scored_scope": "all_processed_laps",
        "scored_years": sorted(summary.scored_years),
        "train_samples": int(len(y_train)),
        "reference_test_samples": int(len(y_test)),
        "scored_samples": int(summary.total_samples),
    }
    _guardar_json(THRESHOLDS_FILE, thresholds_payload)

    total_samples = int(summary.total_samples)
    total_anomalies = int(summary.total_anomalies)
    anomaly_rate = float(total_anomalies / total_samples) if total_samples else 0.0
    summary_payload = {
        "model_name": model_name,
        "total_samples": total_samples,
        "total_anomalies": total_anomalies,
        "anomaly_rate": anomaly_rate,
        "total_drift_events": int(len(drift_events)),
        "threshold": threshold,
        "threshold_method": "quantile",
        "threshold_quantile": float(config.ANOMALY_THRESHOLD_QUANTILE),
        "drift_detectors": sorted({event["detector"] for event in drift_events}),
        "split_source": split_source,
        "threshold_source": "sampled_train_laps",
        "scored_scope": "all_processed_laps",
        "scored_years": sorted(summary.scored_years),
        "reference_test_samples": int(len(y_test)),
        "files": {
            "anomaly_scores": str(ANOMALY_SCORES_FILE),
            "drift_events": str(DRIFT_EVENTS_FILE),
            "thresholds": str(THRESHOLDS_FILE),
            "summary": str(SUMMARY_FILE),
            "top_samples": str(TOP_SAMPLES_FILE),
            "lap_summary": str(LAP_SUMMARY_FILE),
            "driver_summary": str(DRIVER_SUMMARY_FILE),
            "gp_summary": str(GP_SUMMARY_FILE),
        },
    }
    _guardar_json(SUMMARY_FILE, summary_payload)

    print(f"Model used: {model_name}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Total samples: {total_samples}")
    print(f"Total anomalies: {total_anomalies}")
    print(f"Anomaly rate: {anomaly_rate:.4%}")
    print(f"Total drift events: {len(drift_events)}")
    print(f"Saved anomaly scores: {ANOMALY_SCORES_FILE}")
    print(f"Saved drift events: {DRIFT_EVENTS_FILE}")
    print(f"Saved thresholds: {THRESHOLDS_FILE}")
    print(f"Saved summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    ejecutar_deteccion_anomalias()
