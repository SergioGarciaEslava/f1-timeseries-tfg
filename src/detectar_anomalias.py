"""Fase 7: deteccion de anomalias con residuales y eventos de drift con ADWIN."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.entrenar_modelos import (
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
from src.utils_datos import construir_tabla_informacion
from src.utils_rutas import asegurar_directorios, imprimir_fase
from src.utils_serializacion import a_valor_json, guardar_json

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
            metricas = pd.read_csv(MODEL_RESULTS_FILE).sort_values("RMSE")
            for nombre_modelo in metricas["model"].astype(str).tolist():
                ruta_modelo = config.MODELS_DIR / f"{nombre_modelo}.joblib"
                if ruta_modelo.exists():
                    return nombre_modelo
        except Exception as error:
            print(f"Could not read model_results.csv, fallback to first available model: {error}")

    rutas_modelo = sorted(ruta for ruta in config.MODELS_DIR.glob("*.joblib") if ruta.stem != "linear_scaler")
    if not rutas_modelo:
        return None
    return rutas_modelo[0].stem


def cargar_modelo(nombre_modelo: str) -> Any | None:
    """Carga desde disco un artefacto de modelo sklearn ya entrenado.

    Recibe:
        nombre_modelo: Nombre del modelo que se quiere usar.

    Devuelve:
        El valor calculado por la funcion o `None` si no hay resultado.
    """
    ruta_modelo = config.MODELS_DIR / f"{nombre_modelo}.joblib"
    if not ruta_modelo.exists():
        print(f"Model file not found: {ruta_modelo}")
        return None
    try:
        return joblib.load(ruta_modelo)
    except Exception as error:
        print(f"Could not load model artifact {ruta_modelo}: {error}")
        return None


def cargar_o_crear_vueltas_division() -> tuple[list[str], list[str], str]:
    """Reutiliza el split de vueltas si existe o lo reconstruye por LapUID.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    if SPLIT_INFO_FILE.exists():
        try:
            with open(SPLIT_INFO_FILE, "r", encoding="utf-8") as archivo:
                informacion_division = json.load(archivo)

            anos_entrenamiento_guardados = informacion_division.get("train_years")
            if TRAIN_YEARS and anos_entrenamiento_guardados and list(TRAIN_YEARS) != list(anos_entrenamiento_guardados):
                raise ValueError("Saved split years do not match current TRAIN_YEARS.")

            vueltas_train = informacion_division.get("sampled_train_laps") or informacion_division.get("train_laps", [])
            vueltas_test = informacion_division.get("sampled_test_laps") or informacion_division.get("test_laps", [])

            vueltas_train_validas = list(dict.fromkeys(str(lap_uid) for lap_uid in vueltas_train))
            vueltas_test_validas = list(dict.fromkeys(str(lap_uid) for lap_uid in vueltas_test))

            if "sampled_train_laps" not in informacion_division and TRAIN_MAX_ROWS is not None:
                metadatos_train = cargar_metadatos_division(vueltas_train_validas)
                vueltas_train_validas, _ = muestrear_vueltas_por_ano(metadatos_train, TRAIN_MAX_ROWS, "train")

            if "sampled_test_laps" not in informacion_division and TEST_MAX_ROWS is not None:
                metadatos_test = cargar_metadatos_division(vueltas_test_validas)
                vueltas_test_validas, _ = muestrear_vueltas_por_ano(metadatos_test, TEST_MAX_ROWS, "test")

            if vueltas_train_validas and vueltas_test_validas:
                return vueltas_train_validas, vueltas_test_validas, "saved_split"

            print("Saved split file exists but does not match current dataset. Rebuilding split.")
        except Exception as error:
            print(f"Could not read split info. Rebuilding split: {error}")

    identificadores_vuelta = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID"],
        filters=obtener_filtros_dataset(),
    )["LapUID"].drop_duplicates()

    numero_vueltas = len(identificadores_vuelta)
    if numero_vueltas < 2:
        raise ValueError("At least 2 different LapUID values are required for anomaly detection.")

    numero_vueltas_test = max(1, int(round(numero_vueltas * config.TEST_LAP_RATIO)))
    numero_vueltas_test = min(numero_vueltas_test, numero_vueltas - 1)

    vueltas_train, vueltas_test = train_test_split(
        identificadores_vuelta,
        test_size=numero_vueltas_test,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )

    informacion_division = {
        "train_laps": sorted(vueltas_train.tolist()),
        "test_laps": sorted(vueltas_test.tolist()),
        "train_lap_count": int(len(vueltas_train)),
        "test_lap_count": int(len(vueltas_test)),
        "split_method": "train_test_split",
        "train_years": list(TRAIN_YEARS) if TRAIN_YEARS else None,
    }
    guardar_json(SPLIT_INFO_FILE, informacion_division)

    return sorted(vueltas_train.tolist()), sorted(vueltas_test.tolist()), "train_test_split"


def construir_entradas_modelo(
    datos_train: pd.DataFrame,
    datos_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Construye matrices train/test y metadatos con supuestos minimos.

    Recibe:
        datos_train: DataFrame del subconjunto de entrenamiento.
        datos_test: DataFrame del subconjunto de test.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    columnas_descartadas = ["LapUID", config.TARGET_COLUMN]
    variables_train = datos_train.drop(columns=[col for col in columnas_descartadas if col in datos_train.columns])
    variables_test = datos_test.drop(columns=[col for col in columnas_descartadas if col in datos_test.columns])

    objetivo_train = datos_train[config.TARGET_COLUMN].astype("float32")
    objetivo_test = datos_test[config.TARGET_COLUMN].astype("float32")

    columnas_categoricas = [col for col in CATEGORICAL_COLUMNS if col in variables_train.columns]

    for nombre_columna in columnas_categoricas:
        valores_train = variables_train[nombre_columna].astype("string").fillna("Unknown")
        valores_test = variables_test[nombre_columna].astype("string").fillna("Unknown")
        categorias = pd.Index(valores_train.unique()).union(pd.Index(valores_test.unique()))

        variables_train[nombre_columna] = pd.Categorical(valores_train, categories=categorias)
        variables_test[nombre_columna] = pd.Categorical(valores_test, categories=categorias)

    variables_train = pd.get_dummies(variables_train, columns=columnas_categoricas, drop_first=False, dtype=np.int8)
    variables_test = pd.get_dummies(variables_test, columns=columnas_categoricas, drop_first=False, dtype=np.int8)
    variables_test = variables_test.reindex(columns=variables_train.columns, fill_value=0)

    columnas_metadatos = ["Year", "GP", "Driver", "LapUID", "LapNumber", "SampleInLap"]
    informacion_train = construir_tabla_informacion(datos_train, columnas_metadatos)
    informacion_test = construir_tabla_informacion(datos_test, columnas_metadatos)

    return (
        variables_train,
        variables_test,
        objetivo_train.reset_index(drop=True),
        objetivo_test.reset_index(drop=True),
        informacion_train,
        informacion_test,
    )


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
    if model_name == "LinearRegression" and config.LINEAR_REGRESSION_USE_SCALING:
        scaler_path = config.MODELS_DIR / "linear_scaler.joblib"
        if scaler_path.exists():
            scaler = joblib.load(scaler_path)
            x_train_input = scaler.transform(x_train)
            x_test_input = scaler.transform(x_test)
        else:
            print("Linear scaler not found. Continuing without scaler.")
            x_train_input = x_train
            x_test_input = x_test
    else:
        x_train_input = x_train
        x_test_input = x_test

    y_hat_train = np.asarray(model.predict(x_train_input), dtype=float)
    y_hat_test = np.asarray(model.predict(x_test_input), dtype=float)
    return y_hat_train, y_hat_test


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
    sort_columns = [col for col in config.ANOMALY_TIME_SORT_COLUMNS if col in data.columns]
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
            lambda: river_drift.ADWIN(delta=config.ADWIN_DELTA, clock=config.ADWIN_CLOCK),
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

    for stream_index, row in test_scores.iterrows():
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
                    "stream_index": int(stream_index),
                    "RowIndex": a_valor_json(row.get("RowIndex")),
                    "Year": a_valor_json(row.get("Year")),
                    "GP": a_valor_json(row.get("GP")),
                    "Driver": a_valor_json(row.get("Driver")),
                    "LapUID": a_valor_json(row.get("LapUID")),
                    "SampleInLap": a_valor_json(row.get("SampleInLap")),
                    "anomaly_score": a_valor_json(row.get("anomaly_score")),
                }
                events.append(event)

    return events


def guardar_tablas_resumen(test_scores: pd.DataFrame) -> None:
    """Guarda tablas resumen sencillas para muestras, vueltas, pilotos y GP.

    Recibe:
        test_scores: DataFrame con puntuaciones de anomalia en test.

    Devuelve:
        No devuelve ningun valor.
    """
    top_samples = test_scores.sort_values("anomaly_score", ascending=False).head(config.ANOMALY_TOP_N)
    top_samples.to_parquet(TOP_SAMPLES_FILE, index=False)

    if "LapUID" in test_scores.columns:
        lap_group_cols = [col for col in ["LapUID", "Year", "GP", "Driver", "LapNumber"] if col in test_scores.columns]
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
        driver_group_cols = [col for col in ["Driver", "Year"] if col in test_scores.columns]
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
        driver_summary["anomaly_rate"] = driver_summary["anomaly_count"] / driver_summary["sample_count"]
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
        gp_summary["anomaly_rate"] = gp_summary["anomaly_count"] / gp_summary["sample_count"]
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
        x_train, x_test, y_train, y_test, train_info, test_info = construir_entradas_modelo(train_data, test_data)
        del train_data
        del test_data
        gc.collect()
        y_hat_train, y_hat_test = predecir_con_modelo(model_name, model, x_train, x_test)
    except Exception as error:
        print(f"Could not generate predictions for anomaly detection: {error}")
        return

    train_scores = np.abs(y_train.to_numpy() - y_hat_train)
    test_scores = np.abs(y_test.to_numpy() - y_hat_test)

    try:
        threshold = calcular_umbral(train_scores)
    except Exception as error:
        print(f"Could not compute anomaly threshold: {error}")
        return

    train_results = train_info.copy()
    train_results["split"] = "train"
    train_results["y_true"] = y_train.to_numpy()
    train_results["y_hat"] = y_hat_train
    train_results["residual"] = train_scores
    train_results["anomaly_score"] = train_scores
    train_results["is_anomaly"] = False

    test_results = test_info.copy()
    test_results["split"] = "test"
    test_results["y_true"] = y_test.to_numpy()
    test_results["y_hat"] = y_hat_test
    test_results["residual"] = test_scores
    test_results["anomaly_score"] = test_scores
    test_results["is_anomaly"] = test_results["anomaly_score"] > threshold

    all_scores = pd.concat([train_results, test_results], ignore_index=True)
    all_scores = ordenar_temporalmente(all_scores)

    ordered_test_scores = all_scores[all_scores["split"] == "test"].reset_index(drop=True)
    drift_events = detectar_eventos_drift(ordered_test_scores)

    all_scores.to_parquet(ANOMALY_SCORES_FILE, index=False)
    guardar_json(DRIFT_EVENTS_FILE, drift_events)

    thresholds_payload = {
        "model_name": model_name,
        "score_type": "absolute_residual",
        "method": "quantile",
        "quantile": float(config.ANOMALY_THRESHOLD_QUANTILE),
        "threshold": threshold,
        "split_source": split_source,
        "train_samples": int(len(train_results)),
        "test_samples": int(len(test_results)),
    }
    guardar_json(THRESHOLDS_FILE, thresholds_payload)

    guardar_tablas_resumen(ordered_test_scores)

    total_samples = int(len(ordered_test_scores))
    total_anomalies = int(ordered_test_scores["is_anomaly"].sum())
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
    guardar_json(SUMMARY_FILE, summary_payload)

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
