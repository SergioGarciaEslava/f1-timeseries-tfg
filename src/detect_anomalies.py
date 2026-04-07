"""Fase 7: deteccion de anomalias con residuales y eventos de drift con ADWIN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config
from src.utils import ensure_directories, print_phase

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


def _to_json_value(value: Any) -> Any:
    """Convierte escalares de numpy y pandas a valores compatibles con JSON."""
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


def _json_dump(path: Path, payload: Any) -> None:
    """Escribe un JSON con una indentacion legible."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def load_final_dataset() -> pd.DataFrame | None:
    """Carga el dataset final y aplica una limpieza minima."""
    if not FINAL_DATASET_FILE.exists():
        print(f"Final dataset not found: {FINAL_DATASET_FILE}")
        return None

    data = pd.read_parquet(FINAL_DATASET_FILE)
    required_columns = {"LapUID", config.TARGET_COLUMN}
    missing = sorted(required_columns - set(data.columns))
    if missing:
        print(f"Missing required columns in final dataset: {missing}")
        return None

    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[config.TARGET_COLUMN]).copy()

    # Manten la imputacion conservadora: solo columnas numericas y forward-fill por vuelta.
    numeric_columns = data.select_dtypes(include=["number"]).columns.tolist()
    if numeric_columns:
        if "LapUID" in data.columns:
            data[numeric_columns] = (
                data.groupby("LapUID", group_keys=False)[numeric_columns].ffill()
            )
        else:
            data[numeric_columns] = data[numeric_columns].ffill()
        data[numeric_columns] = data[numeric_columns].fillna(0.0)

    return data


def resolve_model_name() -> str | None:
    """Resuelve el nombre del modelo que se usara para puntuar anomalias."""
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
            print(f"Could not read model_results.csv, fallback to first available model: {error}")

    model_paths = sorted(path for path in config.MODELS_DIR.glob("*.joblib") if path.stem != "linear_scaler")
    if not model_paths:
        return None
    return model_paths[0].stem


def load_model(model_name: str) -> Any | None:
    """Carga desde disco un artefacto de modelo sklearn ya entrenado."""
    model_path = config.MODELS_DIR / f"{model_name}.joblib"
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return None
    try:
        return joblib.load(model_path)
    except Exception as error:
        print(f"Could not load model artifact {model_path}: {error}")
        return None


def load_or_create_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Reutiliza el split de vueltas si existe o lo reconstruye por LapUID."""
    if SPLIT_INFO_FILE.exists():
        try:
            with open(SPLIT_INFO_FILE, "r", encoding="utf-8") as file:
                split_info = json.load(file)

            train_laps = set(split_info.get("train_laps", []))
            test_laps = set(split_info.get("test_laps", []))

            train_data = data[data["LapUID"].isin(train_laps)].copy()
            test_data = data[data["LapUID"].isin(test_laps)].copy()

            if not train_data.empty and not test_data.empty:
                return train_data, test_data, "saved_split"

            print("Saved split file exists but does not match current dataset. Rebuilding split.")
        except Exception as error:
            print(f"Could not read split info. Rebuilding split: {error}")

    lap_count = data["LapUID"].nunique()
    if lap_count < 2:
        raise ValueError("At least 2 different LapUID values are required for anomaly detection.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=config.TEST_LAP_RATIO,
        random_state=config.RANDOM_STATE,
    )
    train_idx, test_idx = next(splitter.split(data, groups=data["LapUID"]))

    train_data = data.iloc[train_idx].copy()
    test_data = data.iloc[test_idx].copy()

    split_info = {
        "train_laps": sorted(train_data["LapUID"].drop_duplicates().tolist()),
        "test_laps": sorted(test_data["LapUID"].drop_duplicates().tolist()),
        "train_lap_count": int(train_data["LapUID"].nunique()),
        "test_lap_count": int(test_data["LapUID"].nunique()),
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "split_method": "GroupShuffleSplit",
    }
    _json_dump(SPLIT_INFO_FILE, split_info)

    return train_data, test_data, "group_shuffle_split"


def build_model_inputs(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Construye matrices train/test y metadatos con supuestos minimos."""
    drop_columns = ["Time", "SessionTime", "Date", "LapUID", config.TARGET_COLUMN]
    train_features = train_data.drop(columns=[col for col in drop_columns if col in train_data.columns])
    test_features = test_data.drop(columns=[col for col in drop_columns if col in test_data.columns])

    y_train = train_data[config.TARGET_COLUMN].astype(float)
    y_test = test_data[config.TARGET_COLUMN].astype(float)

    categorical_columns = ["GP", "Driver", "Team", "Compound", "FreshTyre"]
    use_categorical = [col for col in categorical_columns if col in train_features.columns]

    train_features = pd.get_dummies(train_features, columns=use_categorical, drop_first=False)
    test_features = pd.get_dummies(test_features, columns=use_categorical, drop_first=False)
    train_features, test_features = train_features.align(test_features, join="left", axis=1, fill_value=0)

    metadata_cols = ["Year", "GP", "Driver", "LapUID", "LapNumber", "SampleInLap"]

    def build_info_frame(data: pd.DataFrame) -> pd.DataFrame:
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


def predict_with_model(
    model_name: str,
    model: Any,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera predicciones de train y test con scaler opcional para el modelo lineal."""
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


def compute_threshold(train_scores: np.ndarray) -> float:
    """Calcula el umbral de anomalias con la regla configurada."""
    if train_scores.size == 0:
        raise ValueError("Cannot compute threshold with empty train score array.")

    if config.ANOMALY_THRESHOLD_METHOD != "quantile":
        print("Unsupported threshold method. Falling back to quantile.")

    quantile = float(config.ANOMALY_THRESHOLD_QUANTILE)
    if quantile <= 0 or quantile >= 1:
        print("Invalid ANOMALY_THRESHOLD_QUANTILE, falling back to 0.99.")
        quantile = 0.99

    return float(np.quantile(train_scores, quantile))


def sort_temporal(data: pd.DataFrame) -> pd.DataFrame:
    """Ordena por las claves temporales configuradas si estan presentes."""
    sort_columns = [col for col in config.ANOMALY_TIME_SORT_COLUMNS if col in data.columns]
    if not sort_columns:
        return data.sort_index(kind="mergesort").reset_index(drop=True)
    return data.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)


def build_drift_detectors() -> dict[str, Any]:
    """Construye los detectores de drift configurados."""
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


def detect_drift_events(test_scores: pd.DataFrame) -> list[dict[str, Any]]:
    """Ejecuta los detectores de drift sobre la secuencia ordenada de scores en test."""
    detectors = build_drift_detectors()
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
                    "RowIndex": _to_json_value(row.get("RowIndex")),
                    "Year": _to_json_value(row.get("Year")),
                    "GP": _to_json_value(row.get("GP")),
                    "Driver": _to_json_value(row.get("Driver")),
                    "LapUID": _to_json_value(row.get("LapUID")),
                    "SampleInLap": _to_json_value(row.get("SampleInLap")),
                    "anomaly_score": _to_json_value(row.get("anomaly_score")),
                }
                events.append(event)

    return events


def save_summary_tables(test_scores: pd.DataFrame) -> None:
    """Guarda tablas resumen sencillas para muestras, vueltas, pilotos y GP."""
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


def run_anomaly_detection() -> None:
    """Ejecuta deteccion de anomalias por residual y deteccion de drift con ADWIN."""
    print_phase("PHASE 7 - ANOMALY DETECTION")
    ensure_directories([config.ANOMALY_DIR])

    if config.ANOMALY_SCORE_TYPE != "absolute_residual":
        print("Unsupported ANOMALY_SCORE_TYPE. Falling back to absolute_residual.")

    data = load_final_dataset()
    if data is None:
        return

    model_name = resolve_model_name()
    if model_name is None:
        print(f"No model artifact found in: {config.MODELS_DIR}")
        return

    model = load_model(model_name)
    if model is None:
        return

    try:
        train_data, test_data, split_source = load_or_create_split(data)
    except Exception as error:
        print(f"Could not build train/test split: {error}")
        return

    if train_data.empty or test_data.empty:
        print("Train or test split is empty. Anomaly phase skipped.")
        return

    try:
        x_train, x_test, y_train, y_test, train_info, test_info = build_model_inputs(train_data, test_data)
        y_hat_train, y_hat_test = predict_with_model(model_name, model, x_train, x_test)
    except Exception as error:
        print(f"Could not generate predictions for anomaly detection: {error}")
        return

    train_scores = np.abs(y_train.to_numpy() - y_hat_train)
    test_scores = np.abs(y_test.to_numpy() - y_hat_test)

    try:
        threshold = compute_threshold(train_scores)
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
    all_scores = sort_temporal(all_scores)

    ordered_test_scores = all_scores[all_scores["split"] == "test"].reset_index(drop=True)
    drift_events = detect_drift_events(ordered_test_scores)

    all_scores.to_parquet(ANOMALY_SCORES_FILE, index=False)
    _json_dump(DRIFT_EVENTS_FILE, drift_events)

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
    _json_dump(THRESHOLDS_FILE, thresholds_payload)

    save_summary_tables(ordered_test_scores)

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
    _json_dump(SUMMARY_FILE, summary_payload)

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
    run_anomaly_detection()
