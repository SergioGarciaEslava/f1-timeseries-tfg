"""Carga y transformacion de artefactos para el dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.config import config


@dataclass(frozen=True)
class DashboardPaths:
    """Rutas de artefactos que consume el dashboard."""

    root: Path = config.paths.project_root

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "data" / "artifacts"

    @property
    def anomaly_dir(self) -> Path:
        return self.artifacts_dir / "anomaly"

    @property
    def explainability_dir(self) -> Path:
        return self.artifacts_dir / "explainability"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"


DEFAULT_PATHS = DashboardPaths()

ANOMALY_SCORE_COLUMNS = [
    "Year",
    "GP",
    "Driver",
    "LapUID",
    "LapNumber",
    "SampleInLap",
    "RowIndex",
    "split",
    "y_true",
    "y_hat",
    "prediction_error",
    "absolute_error",
    "residual",
    "anomaly_score",
    "is_anomaly",
    "severity",
    "threshold",
    "visual_warning_threshold",
]

ANOMALY_BY_LAP_COLUMNS = [
    "LapUID",
    "Year",
    "GP",
    "Driver",
    "LapNumber",
    "mean_anomaly_score",
    "max_anomaly_score",
    "anomaly_count",
    "sample_count",
    "max_severity",
    "top_sample_in_lap",
]

TELEMETRY_COLUMNS = [
    "LapUID",
    "Year",
    "GP",
    "Driver",
    "LapNumber",
    "SampleInLap",
    "X",
    "Y",
    "Distance",
    "Speed",
    "Throttle",
    "Brake",
    "RPM",
    "y_delta_d_1s",
]


def _leer_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, columns=columns)
    except (FileNotFoundError, ValueError, OSError):
        return pd.DataFrame()


def _leer_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def normalizar_anomaly_scores(
    scores: pd.DataFrame, thresholds: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Asegura el contrato nuevo aunque se lean artefactos antiguos."""
    if scores.empty:
        return _empty(ANOMALY_SCORE_COLUMNS)

    result = scores.copy()
    thresholds = thresholds or {}
    threshold = thresholds.get("threshold")
    warning_threshold = thresholds.get("visual_warning_threshold")

    if "prediction_error" not in result.columns and {"y_hat", "y_true"} <= set(
        result.columns
    ):
        result["prediction_error"] = result["y_hat"] - result["y_true"]

    if "absolute_error" not in result.columns:
        if "prediction_error" in result.columns:
            result["absolute_error"] = result["prediction_error"].abs()
        elif "residual" in result.columns:
            result["absolute_error"] = result["residual"].abs()

    if "anomaly_score" not in result.columns and "absolute_error" in result.columns:
        result["anomaly_score"] = result["absolute_error"]

    if threshold is not None and "threshold" not in result.columns:
        result["threshold"] = float(threshold)

    if (
        warning_threshold is not None
        and "visual_warning_threshold" not in result.columns
    ):
        result["visual_warning_threshold"] = float(warning_threshold)

    if "severity" not in result.columns:
        if "is_anomaly" in result.columns:
            result["severity"] = result["is_anomaly"].map(
                {True: "high", False: "normal"}
            )
        elif threshold is not None and "anomaly_score" in result.columns:
            result["severity"] = result["anomaly_score"].apply(
                lambda score: "high" if score > float(threshold) else "normal"
            )
        else:
            result["severity"] = "normal"

    for column in ANOMALY_SCORE_COLUMNS:
        if column not in result.columns:
            result[column] = pd.NA

    return result[ANOMALY_SCORE_COLUMNS]


def normalizar_anomaly_by_lap(laps: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Asegura columnas de resumen por vuelta para selectores y ordenacion."""
    if laps.empty:
        return _empty(ANOMALY_BY_LAP_COLUMNS)

    result = laps.copy()
    if "max_severity" not in result.columns:
        if not scores.empty and {"LapUID", "severity"} <= set(scores.columns):
            severity_rank = {"normal": 0, "warning": 1, "high": 2}
            severity_by_lap = (
                scores.assign(_rank=scores["severity"].map(severity_rank).fillna(0))
                .sort_values(["LapUID", "_rank"])
                .groupby("LapUID")["severity"]
                .last()
            )
            result["max_severity"] = result["LapUID"].map(severity_by_lap)
        else:
            result["max_severity"] = "normal"

    if "top_sample_in_lap" not in result.columns:
        if not scores.empty and {"LapUID", "SampleInLap", "anomaly_score"} <= set(
            scores.columns
        ):
            top_samples = (
                scores.sort_values(["LapUID", "anomaly_score"])
                .groupby("LapUID")["SampleInLap"]
                .last()
            )
            result["top_sample_in_lap"] = result["LapUID"].map(top_samples)
        else:
            result["top_sample_in_lap"] = pd.NA

    for column in ANOMALY_BY_LAP_COLUMNS:
        if column not in result.columns:
            result[column] = pd.NA

    return result[ANOMALY_BY_LAP_COLUMNS]


def cargar_thresholds(paths: DashboardPaths = DEFAULT_PATHS) -> dict[str, Any]:
    return _leer_json(paths.anomaly_dir / "thresholds.json")


def cargar_anomaly_scores(paths: DashboardPaths = DEFAULT_PATHS) -> pd.DataFrame:
    scores = _leer_parquet(paths.anomaly_dir / "anomaly_scores.parquet")
    return normalizar_anomaly_scores(scores, cargar_thresholds(paths))


def cargar_anomaly_by_lap(paths: DashboardPaths = DEFAULT_PATHS) -> pd.DataFrame:
    scores = cargar_anomaly_scores(paths)
    laps = _leer_parquet(paths.anomaly_dir / "anomaly_by_lap.parquet")
    return normalizar_anomaly_by_lap(laps, scores)


def cargar_top_anomalous_samples(paths: DashboardPaths = DEFAULT_PATHS) -> pd.DataFrame:
    samples = _leer_parquet(paths.anomaly_dir / "top_anomalous_samples.parquet")
    return normalizar_anomaly_scores(samples, cargar_thresholds(paths))


def cargar_model_metrics(paths: DashboardPaths = DEFAULT_PATHS) -> pd.DataFrame:
    path = paths.artifacts_dir / "model_results.csv"
    if not path.exists():
        return pd.DataFrame(columns=["model", "MAE", "MSE", "RMSE", "R2"])
    try:
        return pd.read_csv(path)
    except OSError:
        return pd.DataFrame(columns=["model", "MAE", "MSE", "RMSE", "R2"])


def cargar_model_metadata(paths: DashboardPaths = DEFAULT_PATHS) -> dict[str, Any]:
    return _leer_json(paths.models_dir / "model_metadata.json")


def cargar_shap_summary(paths: DashboardPaths = DEFAULT_PATHS) -> dict[str, Any]:
    return _leer_json(paths.explainability_dir / "shap_summary.json")


def cargar_shap_global(paths: DashboardPaths = DEFAULT_PATHS) -> pd.DataFrame:
    return _leer_parquet(paths.explainability_dir / "shap_global.parquet")


def cargar_shap_local(
    lap_uid: str, sample_in_lap: int, paths: DashboardPaths = DEFAULT_PATHS
) -> pd.DataFrame:
    shap_local = _leer_parquet(paths.explainability_dir / "shap_local.parquet")
    if shap_local.empty:
        return pd.DataFrame()
    mask = (shap_local["LapUID"].astype(str) == str(lap_uid)) & (
        shap_local["SampleInLap"].astype(int) == int(sample_in_lap)
    )
    return shap_local.loc[mask].sort_values("rank")


def cargar_telemetria_vuelta(
    lap_uid: str, paths: DashboardPaths = DEFAULT_PATHS
) -> pd.DataFrame:
    path = paths.processed_dir / "final_dataset.parquet"
    if not path.exists() or not lap_uid:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)

    dataset = ds.dataset(path, format="parquet")
    available = set(dataset.schema.names)
    columns = [column for column in TELEMETRY_COLUMNS if column in available]
    table = dataset.to_table(
        columns=columns,
        filter=pc.field("LapUID") == str(lap_uid),
    )
    return table.to_pandas()


def unir_telemetria_con_scores(
    telemetria: pd.DataFrame, scores: pd.DataFrame
) -> pd.DataFrame:
    if telemetria.empty:
        return telemetria.copy()
    if scores.empty:
        return telemetria.copy()

    score_columns = [
        column
        for column in [
            "LapUID",
            "SampleInLap",
            "prediction_error",
            "absolute_error",
            "anomaly_score",
            "severity",
            "threshold",
            "visual_warning_threshold",
            "y_true",
            "y_hat",
        ]
        if column in scores.columns
    ]
    score_slice = scores[score_columns].drop_duplicates(["LapUID", "SampleInLap"])
    return telemetria.merge(score_slice, on=["LapUID", "SampleInLap"], how="left")


def seleccionar_vuelta_por_defecto(anomaly_by_lap: pd.DataFrame) -> str | None:
    if anomaly_by_lap.empty:
        return None
    severity_rank = {"normal": 0, "warning": 1, "high": 2}
    ordered = anomaly_by_lap.assign(
        _severity_rank=anomaly_by_lap["max_severity"].map(severity_rank).fillna(0)
    ).sort_values(["_severity_rank", "max_anomaly_score"], ascending=[False, False])
    return str(ordered.iloc[0]["LapUID"])


def cargar_telemetria_vuelta_referencia(
    lap_uid: str,
    anomaly_by_lap: pd.DataFrame,
    paths: DashboardPaths = DEFAULT_PATHS,
) -> pd.DataFrame:
    """Carga telemetria de una vuelta 'normal' del mismo piloto/GP.

    La vuelta de referencia se define como la vuelta del mismo piloto en el
    mismo GP con menor mean_anomaly_score y max_severity == 'normal'.
    Si no existe una vuelta normal, devuelve DataFrame vacio.
    """
    if not lap_uid or anomaly_by_lap.empty:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)

    lap_info = anomaly_by_lap.loc[anomaly_by_lap["LapUID"].astype(str) == str(lap_uid)]
    if lap_info.empty:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)

    row = lap_info.iloc[0]
    year = row.get("Year")
    gp = row.get("GP")
    driver = row.get("Driver")

    candidates = anomaly_by_lap.loc[
        (anomaly_by_lap["Year"] == year)
        & (anomaly_by_lap["GP"] == gp)
        & (anomaly_by_lap["Driver"] == driver)
        & (anomaly_by_lap["LapUID"].astype(str) != str(lap_uid))
    ].copy()

    if candidates.empty:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)

    # Preferir vuelta con max_severity == 'normal', luego menor mean_anomaly_score
    severity_rank = {"normal": 0, "warning": 1, "high": 2}
    candidates["_severity_rank"] = (
        candidates["max_severity"].map(severity_rank).fillna(2)
    )
    candidates = candidates.sort_values(
        ["_severity_rank", "mean_anomaly_score"], ascending=[True, True]
    )

    ref_lap_uid = str(candidates.iloc[0]["LapUID"])
    return cargar_telemetria_vuelta(ref_lap_uid, paths)


def calcular_kpis_globales(
    scores: pd.DataFrame,
    thresholds: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Devuelve KPIs globales para mostrar en el sidebar."""
    if scores.empty:
        return {
            "total_anomalies": 0,
            "total_samples": 0,
            "anomaly_rate": 0.0,
            "model_name": metadata.get("best_model_name", "unknown"),
            "threshold": thresholds.get("threshold", 0.0),
        }

    anomaly_count = int(
        scores.get("is_anomaly", pd.Series(dtype=bool)).fillna(False).sum()
    )
    total = len(scores)
    rate = anomaly_count / total if total else 0.0
    return {
        "total_anomalies": anomaly_count,
        "total_samples": total,
        "anomaly_rate": rate,
        "model_name": metadata.get("best_model_name")
        or thresholds.get("model_name", "unknown"),
        "threshold": thresholds.get("threshold", 0.0),
    }


def obtener_top_anomalous_laps(
    anomaly_by_lap: pd.DataFrame,
    year: Any | None = None,
    gp: str | None = None,
    driver: str | None = None,
    n: int = 10,
) -> pd.DataFrame:
    """Devuelve las N vueltas mas anomalas del filtro actual."""
    if anomaly_by_lap.empty:
        return pd.DataFrame(
            columns=["LapUID", "LapNumber", "max_anomaly_score", "max_severity"]
        )

    filtered = anomaly_by_lap.copy()
    if year is not None:
        filtered = filtered.loc[filtered["Year"] == year]
    if gp is not None:
        filtered = filtered.loc[filtered["GP"] == gp]
    if driver is not None:
        filtered = filtered.loc[filtered["Driver"] == driver]

    severity_rank = {"normal": 0, "warning": 1, "high": 2}
    filtered = filtered.assign(
        _severity_rank=filtered["max_severity"].map(severity_rank).fillna(0)
    ).sort_values(["_severity_rank", "max_anomaly_score"], ascending=[False, False])

    cols = [
        c
        for c in ["LapUID", "LapNumber", "max_anomaly_score", "max_severity"]
        if c in filtered.columns
    ]
    return filtered[cols].head(n).reset_index(drop=True)
