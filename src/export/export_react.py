"""Exportador de datos estáticos para el frontend React + Vite.

Lee los artefactos generados por el pipeline y extrae JSONs ligeros
que el navegador pueda consumir sin backend.
"""

import datetime
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.config import config
from src.export import data as export_data

# Configurar logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Columnas adicionales que podríamos querer para React que no estaban en export_data.TELEMETRY_COLUMNS
REACT_TELEMETRY_COLUMNS = export_data.TELEMETRY_COLUMNS + ["nGear", "DRS"]


def get_telemetry_for_react(lap_uid: str) -> pd.DataFrame:
    """Carga telemetría extendida optimizada para exportación React."""
    path = config.paths.processed_data_dir / "final_dataset.parquet"
    if not path.exists() or not lap_uid:
        return pd.DataFrame()

    dataset = ds.dataset(path, format="parquet")
    available = set(dataset.schema.names)
    columns = [col for col in REACT_TELEMETRY_COLUMNS if col in available]

    try:
        table = dataset.to_table(
            columns=columns,
            filter=pc.field("LapUID") == str(lap_uid),
        )
        return table.to_pandas()
    except Exception as e:
        logging.warning(f"No se pudo cargar telemetría para LapUID {lap_uid}: {e}")
        return pd.DataFrame()


def lookup_reference_metadata(
    lap_uid: str, inspected_summary: pd.DataFrame
) -> dict[str, object] | None:
    """Busca metadata de la vuelta de referencia en inspected_anomalies_summary.csv."""
    if inspected_summary.empty:
        return None
    row = inspected_summary.loc[inspected_summary["LapUID"].astype(str) == str(lap_uid)]
    if row.empty:
        return None
    ref = row.iloc[0].get("reference_lap_uid")
    if pd.isna(ref) or not str(ref):
        return None

    def _py(val):
        """Convierte numpy scalar a tipo nativo Python, o None si es NaN."""
        if pd.isna(val):
            return None
        if hasattr(val, "item"):
            return val.item()
        return val

    return {
        "LapUID": str(ref),
        "Year": _py(row.iloc[0].get("reference_year")),
        "GP": _py(row.iloc[0].get("reference_gp")),
        "Driver": _py(row.iloc[0].get("Driver")),
        "LapNumber": _py(row.iloc[0].get("reference_lap_number")),
    }


def safe_json_dump(data: Any, path: Path) -> None:
    """Guarda JSON asegurándose de crear el directorio si no existe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))


def round_floats(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """Redondea las columnas float para reducir tamaño de JSON."""
    float_cols = df.select_dtypes(include=["float", "float64", "float32"]).columns
    df[float_cols] = df[float_cols].round(decimals)
    return df


def clean_dataframe_for_json(df: pd.DataFrame) -> list[dict]:
    """Limpia NA y convierte a lista de dicts optimizados."""
    if df.empty:
        return []
    # inf/NaN no son JSON validos (json.dump escribiria Infinity/NaN y rompen el
    # parse del frontend). Pasamos inf a NaN y, sobre dtype object para que el None
    # sobreviva (en float se recoerceria a NaN), convertimos los nulos en None -> null.
    df_clean = (
        df.replace([np.inf, -np.inf], np.nan)
        .astype(object)
        .where(lambda d: pd.notnull(d), None)
    )
    return df_clean.to_dict(orient="records")


def construir_tabla_seleccion_frontend(
    metrics_df: pd.DataFrame,
    cv_results_path: Path,
    optuna_best_params: dict,
) -> list[dict]:
    """Combina model_results, cv_results y optuna para la tabla de seleccion."""
    rows = []
    if metrics_df.empty:
        return rows

    cv_rmse_mean = pd.Series(dtype=float)
    if cv_results_path.exists():
        cv_df = pd.read_csv(cv_results_path, index_col=0, header=[0, 1])
        if "RMSE" in cv_df.columns.levels[0] and "mean" in cv_df.columns.levels[1]:
            cv_rmse_mean = cv_df["RMSE"]["mean"]

    for _, row in metrics_df.iterrows():
        model_name = str(row["model"])
        test_rmse = float(row["RMSE"])
        entry = {"model": model_name, "RMSE_test": test_rmse}

        if model_name in optuna_best_params:
            opt = optuna_best_params[model_name]
            rmse_cv = opt.get("best_rmse_cv")
            entry["selection_rmse_cv"] = (
                float(rmse_cv) if rmse_cv is not None else test_rmse
            )
            entry["selection_source"] = "optuna_cv"
        elif model_name in cv_rmse_mean.index:
            rmse_cv = cv_rmse_mean.loc[model_name]
            entry["selection_rmse_cv"] = (
                float(rmse_cv) if pd.notna(rmse_cv) else test_rmse
            )
            entry["selection_source"] = "manual_cv"
        else:
            entry["selection_rmse_cv"] = test_rmse
            entry["selection_source"] = "RMSE_test"

        rows.append(entry)

    return sorted(rows, key=lambda r: r["selection_rmse_cv"])


def ejecutar_export_react() -> None:
    top_n = config.anomaly.top_n
    output_dir = Path(config.paths.react_data_dir)

    logging.info("Iniciando exportación de datos para React...")
    output_dir.mkdir(parents=True, exist_ok=True)
    laps_dir = output_dir / "laps"
    laps_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validar artefactos esenciales
    anomaly_scores_path = config.paths.anomaly_dir / "anomaly_scores.parquet"
    anomaly_by_lap_path = config.paths.anomaly_dir / "anomaly_by_lap.parquet"
    final_dataset_path = config.paths.processed_data_dir / "final_dataset.parquet"

    missing = []
    if not anomaly_scores_path.exists():
        missing.append("anomaly_scores.parquet")
    if not anomaly_by_lap_path.exists():
        missing.append("anomaly_by_lap.parquet")
    if not final_dataset_path.exists():
        missing.append("final_dataset.parquet")

    if missing:
        logging.error(f"Faltan artefactos esenciales: {', '.join(missing)}")
        logging.error("Asegúrate de haber ejecutado el pipeline antes de exportar.")
        return

    # 2. Cargar datos base
    logging.info("Cargando artefactos base...")
    thresholds = export_data.cargar_thresholds()
    scores = export_data.cargar_anomaly_scores()
    anomaly_by_lap = export_data.cargar_anomaly_by_lap()
    metrics_df = export_data.cargar_model_metrics()
    metadata = export_data.cargar_model_metadata()

    # Cargar inspected summary para referencias (Phase 8)
    inspected_path = config.paths.anomaly_dir / "inspected_anomalies_summary.csv"
    inspected_summary = (
        pd.read_csv(inspected_path) if inspected_path.exists() else pd.DataFrame()
    )

    # Resolver prediction_error si no existe (convención: y_hat - y_true)
    if "prediction_error" not in scores.columns and "signed_residual" in scores.columns:
        scores["prediction_error"] = scores["signed_residual"]
    elif "prediction_error" not in scores.columns and {"y_true", "y_hat"} <= set(
        scores.columns
    ):
        scores["prediction_error"] = scores["y_hat"] - scores["y_true"]

    if "anomaly_score" not in scores.columns and "prediction_error" in scores.columns:
        scores["anomaly_score"] = scores["prediction_error"].abs()

    # 3. Extraer top N vueltas
    logging.info(f"Seleccionando top {top_n} vueltas anómalas...")
    if "max_severity" in anomaly_by_lap.columns:
        from src.train.detect_anomalies import SEVERITY_RANK

        ordered_laps = anomaly_by_lap.assign(
            _severity_rank=anomaly_by_lap["max_severity"].map(SEVERITY_RANK).fillna(0)
        ).sort_values(["_severity_rank", "max_anomaly_score"], ascending=[False, False])
    else:
        ordered_laps = anomaly_by_lap.sort_values("max_anomaly_score", ascending=False)

    top_laps = ordered_laps.head(top_n).copy()

    # 4. Generar laps_index.json
    index_cols = [
        "LapUID",
        "Year",
        "GP",
        "Driver",
        "LapNumber",
        "max_anomaly_score",
        "mean_anomaly_score",
        "anomaly_count",
        "sample_count",
        "max_severity",
        "top_sample_in_lap",
    ]
    available_index_cols = [c for c in index_cols if c in top_laps.columns]
    laps_index_df = round_floats(top_laps[available_index_cols].copy())
    if (
        "anomaly_count" in laps_index_df.columns
        and "sample_count" in laps_index_df.columns
    ):
        laps_index_df["anomaly_rate"] = (
            laps_index_df["anomaly_count"] / laps_index_df["sample_count"]
        ).round(4)

    laps_index_list = clean_dataframe_for_json(laps_index_df)
    safe_json_dump(laps_index_list, output_dir / "laps_index.json")
    logging.info(f"laps_index.json guardado ({len(laps_index_list)} vueltas).")

    # 5. Generar global_state.json con artefactos nuevos
    kpis = export_data.calcular_kpis_globales(scores, thresholds, metadata)
    metrics_list = clean_dataframe_for_json(metrics_df) if not metrics_df.empty else []

    # Cargar Optuna params
    optuna_params_path = config.paths.artifacts_dir / "optuna_best_params.json"
    optuna_best_params = {}
    if optuna_params_path.exists():
        with open(optuna_params_path, "r", encoding="utf-8") as f:
            optuna_best_params = json.load(f)

    # Cargar SHAP global
    shap_global_list = []
    shap_global_path = config.paths.explainability_dir / "shap_global.parquet"
    if shap_global_path.exists():
        shap_global_df = export_data.cargar_shap_global()
        shap_global_list = clean_dataframe_for_json(shap_global_df)

    # Construir tabla de selección
    cv_results_path = config.paths.artifacts_dir / "cv_results.csv"
    model_selection = construir_tabla_seleccion_frontend(
        metrics_df, cv_results_path, optuna_best_params
    )

    global_state = {
        "export_date": datetime.datetime.now().isoformat(),
        "active_model": kpis.get("model_name", "unknown"),
        "total_analyzed_laps": len(anomaly_by_lap),
        "total_anomalous_samples": kpis.get("total_anomalies", 0),
        "total_samples": kpis.get("total_samples", 0),
        "thresholds": thresholds,
        "model_metrics": metrics_list,
        "model_selection": model_selection,
        "optuna_best_params": optuna_best_params,
        "shap_global": shap_global_list,
        "selection_policy": metadata.get("best_model_metric", "unknown"),
        "severities_available": ["normal", "warning", "high"],
        "manifest": {
            "laps_index": "laps_index.json",
            "laps_dir": "laps/",
        },
        "conventions": {
            "prediction_error": "y_hat - y_true",
            "anomaly_score": "abs(prediction_error)",
        },
    }
    safe_json_dump(global_state, output_dir / "global_state.json")
    logging.info("global_state.json guardado.")

    # 6. Procesar cada vuelta del top N
    exported_laps = 0
    total_samples_exported = 0
    shap_available = False
    ref_laps_found = 0

    # Pre-cargar shap_summary para saber si SHAP existe globalmente
    shap_summary = export_data.cargar_shap_summary()
    if shap_summary and shap_summary.get("status") != "skipped":
        shap_available = True

    # Cargamos el parquet SHAP local una sola vez y filtramos en memoria dentro del
    # bucle, en vez de releerlo entero por cada vuelta.
    shap_local_df = (
        export_data.cargar_shap_local_completo() if shap_available else pd.DataFrame()
    )

    logging.info("Extrayendo telemetría detallada por vuelta...")
    for i, row in top_laps.iterrows():
        lap_uid = str(row["LapUID"])
        top_sample = row.get("top_sample_in_lap")

        # Telemetría + scores
        lap_scores = scores.loc[scores["LapUID"].astype(str) == lap_uid].copy()
        telemetry = get_telemetry_for_react(lap_uid)
        if not telemetry.empty:
            telemetry = export_data.unir_telemetria_con_scores(telemetry, lap_scores)

        # Referencia: consumir inspected_summary en vez de recalcular
        ref_metadata = lookup_reference_metadata(lap_uid, inspected_summary)
        telemetry_ref = (
            get_telemetry_for_react(ref_metadata["LapUID"])
            if ref_metadata and ref_metadata.get("LapUID")
            else pd.DataFrame()
        )
        if not telemetry_ref.empty:
            telemetry_ref = export_data.unir_telemetria_con_scores(
                telemetry_ref, scores
            )
            ref_laps_found += 1

        # SHAP
        shap_local = []
        if shap_available and pd.notnull(top_sample):
            shap_df = export_data.filtrar_shap_local(
                shap_local_df, lap_uid, int(top_sample)
            )
            if not shap_df.empty:
                shap_df = round_floats(shap_df.head(10))  # Top 10 features
                shap_local = clean_dataframe_for_json(shap_df)

        # Reducir precisión de los dataframes
        telemetry = round_floats(telemetry)
        telemetry_ref = round_floats(telemetry_ref)

        lap_data = {
            "metadata": {
                "LapUID": lap_uid,
                "Year": row.get("Year"),
                "GP": row.get("GP"),
                "Driver": row.get("Driver"),
                "LapNumber": row.get("LapNumber"),
                "max_anomaly_score": row.get("max_anomaly_score"),
                "max_severity": row.get("max_severity"),
                "has_reference_lap": not telemetry_ref.empty,
            },
            "telemetry": clean_dataframe_for_json(telemetry),
            "reference_telemetry": clean_dataframe_for_json(telemetry_ref),
            "reference_metadata": ref_metadata,
            "selected_anomaly": {
                "SampleInLap": int(top_sample) if pd.notnull(top_sample) else None,
                "shap_local": shap_local,
            },
        }

        out_path = laps_dir / f"lap_{lap_uid}.json"
        safe_json_dump(lap_data, out_path)

        exported_laps += 1
        total_samples_exported += len(telemetry)

        if exported_laps % 20 == 0:
            logging.info(f"  Procesadas {exported_laps}/{top_n} vueltas...")

    # 7. Resumen final
    total_size_bytes = sum(
        f.stat().st_size for f in output_dir.rglob("*") if f.is_file()
    )
    total_size_mb = total_size_bytes / (1024 * 1024)

    logging.info("=" * 40)
    logging.info("EXPORTACIÓN FINALIZADA")
    logging.info("=" * 40)
    logging.info(f"Vueltas exportadas:      {exported_laps}")
    logging.info(f"Muestras de telemetría:  {total_samples_exported}")
    logging.info(f"Vueltas de referencia:   {ref_laps_found}")
    logging.info(f"SHAP local disponible:   {'Sí' if shap_available else 'No'}")
    logging.info(f"Directorio de salida:    {output_dir.resolve()}")
    logging.info(f"Tamaño total aproximado: {total_size_mb:.2f} MB")
    logging.info("=" * 40)
