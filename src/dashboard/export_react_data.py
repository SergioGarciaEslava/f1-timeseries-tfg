"""Exportador de datos estáticos para el frontend React + Vite.

Lee los artefactos generados por el pipeline y extrae JSONs ligeros
que el navegador pueda consumir sin backend.
"""

import argparse
import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.config import config
from src.dashboard import data as st_data

# Configurar logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Columnas adicionales que podríamos querer para React que no estaban en st_data.TELEMETRY_COLUMNS
REACT_TELEMETRY_COLUMNS = st_data.TELEMETRY_COLUMNS + ["nGear", "DRS"]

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

def get_reference_telemetry_for_react(lap_uid: str, anomaly_by_lap: pd.DataFrame) -> pd.DataFrame:
    """Carga telemetría extendida de la vuelta de referencia."""
    if not lap_uid or anomaly_by_lap.empty:
        return pd.DataFrame()

    lap_info = anomaly_by_lap.loc[anomaly_by_lap["LapUID"].astype(str) == str(lap_uid)]
    if lap_info.empty:
        return pd.DataFrame()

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
        return pd.DataFrame()

    from src.train.detect_anomalies import SEVERITY_RANK
    candidates["_severity_rank"] = (
        candidates["max_severity"].map(SEVERITY_RANK).fillna(2)
    )
    candidates = candidates.sort_values(
        ["_severity_rank", "mean_anomaly_score"], ascending=[True, True]
    )

    ref_lap_uid = str(candidates.iloc[0]["LapUID"])
    return get_telemetry_for_react(ref_lap_uid)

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
    # Reemplazar NaN y NaT con None para que json.dump genere null válido
    df_clean = df.where(pd.notnull(df), None)
    return df_clean.to_dict(orient="records")

def export_react_data(top_n: int, output_dir: Path) -> None:
    logging.info("Iniciando exportación de datos para React...")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    laps_dir = output_dir / "laps"
    laps_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validar artefactos esenciales
    anomaly_scores_path = config.paths.anomaly_dir / "anomaly_scores.parquet"
    anomaly_by_lap_path = config.paths.anomaly_dir / "anomaly_by_lap.parquet"
    final_dataset_path = config.paths.processed_data_dir / "final_dataset.parquet"

    missing = []
    if not anomaly_scores_path.exists(): missing.append("anomaly_scores.parquet")
    if not anomaly_by_lap_path.exists(): missing.append("anomaly_by_lap.parquet")
    if not final_dataset_path.exists(): missing.append("final_dataset.parquet")

    if missing:
        logging.error(f"Faltan artefactos esenciales: {', '.join(missing)}")
        logging.error("Asegúrate de haber ejecutado el pipeline antes de exportar.")
        return

    # 2. Cargar datos base
    logging.info("Cargando artefactos base...")
    thresholds = st_data.cargar_thresholds()
    scores = st_data.cargar_anomaly_scores()
    anomaly_by_lap = st_data.cargar_anomaly_by_lap()
    metrics_df = st_data.cargar_model_metrics()
    metadata = st_data.cargar_model_metadata()

    # Resolver prediction_error si no existe (convención: y_hat - y_true)
    if "prediction_error" not in scores.columns and "signed_residual" in scores.columns:
        scores["prediction_error"] = scores["signed_residual"]
    elif "prediction_error" not in scores.columns and {"y_true", "y_hat"} <= set(scores.columns):
        scores["prediction_error"] = scores["y_hat"] - scores["y_true"]
    
    if "anomaly_score" not in scores.columns and "prediction_error" in scores.columns:
        scores["anomaly_score"] = scores["prediction_error"].abs()

    # 3. Extraer top N vueltas
    logging.info(f"Seleccionando top {top_n} vueltas anómalas...")
    if "max_severity" in anomaly_by_lap.columns:
        from src.train.detect_anomalies import SEVERITY_RANK
        # Ordenamos por severidad y luego score
        ordered_laps = anomaly_by_lap.assign(
            _severity_rank=anomaly_by_lap["max_severity"].map(SEVERITY_RANK).fillna(0)
        ).sort_values(["_severity_rank", "max_anomaly_score"], ascending=[False, False])
    else:
        ordered_laps = anomaly_by_lap.sort_values("max_anomaly_score", ascending=False)

    top_laps = ordered_laps.head(top_n).copy()
    
    # 4. Generar laps_index.json
    index_cols = [
        "LapUID", "Year", "GP", "Driver", "LapNumber", 
        "max_anomaly_score", "mean_anomaly_score", 
        "anomaly_count", "sample_count", "max_severity", 
        "top_sample_in_lap"
    ]
    # Intentar derivar top_sample_distance si es posible (simplificado o dejar nulo por ahora)
    available_index_cols = [c for c in index_cols if c in top_laps.columns]
    laps_index_df = round_floats(top_laps[available_index_cols].copy())
    if "anomaly_count" in laps_index_df.columns and "sample_count" in laps_index_df.columns:
        laps_index_df["anomaly_rate"] = (laps_index_df["anomaly_count"] / laps_index_df["sample_count"]).round(4)
        
    laps_index_list = clean_dataframe_for_json(laps_index_df)
    safe_json_dump(laps_index_list, output_dir / "laps_index.json")
    logging.info(f"laps_index.json guardado ({len(laps_index_list)} vueltas).")

    # 5. Generar global_state.json
    kpis = st_data.calcular_kpis_globales(scores, thresholds, metadata)
    metrics_list = clean_dataframe_for_json(metrics_df) if not metrics_df.empty else []
    
    global_state = {
        "export_date": datetime.datetime.now().isoformat(),
        "active_model": kpis.get("model_name", "unknown"),
        "total_analyzed_laps": len(anomaly_by_lap),
        "total_anomalous_samples": kpis.get("total_anomalies", 0),
        "total_samples": kpis.get("total_samples", 0),
        "thresholds": thresholds,
        "model_metrics": metrics_list,
        "severities_available": ["normal", "warning", "high"],
        "manifest": {
            "laps_index": "laps_index.json",
            "laps_dir": "laps/"
        },
        "conventions": {
            "prediction_error": "y_hat - y_true",
            "anomaly_score": "abs(prediction_error)"
        }
    }
    safe_json_dump(global_state, output_dir / "global_state.json")
    logging.info("global_state.json guardado.")

    # 6. Procesar cada vuelta del top N
    exported_laps = 0
    total_samples_exported = 0
    shap_available = False
    ref_laps_found = 0
    
    # Pre-cargar shap_summary para saber si SHAP existe globalmente
    shap_summary = st_data.cargar_shap_summary()
    if shap_summary and shap_summary.get("status") != "skipped":
        shap_available = True

    logging.info("Extrayendo telemetría detallada por vuelta...")
    for i, row in top_laps.iterrows():
        lap_uid = str(row["LapUID"])
        top_sample = row.get("top_sample_in_lap")

        # Telemetría + scores
        lap_scores = scores.loc[scores["LapUID"].astype(str) == lap_uid].copy()
        telemetry = get_telemetry_for_react(lap_uid)
        if not telemetry.empty:
            telemetry = st_data.unir_telemetria_con_scores(telemetry, lap_scores)

        # Referencia
        telemetry_ref = get_reference_telemetry_for_react(lap_uid, anomaly_by_lap)
        if not telemetry_ref.empty:
            telemetry_ref = st_data.unir_telemetria_con_scores(telemetry_ref, scores)
            ref_laps_found += 1

        # SHAP
        shap_local = []
        if shap_available and pd.notnull(top_sample):
            shap_df = st_data.cargar_shap_local(lap_uid, int(top_sample))
            if not shap_df.empty:
                shap_df = round_floats(shap_df.head(10)) # Top 10 features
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
                "has_reference_lap": not telemetry_ref.empty
            },
            "telemetry": clean_dataframe_for_json(telemetry),
            "reference_telemetry": clean_dataframe_for_json(telemetry_ref),
            "selected_anomaly": {
                "SampleInLap": int(top_sample) if pd.notnull(top_sample) else None,
                "shap_local": shap_local
            }
        }
        
        out_path = laps_dir / f"lap_{lap_uid}.json"
        safe_json_dump(lap_data, out_path)
        
        exported_laps += 1
        total_samples_exported += len(telemetry)
        
        if exported_laps % 20 == 0:
            logging.info(f"  Procesadas {exported_laps}/{top_n} vueltas...")

    # 7. Resumen final
    # Calcular tamaño en disco
    total_size_bytes = sum(f.stat().st_size for f in output_dir.rglob('*') if f.is_file())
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exporta datos del dashboard para React.")
    parser.add_argument("--top-n", type=int, default=100, help="Número máximo de vueltas a exportar.")
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="frontend/public/data", 
        help="Directorio donde se generarán los JSON."
    )
    args = parser.parse_args()
    
    export_react_data(top_n=args.top_n, output_dir=Path(args.output_dir))
