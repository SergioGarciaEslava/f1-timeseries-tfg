"""Fase 4: anade variables TSFEL al dataset base y guarda el dataset final."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import tsfel

from src.config import config
from src.data._summary import escribir_resumen
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
from src.data.features import extraer_variables_tsfel_por_vuelta
from src.data.parquet_io import (
    _EscritorParquetPorBloques,
    _iterar_vueltas_desde_parquet,
)
from src.utils import imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
GC_INTERVAL_LAPS = 200


def cargar_variables_tsfel_seleccionadas() -> list[str] | None:
    """Carga la lista de variables TSFEL seleccionadas si existe."""
    if not SELECTED_TSFEL_FILE.exists():
        print(
            "No existe selected_tsfel_features.json. Se usaran todas las variables TSFEL."
        )
        return None

    with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as file:
        selected_features = json.load(file)

    if not isinstance(selected_features, list):
        return None

    print(f"Usando {len(selected_features)} variables TSFEL seleccionadas")
    return selected_features


def construir_datos_finales_vuelta(
    lap_data: pd.DataFrame,
    selected_features: list[str] | None,
    tsfel_config: dict,
) -> pd.DataFrame:
    """Anade TSFEL a una vuelta del dataset base."""
    lap_data_sorted = lap_data.sort_values("SampleInLap").reset_index(drop=True)
    tsfel_data = extraer_variables_tsfel_por_vuelta(
        lap_data_sorted,
        selected_features=selected_features,
        feature_config=tsfel_config,
    )
    lap_with_tsfel = lap_data_sorted.join(tsfel_data, how="left")
    return normalizar_tipos_y_valores_faltantes(lap_with_tsfel)


def construir_dataset_final() -> Path | None:
    """Construye el dataset final y lo guarda por bloques en parquet."""
    imprimir_fase("PHASE 4 - BUILD FINAL DATASET")
    print(f"flow_version: {config.FLOW_VERSION}")
    print(
        f"Parametros: window_seconds={config.tsfel.window_seconds} | "
        f"step={config.tsfel.step} | sample_rate_hz={config.signal.sample_rate_hz}"
    )

    if not BASE_DATASET_FILE.exists():
        print(f"No existe el dataset base: {BASE_DATASET_FILE}")
        return None

    selected_features = cargar_variables_tsfel_seleccionadas()
    n_selected = len(selected_features) if selected_features else None
    print(
        f"TSFEL features aplicadas: {n_selected if n_selected is not None else '(todas)'}"
    )
    tsfel_config = tsfel.get_features_by_domain("statistical")
    writer = _EscritorParquetPorBloques(FINAL_DATASET_FILE)

    processed_laps = 0
    column_count = 0
    print("Anadiendo TSFEL vuelta a vuelta...")

    try:
        for lap_index, (lap_uid, lap_data) in enumerate(
            _iterar_vueltas_desde_parquet(BASE_DATASET_FILE), start=1
        ):
            try:
                final_lap_data = construir_datos_finales_vuelta(
                    lap_data,
                    selected_features=selected_features,
                    tsfel_config=tsfel_config,
                )
            except Exception as error:
                print(f"  Vuelta {lap_uid} descartada en fase 4 (TSFEL: {error})")
                continue

            writer.escribir(final_lap_data)
            processed_laps += 1
            column_count = len(final_lap_data.columns)

            if lap_index % 20 == 0:
                print(f"  Vueltas procesadas: {lap_index}")
            if lap_index % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if processed_laps == 0 or not writer.finalizar():
            print("No hay vueltas disponibles para construir el dataset final.")
            return None
    except Exception:
        writer.descartar()
        raise

    print(f"Dataset final guardado en: {FINAL_DATASET_FILE}")
    print(f"Filas: {writer.rows_written:,} | Columnas: {column_count}")
    final_columns: list[str] = []
    if FINAL_DATASET_FILE.exists():
        sample = pd.read_parquet(FINAL_DATASET_FILE).head(1)
        final_columns = sample.columns.tolist()

    base_columns: list[str] = []
    if BASE_DATASET_FILE.exists():
        base_sample = pd.read_parquet(BASE_DATASET_FILE).head(1)
        base_columns = base_sample.columns.tolist()

    n_tsfel_columns = max(0, len(final_columns) - len(base_columns))
    summary_path = config.paths.artifacts_dir / "final_dataset_summary.json"
    escribir_resumen(
        summary_path,
        phase="build_final",
        scopes=["signal", "tsfel"],
        body={
            "rows": writer.rows_written,
            "laps_processed": processed_laps,
            "n_columns": len(final_columns),
            "n_tsfel_columns": n_tsfel_columns,
            "tsfel_features_applied": selected_features if selected_features else "all",
        },
    )
    print(f"Resumen guardado: {summary_path}")
    return FINAL_DATASET_FILE


if __name__ == "__main__":
    construir_dataset_final()
