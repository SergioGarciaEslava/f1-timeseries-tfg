"""Fase 4: anade variables TSFEL al dataset base y guarda el dataset final."""

from __future__ import annotations

import gc
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import tsfel

from src.config import config
from src.data._summary import escribir_resumen
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
from src.data.features import extraer_variables_tsfel_por_vuelta
from src.data.parquet_io import (
    _EscritorParquetPorBloques,
)
from src.utils import imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
GC_INTERVAL_LAPS = 200
WORKERS = min(6, __import__("os").cpu_count() or 4)
LAPS_PER_CHUNK = 5000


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
    """Construye el dataset final paralelizando TSFEL por chunks de vueltas."""
    imprimir_fase("PHASE 4 - BUILD FINAL DATASET (PARALLEL)")
    print(f"flow_version: {config.pipeline.flow_version}")
    print(
        f"Parametros: window_seconds={config.tsfel.window_seconds} | "
        f"step={config.tsfel.step} | sample_rate_hz={config.signal.sample_rate_hz} | "
        f"workers={WORKERS} | laps_per_chunk={LAPS_PER_CHUNK}"
    )

    if not BASE_DATASET_FILE.exists():
        print(f"No existe el dataset base: {BASE_DATASET_FILE}")
        return None

    selected_features = cargar_variables_tsfel_seleccionadas()
    n_selected = len(selected_features) if selected_features else None
    print(
        f"TSFEL features aplicadas: {n_selected if n_selected is not None else '(todas)'}"
    )

    all_lap_uids = (
        pd.read_parquet(BASE_DATASET_FILE, columns=["LapUID"])["LapUID"]
        .drop_duplicates()
        .tolist()
    )
    total_laps = len(all_lap_uids)
    print(f"Vueltas totales a procesar: {total_laps:,}")

    chunks = [
        all_lap_uids[i : i + LAPS_PER_CHUNK]
        for i in range(0, total_laps, LAPS_PER_CHUNK)
    ]
    print(f"Chunks: {len(chunks)} ({LAPS_PER_CHUNK} vueltas/chunk)")

    temp_dir = config.paths.processed_data_dir / "_tsfel_temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    processed_laps = 0
    column_count = 0

    try:
        if WORKERS > 1 and total_laps > LAPS_PER_CHUNK:
            processed_laps = _procesar_paralelo(
                chunks=chunks,
                temp_dir=temp_dir,
                selected_features=selected_features,
                n_selected=n_selected,
                total_laps=total_laps,
            )
        else:
            processed_laps = _procesar_secuencial(
                selected_features=selected_features,
            )
    except Exception:
        _limpiar_temporales(temp_dir)
        raise

    if processed_laps == 0:
        _limpiar_temporales(temp_dir)
        print("No hay vueltas disponibles para construir el dataset final.")
        return None

    print(f"Concatenando {len(list(temp_dir.glob('chunk_*.parquet')))} chunks...")
    _concatenar_chunks(temp_dir, FINAL_DATASET_FILE)
    _limpiar_temporales(temp_dir)

    print(f"Dataset final guardado en: {FINAL_DATASET_FILE}")

    final_columns = pq.ParquetFile(FINAL_DATASET_FILE).schema.names
    base_columns = pq.ParquetFile(BASE_DATASET_FILE).schema.names
    n_tsfel_columns = max(0, len(final_columns) - len(base_columns))
    column_count = len(final_columns)

    total_rows = pq.ParquetFile(FINAL_DATASET_FILE).metadata.num_rows
    print(f"Filas: {total_rows:,} | Columnas: {column_count}")

    summary_path = config.paths.artifacts_dir / "final_dataset_summary.json"
    escribir_resumen(
        summary_path,
        phase="build_final",
        scopes=["signal", "tsfel"],
        body={
            "rows": int(total_rows),
            "laps_processed": processed_laps,
            "n_columns": column_count,
            "n_tsfel_columns": n_tsfel_columns,
            "tsfel_features_applied": selected_features if selected_features else "all",
            "workers": WORKERS,
            "laps_per_chunk": LAPS_PER_CHUNK,
        },
    )
    print(f"Resumen guardado: {summary_path}")
    return FINAL_DATASET_FILE


def _procesar_paralelo(
    chunks: list[list[str]],
    temp_dir: Path,
    selected_features: list[str] | None,
    n_selected: int | None,
    total_laps: int,
) -> int:
    """Procesa chunks de vueltas en paralelo."""
    tsfel_config = tsfel.get_features_by_domain("statistical")
    completed = 0
    total_processed = 0

    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        futures = {}
        for i, chunk in enumerate(chunks):
            chunk_id = i + 1
            output_file = temp_dir / f"chunk_{chunk_id:04d}.parquet"
            future = executor.submit(
                _procesar_chunk,
                chunk,
                str(BASE_DATASET_FILE),
                str(output_file),
                selected_features,
                tsfel_config,
            )
            futures[future] = (chunk_id, len(chunk))

        for future in as_completed(futures):
            chunk_id, chunk_size = futures[future]
            try:
                _, n_laps = future.result()
                total_processed += n_laps
                completed += 1
                print(
                    f"  Chunk {chunk_id}/{len(chunks)} listo "
                    f"({completed}/{len(chunks)} completados, "
                    f"~{total_processed:,}/{total_laps:,} vueltas)"
                )
            except Exception as e:
                print(f"  Chunk {chunk_id} fallo: {e}")

    return total_processed


def _procesar_secuencial(
    selected_features: list[str] | None,
) -> int:
    """Procesa todas las vueltas secuencialmente (fallback para pocas vueltas)."""
    from src.data.parquet_io import _iterar_vueltas_desde_parquet

    tsfel_config = tsfel.get_features_by_domain("statistical")
    writer = _EscritorParquetPorBloques(FINAL_DATASET_FILE)
    processed_laps = 0

    try:
        for lap_index, (lap_uid, lap_data) in enumerate(
            _iterar_vueltas_desde_parquet(BASE_DATASET_FILE), start=1
        ):
            try:
                final_lap_data = construir_datos_finales_vuelta(
                    lap_data, selected_features, tsfel_config
                )
            except Exception as error:
                print(f"  Vuelta {lap_uid} descartada en fase 4 (TSFEL: {error})")
                continue

            writer.escribir(final_lap_data)
            processed_laps += 1

            if lap_index % 20 == 0:
                print(f"  Vueltas procesadas: {lap_index}")
            if lap_index % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if not writer.finalizar():
            return 0
    except Exception:
        writer.descartar()
        raise

    return processed_laps


def _procesar_chunk(
    lap_uids: list[str],
    base_file: str,
    output_file: str,
    selected_features: list[str] | None,
    tsfel_config: dict,
) -> tuple[str, int]:
    """Worker: procesa un chunk de vueltas y escribe a parquet temporal."""
    writer = _EscritorParquetPorBloques(Path(output_file))
    n_laps = 0

    try:
        lap_data = pd.read_parquet(
            base_file,
            filters=[("LapUID", "in", lap_uids)],
        )
    except Exception:
        lap_data = pd.DataFrame()

    if lap_data.empty:
        writer.finalizar()
        return output_file, 0

    for lap_uid, group in lap_data.groupby("LapUID", sort=False):
        try:
            final_lap = construir_datos_finales_vuelta(
                group, selected_features, tsfel_config
            )
            writer.escribir(final_lap)
            n_laps += 1
        except Exception:
            pass

    writer.finalizar()
    return output_file, n_laps


def _concatenar_chunks(temp_dir: Path, output_file: Path) -> None:
    """Concatena los parquets temporales en el archivo final sin cargar todo en RAM."""
    chunk_files = sorted(temp_dir.glob("chunk_*.parquet"))
    if not chunk_files:
        return

    schema = pq.ParquetFile(str(chunk_files[0])).schema_arrow

    with pq.ParquetWriter(str(output_file), schema) as writer:
        for chunk_file in chunk_files:
            pf = pq.ParquetFile(str(chunk_file))
            for rg_idx in range(pf.metadata.num_row_groups):
                writer.write_table(pf.read_row_group(rg_idx))


def _limpiar_temporales(temp_dir: Path) -> None:
    """Elimina los archivos temporales generados por los workers."""
    for chunk_file in temp_dir.glob("chunk_*.parquet"):
        try:
            chunk_file.unlink()
        except OSError:
            pass
    try:
        if temp_dir.exists() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    construir_dataset_final()
