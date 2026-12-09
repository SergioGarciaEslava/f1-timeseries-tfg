"""Fase 4: anade variables TSFEL al dataset base y guarda el dataset final."""

from __future__ import annotations

import gc
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import tsfel

from src.config import config
from src.data._summary import escribir_resumen
from src.data.cleaning import normalizar_tipos_y_valores_faltantes
from src.data.features import extraer_variables_tsfel_por_vuelta
from src.data.parquet_io import (
    EscritorParquetPorBloques,
    iterar_vueltas_desde_parquet,
)
from src.utils import imprimir_fase

BASE_DATASET_FILE = config.paths.interim_data_dir / "base_dataset.parquet"
FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
GC_INTERVAL_LAPS = 200
LAPS_PER_CHUNK = 20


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
    if selected_features is not None and len(selected_features) == 0:
        return normalizar_tipos_y_valores_faltantes(lap_data_sorted)
    tsfel_data = extraer_variables_tsfel_por_vuelta(
        lap_data_sorted,
        selected_features=selected_features,
        feature_config=tsfel_config,
    )
    if tsfel_data.empty:
        return pd.DataFrame()
    lap_with_tsfel = lap_data_sorted.join(tsfel_data, how="inner")
    return normalizar_tipos_y_valores_faltantes(lap_with_tsfel)


def construir_dataset_final() -> Path | None:
    """Construye el dataset final y lo guarda por bloques en parquet."""
    parallel_workers = max(0, config.pipeline.parallel_workers)
    use_parallel = parallel_workers > 1
    phase_mode = "PARALLEL" if use_parallel else "SEQUENTIAL"

    imprimir_fase(f"PHASE 4 - BUILD FINAL DATASET ({phase_mode})")
    print(
        f"Parametros: window_meters={config.tsfel.window_meters} | "
        f"step={config.tsfel.step} | grid_step_meters={config.signal.grid_step_meters} | "
        f"parallel_workers={parallel_workers} | laps_per_chunk={LAPS_PER_CHUNK}"
    )

    if not BASE_DATASET_FILE.exists():
        print(f"No existe el dataset base: {BASE_DATASET_FILE}")
        return None

    selected_features = cargar_variables_tsfel_seleccionadas()
    n_selected = len(selected_features) if selected_features is not None else None
    print(
        f"TSFEL features aplicadas: {n_selected if n_selected is not None else '(todas)'}"
    )

    processed_laps = 0
    column_count = 0
    actual_workers = 0

    if use_parallel:
        print("Leyendo dataset base por chunks de vueltas para limitar memoria...")
        total_laps = _contar_vueltas_desde_parquet(BASE_DATASET_FILE)
        print(f"Vueltas totales a procesar: {total_laps:,}")

        total_chunks = (total_laps + LAPS_PER_CHUNK - 1) // LAPS_PER_CHUNK
        print(f"Chunks: {total_chunks} ({LAPS_PER_CHUNK} vueltas/chunk)")

        temp_dir = config.paths.processed_data_dir / "_tsfel_temp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            processed_laps = _procesar_paralelo(
                base_file=BASE_DATASET_FILE,
                temp_dir=temp_dir,
                selected_features=selected_features,
                total_laps=total_laps,
                total_chunks=total_chunks,
                parallel_workers=parallel_workers,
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
        actual_workers = parallel_workers
    else:
        print("Anadiendo TSFEL vuelta a vuelta...")
        processed_laps = _procesar_secuencial(
            selected_features=selected_features,
        )

    if processed_laps == 0:
        print("No hay vueltas disponibles para construir el dataset final.")
        return None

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
            "tsfel_features_applied": (
                selected_features if selected_features is not None else "all"
            ),
            "parallel_workers": actual_workers,
            "laps_per_chunk": LAPS_PER_CHUNK,
        },
    )
    print(f"Resumen guardado: {summary_path}")
    return FINAL_DATASET_FILE


def _procesar_paralelo(
    base_file: Path,
    temp_dir: Path,
    selected_features: list[str] | None,
    total_laps: int,
    total_chunks: int,
    parallel_workers: int,
) -> int:
    """Procesa chunks de vueltas en paralelo."""
    tsfel_config = tsfel.get_features_by_domain("statistical")
    completed = 0
    total_processed = 0
    mp_context = multiprocessing.get_context("spawn")

    def submit_chunk(
        executor,
        chunk_id: int,
        chunk: list[str],
        chunk_data: pd.DataFrame,
    ):
        output_file = temp_dir / f"chunk_{chunk_id:04d}.parquet"
        future = executor.submit(
            _procesar_chunk,
            chunk,
            chunk_data,
            str(output_file),
            selected_features,
            tsfel_config,
        )
        return future, (chunk_id, len(chunk))

    with ProcessPoolExecutor(
        max_workers=parallel_workers,
        mp_context=mp_context,
    ) as executor:
        futures = {}
        chunk_iter = _iterar_chunks_vueltas_desde_parquet(
            base_file,
            laps_per_chunk=LAPS_PER_CHUNK,
        )

        for chunk_id, chunk, chunk_data in chunk_iter:
            future, metadata = submit_chunk(executor, chunk_id, chunk, chunk_data)
            futures[future] = metadata
            if len(futures) >= parallel_workers:
                break

        while futures:
            for future in as_completed(futures):
                break
            chunk_id, _chunk_size = futures[future]
            del futures[future]
            try:
                _, n_laps = future.result()
                total_processed += n_laps
                completed += 1
                print(
                    f"  Chunk {chunk_id}/{total_chunks} listo "
                    f"({completed}/{total_chunks} completados, "
                    f"~{total_processed:,}/{total_laps:,} vueltas)"
                )
            except Exception as e:
                raise RuntimeError(f"Chunk {chunk_id} fallo en fase 4") from e

            try:
                next_chunk_id, next_chunk, next_chunk_data = next(chunk_iter)
            except StopIteration:
                continue
            next_future, metadata = submit_chunk(
                executor, next_chunk_id, next_chunk, next_chunk_data
            )
            futures[next_future] = metadata

    return total_processed


def _contar_vueltas_desde_parquet(parquet_file: Path) -> int:
    """Cuenta vueltas completas leyendo solo la columna LapUID por lotes."""
    parquet = pq.ParquetFile(parquet_file)
    total_laps = 0
    current_lap_uid = None

    for batch in parquet.iter_batches(
        batch_size=50_000,
        columns=["LapUID"],
    ):
        lap_uids = batch.column(0).to_pylist()
        for lap_uid in lap_uids:
            if current_lap_uid is None or lap_uid != current_lap_uid:
                total_laps += 1
                current_lap_uid = lap_uid

    return total_laps


def _iterar_chunks_vueltas_desde_parquet(
    parquet_file: Path,
    laps_per_chunk: int,
):
    """Genera chunks acotados de vueltas completas desde parquet."""
    if laps_per_chunk <= 0:
        raise ValueError("laps_per_chunk debe ser mayor que cero")

    chunk_id = 1
    chunk_lap_uids: list[str] = []
    chunk_lap_data: list[pd.DataFrame] = []

    for lap_uid, lap_data in iterar_vueltas_desde_parquet(parquet_file):
        chunk_lap_uids.append(lap_uid)
        chunk_lap_data.append(lap_data)

        if len(chunk_lap_uids) < laps_per_chunk:
            continue

        yield chunk_id, chunk_lap_uids, pd.concat(
            chunk_lap_data,
            ignore_index=True,
        )
        chunk_id += 1
        chunk_lap_uids = []
        chunk_lap_data = []
        gc.collect()

    if chunk_lap_uids:
        yield chunk_id, chunk_lap_uids, pd.concat(
            chunk_lap_data,
            ignore_index=True,
        )


def _procesar_secuencial(
    selected_features: list[str] | None,
) -> int:
    """Procesa todas las vueltas secuencialmente (fallback para pocas vueltas)."""
    tsfel_config = tsfel.get_features_by_domain("statistical")
    writer = EscritorParquetPorBloques(FINAL_DATASET_FILE)
    processed_laps = 0

    try:
        for lap_index, (lap_uid, lap_data) in enumerate(
            iterar_vueltas_desde_parquet(BASE_DATASET_FILE), start=1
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
    lap_data: pd.DataFrame,
    output_file: str,
    selected_features: list[str] | None,
    tsfel_config: dict,
) -> tuple[str, int]:
    """Worker: procesa un chunk de vueltas y escribe a parquet temporal."""
    writer = EscritorParquetPorBloques(Path(output_file))
    n_laps = 0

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
        except Exception as error:
            print(f"  Vuelta {lap_uid} descartada en fase 4 (TSFEL: {error})")
            continue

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
