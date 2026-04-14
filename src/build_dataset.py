"""Constructores de datasets para la fase 2 y la fase 4."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tsfel

from src import config
from src.data_pipeline import (
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
    anadir_columna_objetivo,
    extraer_variables_tsfel_por_vuelta,
)
from src.utils import asegurar_directorios, listar_archivos_parquet, imprimir_fase

BASE_DATASET_FILE = config.INTERIM_DATA_DIR / "base_dataset.parquet"
FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
SELECTED_TSFEL_FILE = config.FEATURE_SELECTION_DIR / "selected_tsfel_features.json"
PARQUET_READ_BATCH_ROWS = 50_000
PARQUET_WRITE_BATCH_ROWS = 25_000
GC_INTERVAL_LAPS = 200


class _EscritorParquetPorBloques:
    """Escribe parquet por bloques para no retener todo el dataset en memoria."""

    def __init__(self, output_file: Path, target_rows: int = PARQUET_WRITE_BATCH_ROWS):
        """Inicializa la instancia con la configuracion minima que necesita para trabajar.

        Recibe:
            output_file: Ruta asociada a `output_file`.
            target_rows: Numero objetivo de filas que se quiere aproximar.

        Devuelve:
            No devuelve ningun valor. Deja preparada la instancia para escribir parquet por bloques.
        """
        self.output_file = output_file
        self.temp_file = output_file.with_name(
            f"{output_file.stem}.tmp{output_file.suffix}"
        )
        self.writer: pq.ParquetWriter | None = None
        self.rows_written = 0
        self.target_rows = target_rows
        self.pending_chunks: list[pd.DataFrame] = []
        self.pending_rows = 0

    def _volcar_pendiente(self) -> None:
        """Vuelca a disco los bloques acumulados.

        Recibe:
            Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

        Devuelve:
            No devuelve ningun valor.
        """
        if not self.pending_chunks:
            return

        asegurar_directorios([self.output_file.parent])
        if len(self.pending_chunks) == 1:
            combined_chunk = self.pending_chunks[0]
        else:
            combined_chunk = pd.concat(self.pending_chunks, ignore_index=True)

        table = pa.Table.from_pandas(combined_chunk, preserve_index=False)

        if self.writer is None:
            if self.temp_file.exists():
                self.temp_file.unlink()
            self.writer = pq.ParquetWriter(self.temp_file, table.schema)

        self.writer.write_table(table)
        self.rows_written += len(combined_chunk)
        self.pending_chunks = []
        self.pending_rows = 0

    def escribir(self, data: pd.DataFrame) -> None:
        """Anade un bloque al buffer de escritura.

        Recibe:
            data: DataFrame con los datos que se quieren procesar.

        Devuelve:
            No devuelve ningun valor.
        """
        if data.empty:
            return

        self.pending_chunks.append(data)
        self.pending_rows += len(data)

        if self.pending_rows >= self.target_rows:
            self._volcar_pendiente()

    def finalizar(self) -> bool:
        """Cierra el writer y promociona el temporal a salida final.

        Recibe:
            Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

        Devuelve:
            Un valor booleano con el resultado.
        """
        self._volcar_pendiente()

        if self.writer is None:
            if self.temp_file.exists():
                self.temp_file.unlink()
            return False

        self.writer.close()
        self.temp_file.replace(self.output_file)
        self.writer = None
        return True

    def descartar(self) -> None:
        """Limpia el estado parcial si ocurre un error.

        Recibe:
            Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

        Devuelve:
            No devuelve ningun valor.
        """
        self.pending_chunks = []
        self.pending_rows = 0

        if self.writer is not None:
            self.writer.close()
            self.writer = None

        if self.temp_file.exists():
            self.temp_file.unlink()


def _combinar_partes_vuelta(lap_parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Une fragmentos de una misma vuelta leidos en varios lotes parquet.

    Recibe:
        lap_parts: Lista de fragmentos que pertenecen a la misma vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if len(lap_parts) == 1:
        return lap_parts[0].reset_index(drop=True)

    return pd.concat(lap_parts, ignore_index=True)


def _iterar_vueltas_desde_parquet(parquet_file: Path):
    """Devuelve vueltas completas aunque el parquet se lea por lotes.

    Recibe:
        parquet_file: Ruta del parquet que se va a leer por bloques.

    Devuelve:
        El resultado calculado por la funcion.
    """
    parquet = pq.ParquetFile(parquet_file)
    current_lap_uid = None
    current_lap_parts: list[pd.DataFrame] = []

    for batch in parquet.iter_batches(batch_size=PARQUET_READ_BATCH_ROWS):
        batch_data = batch.to_pandas()
        if batch_data.empty:
            continue

        for lap_uid, lap_data in batch_data.groupby("LapUID", sort=False):
            if current_lap_uid is None:
                current_lap_uid = lap_uid
                current_lap_parts = [lap_data.copy()]
                continue

            if lap_uid == current_lap_uid:
                current_lap_parts.append(lap_data.copy())
                continue

            yield current_lap_uid, _combinar_partes_vuelta(current_lap_parts)
            current_lap_uid = lap_uid
            current_lap_parts = [lap_data.copy()]

    if current_lap_uid is not None:
        yield current_lap_uid, _combinar_partes_vuelta(current_lap_parts)


def normalizar_serie_binaria(series: pd.Series) -> pd.Series:
    """Normaliza una serie binaria admitiendo texto, booleanos, numeros y nulos.

    Recibe:
        series: Serie que se quiere normalizar o transformar.

    Devuelve:
        Una `Series` con el resultado calculado.
    """
    text_map = {
        "1": 1,
        "true": 1,
        "yes": 1,
        "y": 1,
        "t": 1,
        "0": 0,
        "false": 0,
        "no": 0,
        "n": 0,
        "f": 0,
        "": 0,
    }

    text_values = series.astype("string").str.strip().str.lower()
    mapped_values = text_values.map(text_map)

    numeric_values = pd.to_numeric(series, errors="coerce")
    fallback_values = (numeric_values.fillna(0) != 0).astype("int8")

    return mapped_values.fillna(fallback_values).astype("int8")


def normalizar_tipos_y_valores_faltantes(data: pd.DataFrame) -> pd.DataFrame:
    """Rellena ausentes sin mezclar tipos incompatibles.

    Recibe:
        data: DataFrame con los datos que se quieren procesar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    normalized_data = data.copy().ffill()

    if "Rainfall" in normalized_data.columns:
        normalized_data["Rainfall"] = normalizar_serie_binaria(
            normalized_data["Rainfall"]
        )

    numeric_columns = normalized_data.select_dtypes(include=["number"]).columns
    if len(numeric_columns) > 0:
        normalized_data[numeric_columns] = normalized_data[numeric_columns].fillna(0)

    object_columns = normalized_data.select_dtypes(include=["object"]).columns
    for column_name in object_columns:
        normalized_data[column_name] = normalized_data[column_name].fillna("Unknown")

    bool_columns = normalized_data.select_dtypes(include=["bool"]).columns
    for column_name in bool_columns:
        normalized_data[column_name] = (
            normalized_data[column_name].fillna(False).astype("int8")
        )

    return normalized_data


def construir_datos_base_vuelta(lap_data: pd.DataFrame) -> pd.DataFrame:
    """Construye target y variables derivadas para una vuelta.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    lap_data_sorted = lap_data.sort_values("SampleInLap").copy()

    lap_with_target = anadir_columna_objetivo(
        lap_data_sorted,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        target_seconds=config.TARGET_SECONDS,
    )
    lap_with_physics = anadir_variables_fisicas(
        lap_with_target,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
    )
    lap_with_rolling = anadir_variables_ventana_movil(
        lap_with_physics,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        window_seconds=config.ROLLING_WINDOW_SECONDS,
    )

    lap_ready = lap_with_rolling.dropna(subset=[config.TARGET_COLUMN])
    return normalizar_tipos_y_valores_faltantes(lap_ready)


def procesar_archivo_raw(raw_file: Path, writer: _EscritorParquetPorBloques) -> int:
    """Procesa un parquet raw y escribe las vueltas validas en el writer.

    Recibe:
        raw_file: Ruta del fichero raw que se va a procesar.
        writer: Escritor incremental que persiste el dataset en parquet.

    Devuelve:
        Un entero con el resultado.
    """
    processed_laps = 0
    raw_data = pd.read_parquet(raw_file)

    for lap_uid, lap_data in raw_data.groupby("LapUID", sort=False):
        if lap_data.empty:
            continue

        try:
            processed_lap = construir_datos_base_vuelta(lap_data)
        except Exception as error:
            print(f"  Vuelta {lap_uid} descartada ({error})")
            continue

        if processed_lap.empty:
            continue

        writer.escribir(processed_lap)
        processed_laps += 1

    return processed_laps


def construir_dataset_base() -> Path | None:
    """Construye el dataset base y lo guarda por bloques en parquet.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        La ruta generada o utilizada por la funcion o `None` si no hay resultado.
    """
    imprimir_fase("PHASE 2 - BUILD BASE DATASET")

    raw_files = listar_archivos_parquet(config.RAW_DATA_DIR)
    if not raw_files:
        print(f"No se encontraron parquet raw en {config.RAW_DATA_DIR}")
        return None

    writer = _EscritorParquetPorBloques(BASE_DATASET_FILE)
    total_processed_laps = 0

    try:
        for raw_file in raw_files:
            print(f"Procesando raw file: {raw_file.name}")
            total_processed_laps += procesar_archivo_raw(raw_file, writer)

            if total_processed_laps % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if total_processed_laps == 0 or not writer.finalizar():
            print("No se pudo procesar ninguna vuelta.")
            return None
    except Exception:
        writer.descartar()
        raise

    print(f"Dataset base guardado en: {BASE_DATASET_FILE}")
    print(f"Filas: {writer.rows_written:,} | Vueltas: {total_processed_laps:,}")
    return BASE_DATASET_FILE


def cargar_variables_tsfel_seleccionadas() -> list[str] | None:
    """Carga la lista de variables TSFEL seleccionadas si existe.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una lista de cadenas con el resultado o `None` si no hay resultado.
    """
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
    """Anade TSFEL a una vuelta del dataset base.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        selected_features: Lista opcional de variables TSFEL ya seleccionadas.
        tsfel_config: Diccionario asociado a `tsfel_config`.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    lap_data_sorted = lap_data.sort_values("SampleInLap").copy()
    tsfel_data = extraer_variables_tsfel_por_vuelta(
        lap_data_sorted,
        selected_features=selected_features,
        feature_config=tsfel_config,
    )
    lap_with_tsfel = lap_data_sorted.join(tsfel_data, how="left")
    return normalizar_tipos_y_valores_faltantes(lap_with_tsfel)


def construir_dataset_final() -> Path | None:
    """Construye el dataset final y lo guarda por bloques en parquet.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        La ruta generada o utilizada por la funcion o `None` si no hay resultado.
    """
    imprimir_fase("PHASE 4 - BUILD FINAL DATASET")

    if not BASE_DATASET_FILE.exists():
        print(f"No existe el dataset base: {BASE_DATASET_FILE}")
        return None

    selected_features = cargar_variables_tsfel_seleccionadas()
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
    return FINAL_DATASET_FILE


if __name__ == "__main__":
    print("Este modulo agrupa la logica de construccion de datasets.")
    print("Usa main.py para ejecutar fases concretas segun los flags de config.")
