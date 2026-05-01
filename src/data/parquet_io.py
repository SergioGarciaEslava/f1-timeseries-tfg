"""Lectura y escritura incremental de parquet por bloques de vuelta."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.utils import asegurar_directorios

PARQUET_READ_BATCH_ROWS = 50_000
PARQUET_WRITE_BATCH_ROWS = 25_000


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
