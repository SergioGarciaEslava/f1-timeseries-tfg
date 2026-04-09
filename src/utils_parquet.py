"""Utilidades para lectura y escritura incremental de parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.utils_rutas import asegurar_directorios


class EscritorParquetPorBloques:
    """Escribe parquet por bloques para no retener todo el dataset en memoria."""

    def __init__(self, archivo_salida: Path, filas_objetivo: int):
        """Inicializa el escritor incremental.

        Recibe:
            archivo_salida: Ruta del parquet final que se quiere construir.
            filas_objetivo: Numero de filas que se acumulan antes de escribir a disco.

        Devuelve:
            No devuelve ningun valor. Deja preparada la instancia para escribir por bloques.
        """
        self.archivo_salida = archivo_salida
        self.archivo_temporal = archivo_salida.with_name(f"{archivo_salida.stem}.tmp{archivo_salida.suffix}")
        self.escritor: pq.ParquetWriter | None = None
        self.filas_escritas = 0
        self.filas_objetivo = filas_objetivo
        self.bloques_pendientes: list[pd.DataFrame] = []
        self.filas_pendientes = 0

    def volcar_pendiente(self) -> None:
        """Escribe a disco los bloques pendientes acumulados.

        Recibe:
            Nada. Usa el estado interno del escritor para reunir y persistir los bloques.

        Devuelve:
            No devuelve ningun valor.
        """
        if not self.bloques_pendientes:
            return

        asegurar_directorios([self.archivo_salida.parent])
        if len(self.bloques_pendientes) == 1:
            bloque_combinado = self.bloques_pendientes[0]
        else:
            bloque_combinado = pd.concat(self.bloques_pendientes, ignore_index=True)

        tabla_arrow = pa.Table.from_pandas(bloque_combinado, preserve_index=False)

        if self.escritor is None:
            if self.archivo_temporal.exists():
                self.archivo_temporal.unlink()
            self.escritor = pq.ParquetWriter(self.archivo_temporal, tabla_arrow.schema)

        self.escritor.write_table(tabla_arrow)
        self.filas_escritas += len(bloque_combinado)
        self.bloques_pendientes = []
        self.filas_pendientes = 0

    def escribir(self, tabla: pd.DataFrame) -> None:
        """Anade un bloque de filas al buffer de escritura.

        Recibe:
            tabla: DataFrame con las filas que se quieren acumular antes de escribir.

        Devuelve:
            No devuelve ningun valor.
        """
        if tabla.empty:
            return

        self.bloques_pendientes.append(tabla)
        self.filas_pendientes += len(tabla)

        if self.filas_pendientes >= self.filas_objetivo:
            self.volcar_pendiente()

    def finalizar(self) -> bool:
        """Cierra el parquet temporal y lo promociona como salida final.

        Recibe:
            Nada. Usa el estado interno del escritor y el fichero temporal actual.

        Devuelve:
            Un valor booleano con el resultado.
        """
        self.volcar_pendiente()

        if self.escritor is None:
            if self.archivo_temporal.exists():
                self.archivo_temporal.unlink()
            return False

        self.escritor.close()
        self.archivo_temporal.replace(self.archivo_salida)
        self.escritor = None
        return True

    def descartar(self) -> None:
        """Limpia el estado parcial si ocurre un error.

        Recibe:
            Nada. Usa el estado interno del escritor para cerrar y borrar temporales.

        Devuelve:
            No devuelve ningun valor.
        """
        self.bloques_pendientes = []
        self.filas_pendientes = 0

        if self.escritor is not None:
            self.escritor.close()
            self.escritor = None

        if self.archivo_temporal.exists():
            self.archivo_temporal.unlink()


def combinar_partes_vuelta(partes_vuelta: list[pd.DataFrame]) -> pd.DataFrame:
    """Une fragmentos de una misma vuelta leidos en distintos lotes.

    Recibe:
        partes_vuelta: Lista de fragmentos que pertenecen a la misma vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    if len(partes_vuelta) == 1:
        return partes_vuelta[0].reset_index(drop=True)

    return pd.concat(partes_vuelta, ignore_index=True)


def iterar_vueltas_desde_parquet(archivo_parquet: Path, tamano_lote: int):
    """Devuelve vueltas completas aunque el parquet se lea por lotes.

    Recibe:
        archivo_parquet: Ruta del parquet que se va a leer por bloques.
        tamano_lote: Numero de filas que se intentan leer en cada lote.

    Devuelve:
        El iterador de vueltas completas reconstruidas desde el parquet.
    """
    parquet = pq.ParquetFile(archivo_parquet)
    identificador_vuelta_actual = None
    partes_vuelta_actual: list[pd.DataFrame] = []

    for lote in parquet.iter_batches(batch_size=tamano_lote):
        datos_lote = lote.to_pandas()
        if datos_lote.empty:
            continue

        for identificador_vuelta, datos_vuelta in datos_lote.groupby("LapUID", sort=False):
            if identificador_vuelta_actual is None:
                identificador_vuelta_actual = identificador_vuelta
                partes_vuelta_actual = [datos_vuelta.copy()]
                continue

            if identificador_vuelta == identificador_vuelta_actual:
                partes_vuelta_actual.append(datos_vuelta.copy())
                continue

            yield identificador_vuelta_actual, combinar_partes_vuelta(partes_vuelta_actual)
            identificador_vuelta_actual = identificador_vuelta
            partes_vuelta_actual = [datos_vuelta.copy()]

    if identificador_vuelta_actual is not None:
        yield identificador_vuelta_actual, combinar_partes_vuelta(partes_vuelta_actual)
