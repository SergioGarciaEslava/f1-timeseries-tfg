"""Constructores de datasets para la fase 2 y la fase 4."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import tsfel

from src import config
from src.pipeline_datos import (
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
    anadir_columna_objetivo,
    extraer_variables_tsfel_por_vuelta,
)
from src.utils_datos import normalizar_tipos_y_valores_faltantes
from src.utils_parquet import EscritorParquetPorBloques, iterar_vueltas_desde_parquet
from src.utils_rutas import listar_archivos_parquet, imprimir_fase


BASE_DATASET_FILE = config.INTERIM_DATA_DIR / "base_dataset.parquet"
FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
SELECTED_TSFEL_FILE = config.FEATURE_SELECTION_DIR / "selected_tsfel_features.json"
PARQUET_READ_BATCH_ROWS = 50_000
PARQUET_WRITE_BATCH_ROWS = 25_000
GC_INTERVAL_LAPS = 200


def construir_datos_base_vuelta(datos_vuelta: pd.DataFrame) -> pd.DataFrame:
    """Construye target y variables derivadas para una vuelta.

    Recibe:
        datos_vuelta: DataFrame con las muestras de una vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    datos_vuelta_ordenados = datos_vuelta.sort_values("SampleInLap").copy()

    datos_con_objetivo = anadir_columna_objetivo(
        datos_vuelta_ordenados,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        target_seconds=config.TARGET_SECONDS,
    )
    datos_con_fisica = anadir_variables_fisicas(
        datos_con_objetivo,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
    )
    datos_con_ventana = anadir_variables_ventana_movil(
        datos_con_fisica,
        sample_rate_hz=config.SAMPLE_RATE_HZ,
        window_seconds=config.ROLLING_WINDOW_SECONDS,
    )

    datos_vuelta_finales = datos_con_ventana.dropna(subset=[config.TARGET_COLUMN])
    return normalizar_tipos_y_valores_faltantes(datos_vuelta_finales)


def procesar_archivo_raw(archivo_raw: Path, escritor: EscritorParquetPorBloques) -> int:
    """Procesa un parquet raw y escribe las vueltas validas en el writer.

    Recibe:
        archivo_raw: Ruta del fichero raw que se va a procesar.
        escritor: Escritor incremental que persiste el dataset en parquet.

    Devuelve:
        Un entero con el resultado.
    """
    vueltas_procesadas = 0
    datos_raw = pd.read_parquet(archivo_raw)

    for identificador_vuelta, datos_vuelta in datos_raw.groupby("LapUID", sort=False):
        if datos_vuelta.empty:
            continue

        try:
            datos_vuelta_procesados = construir_datos_base_vuelta(datos_vuelta)
        except Exception as error:
            print(f"  Vuelta {identificador_vuelta} descartada ({error})")
            continue

        if datos_vuelta_procesados.empty:
            continue

        escritor.escribir(datos_vuelta_procesados)
        vueltas_procesadas += 1

    return vueltas_procesadas


def construir_dataset_base() -> Path | None:
    """Construye el dataset base y lo guarda por bloques en parquet.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        La ruta generada o utilizada por la funcion o `None` si no hay resultado.
    """
    imprimir_fase("PHASE 2 - BUILD BASE DATASET")

    archivos_raw = listar_archivos_parquet(config.RAW_DATA_DIR)
    if not archivos_raw:
        print(f"No se encontraron parquet raw en {config.RAW_DATA_DIR}")
        return None

    escritor = EscritorParquetPorBloques(BASE_DATASET_FILE, PARQUET_WRITE_BATCH_ROWS)
    total_vueltas_procesadas = 0

    try:
        for archivo_raw in archivos_raw:
            print(f"Procesando raw file: {archivo_raw.name}")
            total_vueltas_procesadas += procesar_archivo_raw(archivo_raw, escritor)

            if total_vueltas_procesadas % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if total_vueltas_procesadas == 0 or not escritor.finalizar():
            print("No se pudo procesar ninguna vuelta.")
            return None
    except Exception:
        escritor.descartar()
        raise

    print(f"Dataset base guardado en: {BASE_DATASET_FILE}")
    print(f"Filas: {escritor.filas_escritas:,} | Vueltas: {total_vueltas_procesadas:,}")
    return BASE_DATASET_FILE


def cargar_variables_tsfel_seleccionadas() -> list[str] | None:
    """Carga la lista de variables TSFEL seleccionadas si existe.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una lista de cadenas con el resultado o `None` si no hay resultado.
    """
    if not SELECTED_TSFEL_FILE.exists():
        print("No existe selected_tsfel_features.json. Se usaran todas las variables TSFEL.")
        return None

    with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as file:
        variables_seleccionadas = json.load(file)

    if not isinstance(variables_seleccionadas, list):
        return None

    print(f"Usando {len(variables_seleccionadas)} variables TSFEL seleccionadas")
    return variables_seleccionadas


def construir_datos_finales_vuelta(
    datos_vuelta: pd.DataFrame,
    variables_seleccionadas: list[str] | None,
    tsfel_config: dict,
) -> pd.DataFrame:
    """Anade TSFEL a una vuelta del dataset base.

    Recibe:
        datos_vuelta: DataFrame con las muestras de una vuelta.
        variables_seleccionadas: Lista opcional de variables TSFEL ya seleccionadas.
        tsfel_config: Diccionario asociado a `tsfel_config`.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    datos_vuelta_ordenados = datos_vuelta.sort_values("SampleInLap").copy()
    variables_tsfel = extraer_variables_tsfel_por_vuelta(
        datos_vuelta_ordenados,
        selected_features=variables_seleccionadas,
        feature_config=tsfel_config,
    )
    datos_vuelta_con_tsfel = datos_vuelta_ordenados.join(variables_tsfel, how="left")
    return normalizar_tipos_y_valores_faltantes(datos_vuelta_con_tsfel)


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

    variables_seleccionadas = cargar_variables_tsfel_seleccionadas()
    configuracion_tsfel = tsfel.get_features_by_domain("statistical")
    escritor = EscritorParquetPorBloques(FINAL_DATASET_FILE, PARQUET_WRITE_BATCH_ROWS)

    vueltas_procesadas = 0
    numero_columnas = 0
    print("Anadiendo TSFEL vuelta a vuelta...")

    try:
        for indice_vuelta, (identificador_vuelta, datos_vuelta) in enumerate(
            iterar_vueltas_desde_parquet(BASE_DATASET_FILE, PARQUET_READ_BATCH_ROWS),
            start=1,
        ):
            try:
                datos_finales_vuelta = construir_datos_finales_vuelta(
                    datos_vuelta,
                    variables_seleccionadas=variables_seleccionadas,
                    tsfel_config=configuracion_tsfel,
                )
            except Exception as error:
                print(f"  Vuelta {identificador_vuelta} descartada en fase 4 (TSFEL: {error})")
                continue

            escritor.escribir(datos_finales_vuelta)
            vueltas_procesadas += 1
            numero_columnas = len(datos_finales_vuelta.columns)

            if indice_vuelta % 20 == 0:
                print(f"  Vueltas procesadas: {indice_vuelta}")
            if indice_vuelta % GC_INTERVAL_LAPS == 0:
                gc.collect()

        if vueltas_procesadas == 0 or not escritor.finalizar():
            print("No hay vueltas disponibles para construir el dataset final.")
            return None
    except Exception:
        escritor.descartar()
        raise

    print(f"Dataset final guardado en: {FINAL_DATASET_FILE}")
    print(f"Filas: {escritor.filas_escritas:,} | Columnas: {numero_columnas}")
    return FINAL_DATASET_FILE


if __name__ == "__main__":
    print("Este modulo agrupa la logica de construccion de datasets.")
    print("Usa main.py para ejecutar fases concretas segun los flags de config.")
