"""Utilidades de limpieza, tipado y normalizacion tabular."""

import pandas as pd


def normalizar_serie_binaria(serie: pd.Series) -> pd.Series:
    """Convierte una serie binaria heterogenea en enteros 0 o 1.

    Recibe:
        serie: Serie que se quiere normalizar o transformar.

    Devuelve:
        Una `Series` con el resultado calculado.
    """
    mapa_texto = {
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

    valores_texto = serie.astype("string").str.strip().str.lower()
    valores_mapeados = valores_texto.map(mapa_texto)

    valores_numericos = pd.to_numeric(serie, errors="coerce")
    valores_respaldo = (valores_numericos.fillna(0) != 0).astype("int8")

    return valores_mapeados.fillna(valores_respaldo).astype("int8")


def normalizar_tipos_y_valores_faltantes(tabla: pd.DataFrame) -> pd.DataFrame:
    """Rellena ausentes sin mezclar tipos incompatibles.

    Recibe:
        tabla: DataFrame con los datos que se quieren procesar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    tabla_normalizada = tabla.copy().ffill()

    if "Rainfall" in tabla_normalizada.columns:
        tabla_normalizada["Rainfall"] = normalizar_serie_binaria(tabla_normalizada["Rainfall"])

    columnas_numericas = tabla_normalizada.select_dtypes(include=["number"]).columns
    if len(columnas_numericas) > 0:
        tabla_normalizada[columnas_numericas] = tabla_normalizada[columnas_numericas].fillna(0)

    columnas_objeto = tabla_normalizada.select_dtypes(include=["object"]).columns
    for nombre_columna in columnas_objeto:
        tabla_normalizada[nombre_columna] = tabla_normalizada[nombre_columna].fillna("Unknown")

    columnas_booleanas = tabla_normalizada.select_dtypes(include=["bool"]).columns
    for nombre_columna in columnas_booleanas:
        tabla_normalizada[nombre_columna] = tabla_normalizada[nombre_columna].fillna(False).astype("int8")

    return tabla_normalizada


def construir_tabla_informacion(
    tabla: pd.DataFrame,
    columnas_informacion: list[str],
    nombre_indice: str = "RowIndex",
) -> pd.DataFrame:
    """Construye una tabla auxiliar con columnas de metadatos y el indice original.

    Recibe:
        tabla: DataFrame del que se quieren extraer metadatos.
        columnas_informacion: Columnas que se quieren conservar en la tabla auxiliar.
        nombre_indice: Nombre de la columna que almacenara el indice original.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    tabla_informacion = pd.DataFrame(index=tabla.index)

    for nombre_columna in columnas_informacion:
        if nombre_columna in tabla.columns:
            tabla_informacion[nombre_columna] = tabla[nombre_columna]
        else:
            tabla_informacion[nombre_columna] = pd.NA

    tabla_informacion[nombre_indice] = tabla.index
    return tabla_informacion.reset_index(drop=True)
