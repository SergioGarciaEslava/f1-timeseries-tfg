"""Utilidades de rutas, nombres de fichero y mensajes de fase."""

from pathlib import Path
from typing import Iterable


def asegurar_directorios(rutas: Iterable[Path]) -> None:
    """Crea los directorios indicados si no existen.

    Recibe:
        rutas: Coleccion de rutas que se deben asegurar en disco.

    Devuelve:
        No devuelve ningun valor.
    """
    for ruta in rutas:
        ruta.mkdir(parents=True, exist_ok=True)


def crear_nombre_seguro(texto: str) -> str:
    """Convierte un texto en un nombre apto para usarlo en fichero.

    Recibe:
        texto: Texto que se quiere convertir en un nombre seguro.

    Devuelve:
        Una cadena con el resultado.
    """
    return str(texto).strip().replace(" ", "_").replace("/", "-")


def construir_identificador_vuelta(ano: int, gran_premio: str, piloto: str, numero_vuelta: int) -> str:
    """Construye un identificador unico de vuelta.

    Recibe:
        ano: Ano de la temporada que se esta usando.
        gran_premio: Nombre del gran premio asociado a la operacion.
        piloto: Codigo del piloto que se quiere procesar.
        numero_vuelta: Numero de vuelta dentro de la sesion.

    Devuelve:
        Una cadena con el resultado.
    """
    nombre_gp = crear_nombre_seguro(gran_premio)
    return f"{ano}_{nombre_gp}_{piloto}_lap_{int(numero_vuelta)}"


def listar_archivos_parquet(carpeta: Path) -> list[Path]:
    """Devuelve los parquet de una carpeta ordenados por nombre.

    Recibe:
        carpeta: Carpeta desde la que se listan ficheros parquet.

    Devuelve:
        Una lista con los elementos resultantes.
    """
    return sorted(carpeta.glob("*.parquet"))


def imprimir_fase(titulo: str) -> None:
    """Imprime un separador claro para una fase del pipeline.

    Recibe:
        titulo: Titulo de la fase que se quiere imprimir.

    Devuelve:
        No devuelve ningun valor.
    """
    linea = "=" * 70
    print(f"\n{linea}\n{titulo}\n{linea}")
