"""Utilidades pequenas usadas en varios scripts."""

from pathlib import Path
from typing import Iterable


def asegurar_directorios(paths: Iterable[Path]) -> None:
    """Crea directorios si no existen.

    Recibe:
        paths: Coleccion de rutas que se deben asegurar en disco.

    Devuelve:
        No devuelve ningun valor.
    """
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def crear_nombre_seguro(text: str) -> str:
    """Convierte una etiqueta en un nombre apto para fichero.

    Recibe:
        text: Texto que se quiere convertir en un nombre seguro.

    Devuelve:
        Una cadena con el resultado.
    """
    return str(text).strip().replace(" ", "_").replace("/", "-")


def construir_identificador_vuelta(
    year: int, grand_prix: str, driver: str, lap_number: int
) -> str:
    """Crea un identificador unico de vuelta entre temporadas, eventos y pilotos.

    Recibe:
        year: Ano de la temporada que se esta usando.
        grand_prix: Nombre del gran premio asociado a la operacion.
        driver: Codigo del piloto que se quiere procesar.
        lap_number: Numero entero de entrada en `lap_number`.

    Devuelve:
        Una cadena con el resultado.
    """
    gp_name = crear_nombre_seguro(grand_prix)
    return f"{year}_{gp_name}_{driver}_lap_{int(lap_number)}"


def listar_archivos_parquet(folder: Path) -> list[Path]:
    """Devuelve los ficheros parquet de una carpeta ordenados por nombre.

    Recibe:
        folder: Carpeta desde la que se listan ficheros parquet.

    Devuelve:
        Una lista con los elementos resultantes.
    """
    return sorted(folder.glob("*.parquet"))


def imprimir_fase(title: str) -> None:
    """Imprime un separador claro para las fases del pipeline.

    Recibe:
        title: Titulo de la fase que se quiere imprimir.

    Devuelve:
        No devuelve ningun valor.
    """
    line = "=" * 70
    print(f"\n{line}\n{title}\n{line}")
