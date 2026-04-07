"""Utilidades pequenas usadas en varios scripts."""

from pathlib import Path
from typing import Iterable


def ensure_directories(paths: Iterable[Path]) -> None:
    """Crea directorios si no existen."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def safe_name(text: str) -> str:
    """Convierte una etiqueta en un nombre apto para fichero."""
    return str(text).strip().replace(" ", "_").replace("/", "-")


def build_lap_uid(year: int, grand_prix: str, driver: str, lap_number: int) -> str:
    """Crea un identificador unico de vuelta entre temporadas, eventos y pilotos."""
    gp_name = safe_name(grand_prix)
    return f"{year}_{gp_name}_{driver}_lap_{int(lap_number)}"


def list_parquet_files(folder: Path) -> list[Path]:
    """Devuelve los ficheros parquet de una carpeta ordenados por nombre."""
    return sorted(folder.glob("*.parquet"))


def print_phase(title: str) -> None:
    """Imprime un separador claro para las fases del pipeline."""
    line = "=" * 70
    print(f"\n{line}\n{title}\n{line}")
