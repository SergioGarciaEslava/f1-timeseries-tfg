"""Small utility helpers used across scripts."""

from pathlib import Path
from typing import Iterable


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create directories if they do not exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def safe_name(text: str) -> str:
    """Convert a label to a file-friendly name."""
    return str(text).strip().replace(" ", "_").replace("/", "-")


def build_lap_uid(year: int, grand_prix: str, driver: str, lap_number: int) -> str:
    """Create a unique lap identifier across seasons, events and drivers."""
    gp_name = safe_name(grand_prix)
    return f"{year}_{gp_name}_{driver}_lap_{int(lap_number)}"


def list_parquet_files(folder: Path) -> list[Path]:
    """Return all parquet files in a folder sorted by name."""
    return sorted(folder.glob("*.parquet"))


def print_phase(title: str) -> None:
    """Print a clear separator for pipeline phases."""
    line = "=" * 70
    print(f"\n{line}\n{title}\n{line}")
