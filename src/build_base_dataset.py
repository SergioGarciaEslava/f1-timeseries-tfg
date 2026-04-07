"""Punto de entrada de la fase 2."""

from src.build_dataset import build_base_dataset


def run_build_base_phase() -> None:
    """Ejecuta la fase 2."""
    build_base_dataset()


if __name__ == "__main__":
    run_build_base_phase()
