"""Punto de entrada de la fase 4."""

from src.build_dataset import build_final_dataset


def run_build_final_phase() -> None:
    """Ejecuta la fase 4."""
    build_final_dataset()


if __name__ == "__main__":
    run_build_final_phase()
