"""Punto de entrada compatible con versiones anteriores para entrenamiento."""

from src.train_baseline import run_training as run_baseline_training


def run_training_phase() -> None:
    """Ejecuta la fase 5."""
    run_baseline_training()


if __name__ == "__main__":
    run_training_phase()
