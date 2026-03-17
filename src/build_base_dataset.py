"""Phase 2 entrypoint: build the base dataset."""

from src.build_dataset import build_base_dataset


def run_build_base_phase() -> None:
    """Execute phase 2 only."""
    build_base_dataset()


if __name__ == "__main__":
    run_build_base_phase()
