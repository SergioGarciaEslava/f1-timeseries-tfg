"""Phase 4 entrypoint: build the final dataset with TSFEL features."""

from src.build_dataset import build_final_dataset


def run_build_final_phase() -> None:
    """Execute phase 4 only."""
    build_final_dataset()


if __name__ == "__main__":
    run_build_final_phase()
