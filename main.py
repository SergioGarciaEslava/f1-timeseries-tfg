"""Simple orchestrator for the F1 telemetry time-series pipeline.

Edit phase flags in src/config.py and run this script.
"""

from src import config


def run_pipeline() -> None:
    """Execute selected phases in order."""
    if config.RUN_EXTRACT_PHASE:
        from src.extract_data import run_extraction

        run_extraction()

    if config.RUN_BUILD_BASE_PHASE:
        from src.build_base_dataset import run_build_base_phase

        run_build_base_phase()

    if config.RUN_TSFEL_SELECTION_PHASE:
        from src.feature_selection_tsfel import run_tsfel_feature_selection

        run_tsfel_feature_selection()

    if config.RUN_BUILD_FINAL_PHASE:
        from src.build_final_dataset import run_build_final_phase

        run_build_final_phase()

    if config.RUN_TRAIN_PHASE:
        from src.train_baseline import run_training

        run_training()

    if config.RUN_EVALUATION_PHASE:
        from src.evaluate_models import run_evaluation

        run_evaluation()

    if config.RUN_ANOMALY_PHASE:
        from src.detect_anomalies import run_anomaly_detection

        run_anomaly_detection()

    if config.RUN_INSPECT_ANOMALY_PHASE:
        from src.inspect_anomalies import run_anomaly_inspection

        run_anomaly_inspection()


if __name__ == "__main__":
    run_pipeline()
