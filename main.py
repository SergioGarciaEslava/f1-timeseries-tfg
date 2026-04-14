"""Punto de entrada del pipeline."""

from src import config


def run_pipeline() -> None:
    """Ejecuta las fases activadas en orden."""
    if config.RUN_EXTRACT_PHASE:
        from src.extract_data import ejecutar_extraccion

        ejecutar_extraccion()

    if config.RUN_BUILD_BASE_PHASE:
        from src.build_dataset import construir_dataset_base

        construir_dataset_base()

    if config.RUN_TSFEL_SELECTION_PHASE:
        from src.feature_selection_tsfel import ejecutar_seleccion_tsfel

        ejecutar_seleccion_tsfel()

    if config.RUN_BUILD_FINAL_PHASE:
        from src.build_dataset import construir_dataset_final

        construir_dataset_final()

    if config.RUN_TRAIN_PHASE:
        from src.train_baseline import ejecutar_entrenamiento

        ejecutar_entrenamiento()

    if getattr(config, "RUN_OPTUNA", False):
        from src.optimize_hyperparams import ejecutar_optimizacion

        ejecutar_optimizacion()

    if config.RUN_EVALUATION_PHASE:
        from src.evaluate_models import ejecutar_evaluacion

        ejecutar_evaluacion()

    if config.RUN_ANOMALY_PHASE:
        from src.detect_anomalies import ejecutar_deteccion_anomalias

        ejecutar_deteccion_anomalias()

    if config.RUN_INSPECT_ANOMALY_PHASE:
        from src.inspect_anomalies import ejecutar_inspeccion_anomalias

        ejecutar_inspeccion_anomalias()


if __name__ == "__main__":
    run_pipeline()
