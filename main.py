"""Punto de entrada del pipeline."""

from src.config import config


def run_pipeline() -> None:
    """Ejecuta las fases activadas en orden."""
    if config.pipeline.run_extract_phase:
        from src.data.extraction import ejecutar_extraccion

        ejecutar_extraccion()

    if config.pipeline.run_build_base_phase:
        from src.data.build_base_dataset import construir_dataset_base

        construir_dataset_base()

    if config.pipeline.run_tsfel_selection_phase:
        from src.data.feature_selection import ejecutar_seleccion_tsfel

        ejecutar_seleccion_tsfel()

    if config.pipeline.run_build_final_phase:
        from src.data.build_final_dataset import construir_dataset_final

        construir_dataset_final()

    if config.pipeline.run_train_phase:
        from src.train.train_baseline import ejecutar_entrenamiento

        ejecutar_entrenamiento()

    if config.pipeline.run_evaluation_phase:
        from src.train.evaluate_models import ejecutar_evaluacion

        ejecutar_evaluacion()

    if config.pipeline.run_anomaly_detection_phase:
        from src.train.train_baseline import ejecutar_deteccion_anomalias_guardada

        ejecutar_deteccion_anomalias_guardada()

    if config.pipeline.run_explainability:
        from src.train.explain_model import ejecutar_explicabilidad

        ejecutar_explicabilidad()

    if config.pipeline.run_inspect_anomaly_phase:
        from src.train.inspect_anomalies import ejecutar_inspeccion_anomalias

        ejecutar_inspeccion_anomalias()

    if config.pipeline.run_react_export:
        from src.export.export_react import ejecutar_export_react

        ejecutar_export_react()


if __name__ == "__main__":
    run_pipeline()
