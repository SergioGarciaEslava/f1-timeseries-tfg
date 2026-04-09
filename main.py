"""Punto de entrada del pipeline."""

from src import config


def ejecutar_pipeline() -> None:
    """Ejecuta las fases activadas en orden.

    Recibe:
        Nada. Usa los flags de configuracion para decidir que fases lanzar.

    Devuelve:
        No devuelve ningun valor.
    """
    if config.RUN_EXTRACT_PHASE:
        from src.extraer_datos import ejecutar_extraccion

        ejecutar_extraccion()

    if config.RUN_BUILD_BASE_PHASE:
        from src.construir_dataset import construir_dataset_base

        construir_dataset_base()

    if config.RUN_TSFEL_SELECTION_PHASE:
        from src.seleccion_tsfel import ejecutar_seleccion_tsfel

        ejecutar_seleccion_tsfel()

    if config.RUN_BUILD_FINAL_PHASE:
        from src.construir_dataset import construir_dataset_final

        construir_dataset_final()

    if config.RUN_TRAIN_PHASE:
        from src.entrenar_modelos import ejecutar_entrenamiento

        ejecutar_entrenamiento()

    if config.RUN_EVALUATION_PHASE:
        from src.evaluar_modelos import ejecutar_evaluacion

        ejecutar_evaluacion()

    if config.RUN_ANOMALY_PHASE:
        from src.detectar_anomalias import ejecutar_deteccion_anomalias

        ejecutar_deteccion_anomalias()

    if config.RUN_INSPECT_ANOMALY_PHASE:
        from src.inspeccionar_anomalias import ejecutar_inspeccion_anomalias

        ejecutar_inspeccion_anomalias()


if __name__ == "__main__":
    ejecutar_pipeline()
