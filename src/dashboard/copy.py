"""Textos en español y glosario técnico del dashboard.

Centralizado para iterar sobre la copy sin tocar componentes.
"""

TITULO = "F1 Anomaly Intelligence"
SUBTITULO = "Detección de anomalías en telemetría de Fórmula 1"

KPI_VUELTAS = "Muestras analizadas"
KPI_TASA = "Tasa de anomalías"
KPI_MODELO = "Modelo activo"
KPI_RMSE = "RMSE"

FILTRO_YEAR = "Temporada"
FILTRO_GP = "Gran Premio"
FILTRO_DRIVER = "Piloto"
FILTRO_LAP = "Vuelta"
FILTRO_ANOMALIA = "Anomalía"

ZONA_A_TITULO = "Vuelta seleccionada"
ZONA_A_CAPTION = (
    "Mapa del circuito con las muestras anómalas resaltadas. "
    "El punto rojo grande es la muestra seleccionada."
)

ZONA_B_TITULO = "Muestra anómala"
ZONA_B_CAPTION = (
    "Score de anomalía de la muestra seleccionada y su comparación con el threshold."
)

ZONA_C_TITULO_TELEMETRIA = "Telemetría sincronizada"
ZONA_C_CAPTION_TELEMETRIA = (
    "Series temporales de la vuelta. Las bandas rojas marcan zonas anómalas. "
    "La línea punteada es una vuelta de referencia limpia del mismo piloto."
)

ZONA_C_TITULO_SHAP = "Explicación local (SHAP)"
ZONA_C_CAPTION_SHAP = (
    "Cuánto empuja cada feature la predicción hacia arriba (morado) o hacia abajo (cian) "
    "en esta muestra concreta."
)

ZONA_C_TITULO_METRICAS = "Rendimiento del modelo"
ZONA_C_CAPTION_METRICAS = (
    "Métricas de error sobre el conjunto de test. RMSE penaliza más los errores grandes."
)

EMPTY_NO_SCORES = "No hay scores de anomalía cargados."
EMPTY_NO_SCORES_DETAIL = "Ejecuta la fase de entrenamiento con detección de anomalías activada."
EMPTY_NO_LAP = "Selecciona una vuelta en los filtros."
EMPTY_NO_TELEMETRY = "No hay telemetría disponible para esta vuelta."
EMPTY_NO_SHAP = "No hay valores SHAP para esta muestra."
EMPTY_NO_SHAP_DETAIL = "Solo se explican las anomalías top."

GLOSARIO = {
    "anomaly_score": (
        "Score de anomalía. Es el error absoluto de la predicción del modelo "
        "para esta muestra. Cuanto mayor, más se aleja la predicción de la realidad."
    ),
    "threshold": (
        "Umbral de decisión. Por encima de este valor, la muestra se clasifica "
        "como anómala. Calculado a partir del percentil 99 del error en train."
    ),
    "visual_warning_threshold": (
        "Umbral visual de advertencia (warning). Por debajo del threshold pero "
        "ya sospechoso. Útil para revisar manualmente."
    ),
    "prediction_error": (
        "Error de predicción con signo: y_hat menos y_true. "
        "Positivo = el modelo sobrestima la distancia del siguiente segundo."
    ),
    "y_true": "Distancia real recorrida en el siguiente segundo (target del modelo).",
    "y_hat": "Distancia predicha por el modelo para el siguiente segundo.",
    "SHAP": (
        "SHapley Additive exPlanations. Atribuye a cada feature una contribución "
        "(positiva o negativa) sobre la predicción para una muestra concreta."
    ),
    "RMSE": "Root Mean Squared Error. Penaliza más los errores grandes que el MAE.",
    "MAE": "Mean Absolute Error. Promedio del error absoluto sobre el conjunto de test.",
    "severity": (
        "Severidad: normal (score bajo el warning threshold), "
        "warning (entre warning y threshold), high (por encima del threshold)."
    ),
}
