"""Configuracion simple del proyecto.

Edita este fichero para controlar que datos se cargan y que fases se ejecutan.
"""

from pathlib import Path

# -----------------------------------------------------------------------------
# Rutas
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "cache"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
FEATURE_SELECTION_DIR = ARTIFACTS_DIR / "feature_selection"
MODELS_DIR = ARTIFACTS_DIR / "models"
EVALUATION_DIR = ARTIFACTS_DIR / "evaluation"
ANOMALY_DIR = ARTIFACTS_DIR / "anomaly"

# -----------------------------------------------------------------------------
# Fases del pipeline
# -----------------------------------------------------------------------------
RUN_EXTRACT_PHASE = False
RUN_BUILD_BASE_PHASE = False
RUN_TSFEL_SELECTION_PHASE = False
RUN_BUILD_FINAL_PHASE = False
RUN_TRAIN_PHASE = True
RUN_EVALUATION_PHASE = False
RUN_ANOMALY_PHASE = False
RUN_INSPECT_ANOMALY_PHASE = False

# -----------------------------------------------------------------------------
# Configuracion de extraccion con FastF1
# -----------------------------------------------------------------------------
YEARS = [2021, 2022, 2023, 2024, 2025]

# Cambio manual de modo, sin CLI:
# - "PRUEBA": pocos GP por ano y muestra pequena de vueltas
# - "COMPLETO": todos los GP y pilotos configurados con todas las vueltas
RUN_MODE = "COMPLETO"

# Manten esta lista manual y editable. Los nombres de carrera se pasan tal cual a FastF1.
FULL_GPS_BY_YEAR = {
    2021: [
        "Bahrain",
        "Emilia Romagna",
        "Portugal",
        "Spain",
        "Monaco",
        "Azerbaijan",
        "France",
        "Styria",
        "Austria",
        "Great Britain",
        "Hungary",
        "Belgium",
        "Netherlands",
        "Italy",
        "Russia",
        "Turkey",
        "United States",
        "Mexico City",
        "Sao Paulo",
        "Qatar",
        "Saudi Arabia",
        "Abu Dhabi",
    ],
    2022: [
        "Bahrain",
        "Saudi Arabia",
        "Australia",
        "Emilia Romagna",
        "Miami",
        "Spain",
        "Monaco",
        "Azerbaijan",
        "Canada",
        "Great Britain",
        "Austria",
        "France",
        "Hungary",
        "Belgium",
        "Netherlands",
        "Italy",
        "Singapore",
        "Japan",
        "United States",
        "Mexico City",
        "Sao Paulo",
        "Abu Dhabi",
    ],
    2023: [
        "Bahrain",
        "Saudi Arabia",
        "Australia",
        "Azerbaijan",
        "Miami",
        "Monaco",
        "Spain",
        "Canada",
        "Austria",
        "Great Britain",
        "Hungary",
        "Belgium",
        "Netherlands",
        "Italy",
        "Singapore",
        "Japan",
        "Qatar",
        "United States",
        "Mexico City",
        "Sao Paulo",
        "Las Vegas",
        "Abu Dhabi",
    ],
    2024: [
        "Bahrain",
        "Saudi Arabia",
        "Australia",
        "Japan",
        "China",
        "Miami",
        "Emilia Romagna",
        "Monaco",
        "Canada",
        "Spain",
        "Austria",
        "Great Britain",
        "Hungary",
        "Belgium",
        "Netherlands",
        "Italy",
        "Azerbaijan",
        "Singapore",
        "United States",
        "Mexico City",
        "Sao Paulo",
        "Las Vegas",
        "Qatar",
        "Abu Dhabi",
    ],
    2025: [
        "Australia",
        "China",
        "Japan",
        "Bahrain",
        "Saudi Arabia",
        "Miami",
        "Emilia Romagna",
        "Monaco",
        "Spain",
        "Canada",
        "Austria",
        "Great Britain",
        "Belgium",
        "Hungary",
        "Netherlands",
        "Italy",
        "Azerbaijan",
        "Singapore",
        "United States",
        "Mexico City",
        "Sao Paulo",
        "Las Vegas",
        "Qatar",
        "Abu Dhabi",
    ],
}

# Subconjunto manual para pruebas.
TEST_GPS_BY_YEAR = {
    2021: ["Bahrain", "Monaco", "Abu Dhabi"],
    2022: ["Bahrain", "Monaco", "Abu Dhabi"],
    2023: ["Bahrain", "Monaco", "Abu Dhabi"],
    2024: ["Bahrain", "Monaco", "Abu Dhabi"],
    2025: ["Australia", "Monaco", "Abu Dhabi"],
}

FULL_DRIVERS_BY_YEAR = {
    2021: [
        "HAM",
        "BOT",
        "VER",
        "PER",
        "RIC",
        "NOR",
        "VET",
        "STR",
        "ALO",
        "OCO",
        "LEC",
        "SAI",
        "GAS",
        "TSU",
        "RAI",
        "GIO",
        "MAZ",
        "MSC",
        "LAT",
        "RUS",
    ],
    2022: [
        "HAM",
        "RUS",
        "VER",
        "PER",
        "LEC",
        "SAI",
        "NOR",
        "RIC",
        "ALO",
        "OCO",
        "GAS",
        "TSU",
        "VET",
        "STR",
        "ALB",
        "LAT",
        "ZHO",
        "BOT",
        "MAG",
        "MSC",
    ],
    2023: [
        "VER",
        "PER",
        "HAM",
        "ALO",
        "LEC",
        "NOR",
        "SAI",
        "RUS",
        "PIA",
        "STR",
        "GAS",
        "OCO",
        "ALB",
        "TSU",
        "BOT",
        "HUL",
        "RIC",
        "ZHO",
        "MAG",
        "LAW",
        "SAR",
        "DEV",
    ],
    2024: [
        "VER",
        "NOR",
        "LEC",
        "PIA",
        "SAI",
        "RUS",
        "HAM",
        "PER",
        "ALO",
        "GAS",
        "HUL",
        "TSU",
        "STR",
        "OCO",
        "MAG",
        "ALB",
        "RIC",
        "BEA",
        "COL",
        "ZHO",
        "LAW",
        "BOT",
        "SAR",
        "DOO",
    ],
    2025: [
        "VER",
        "NOR",
        "PIA",
        "RUS",
        "LEC",
        "HAM",
        "ALO",
        "STR",
        "GAS",
        "DOO",
        "COL",
        "OCO",
        "BEA",
        "BOR",
        "HUL",
        "ANT",
        "HAD",
        "LAW",
        "TSU",
        "ALB",
        "SAI",
    ],
}

SESSION_TYPE = "R"

# Configuracion de extraccion activa segun RUN_MODE.
if RUN_MODE == "PRUEBA":
    GPS_BY_YEAR = TEST_GPS_BY_YEAR
    DRIVERS_BY_YEAR = FULL_DRIVERS_BY_YEAR
    USE_SMALL_SAMPLE = True
    MAX_LAPS_PER_DRIVER = 6
elif RUN_MODE == "COMPLETO":
    GPS_BY_YEAR = FULL_GPS_BY_YEAR
    DRIVERS_BY_YEAR = FULL_DRIVERS_BY_YEAR
    USE_SMALL_SAMPLE = False
    MAX_LAPS_PER_DRIVER = None
else:
    raise ValueError("RUN_MODE must be 'PRUEBA' or 'COMPLETO'.")

# Conserva solo vueltas con TrackStatus == "1", sin pit in/out y marcadas como precisas.
CLEAN_TRACK_STATUS = "1"

# -----------------------------------------------------------------------------
# Configuracion de series temporales
# -----------------------------------------------------------------------------
SAMPLE_RATE_HZ = 1
TARGET_SECONDS = 1
ROLLING_WINDOW_SECONDS = 5

TSFEL_WINDOW_SECONDS = 5
TSFEL_STEP = 1
TSFEL_INPUT_COLUMNS = ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]

# -----------------------------------------------------------------------------
# Configuracion de seleccion de variables TSFEL
# -----------------------------------------------------------------------------
TSFEL_SELECTION_MAX_LAPS = 60
TSFEL_MAX_NAN_RATIO = 0.30
TSFEL_CORRELATION_THRESHOLD = 0.95
TSFEL_MAX_FEATURES = 60
TSFEL_MIN_MUTUAL_INFO = 0.0001

# -----------------------------------------------------------------------------
# Configuracion de entrenamiento
# -----------------------------------------------------------------------------
TARGET_COLUMN = "y_delta_d_1s"
TEST_LAP_RATIO = 0.20
RANDOM_STATE = 42

# Filtros opcionales sobre el dataset final ya creado.
# No reconstruyen el pipeline; solo limitan lo que lee train_baseline.py.
TRAIN_YEARS = [2021, 2022, 2023]
TRAIN_TSFEL_MAX_FEATURES = 30

# Limites opcionales de RAM para entrenamiento local con datasets grandes.
TRAIN_MAX_ROWS = 30_000
TEST_MAX_ROWS = 10_000
RANDOM_FOREST_N_ESTIMATORS = 50
RANDOM_FOREST_MAX_DEPTH = 10
RANDOM_FOREST_MAX_SAMPLES = 30_000

# Validacion cruzada GroupKFold.
# CV_MAX_ROWS puede ser menor que TRAIN_MAX_ROWS para acelerar el CV.
RUN_CV = True
CV_N_SPLITS = 5
CV_MAX_ROWS = 10_000


DECISION_TREE_MAX_DEPTH = 12
RANDOM_FOREST_N_ESTIMATORS = 250
RANDOM_FOREST_MAX_DEPTH = 18


# -----------------------------------------------------------------------------
# Optimizacion de hiperparametros con Optuna
# -----------------------------------------------------------------------------
RUN_OPTUNA = True
OPTUNA_N_TRIALS = 5
OPTUNA_TIMEOUT_PER_MODEL = 600  # segundos por modelo
OPTUNA_MODELS = [
    "RandomForest",
    "HistGradientBoostingRegressor",
    "XGBoost",
    "LightGBM",
]

# -----------------------------------------------------------------------------
# Configuracion de deteccion de anomalias
# -----------------------------------------------------------------------------
ANOMALY_MODEL_NAME = "best"
ANOMALY_SCORE_TYPE = "absolute_residual"

ANOMALY_THRESHOLD_METHOD = "quantile"
ANOMALY_THRESHOLD_QUANTILE = 0.99
ANOMALY_SCORE_BATCH_ROWS = 50_000
ANOMALY_SCORE_WRITE_ROWS = 100_000

ANOMALY_USE_ADWIN = True
ADWIN_DELTA = 0.002
ADWIN_CLOCK = 32

# Detectores opcionales. Estan desactivados por defecto.
ANOMALY_USE_KSWIN = False
KSWIN_ALPHA = 0.005
KSWIN_WINDOW_SIZE = 100
KSWIN_STAT_SIZE = 30

ANOMALY_USE_PAGEHINKLEY = False
PAGEHINKLEY_MIN_INSTANCES = 30
PAGEHINKLEY_DELTA = 0.005
PAGEHINKLEY_THRESHOLD = 50.0

ANOMALY_USE_HALFSPACETREES = False

ANOMALY_TIME_SORT_COLUMNS = ["Year", "GP", "Driver", "LapUID", "SampleInLap"]
ANOMALY_TOP_N = 50
ANOMALY_PLOTS_TOP_LAPS = 10
ANOMALY_PLOTS_OUTPUT_DIR = ANOMALY_DIR / "plots"
