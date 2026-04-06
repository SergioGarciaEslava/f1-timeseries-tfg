"""Simple project configuration.

Edit this file to control what data is loaded and what phases are executed.
"""

from pathlib import Path

# -----------------------------------------------------------------------------
# Paths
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
# Pipeline phases (set True/False in main.py or here)
# -----------------------------------------------------------------------------
RUN_EXTRACT_PHASE = False
RUN_BUILD_BASE_PHASE = False
RUN_TSFEL_SELECTION_PHASE = False
RUN_BUILD_FINAL_PHASE = False
RUN_TRAIN_PHASE = True
RUN_EVALUATION_PHASE = True
RUN_ANOMALY_PHASE = False
RUN_INSPECT_ANOMALY_PHASE = False

# -----------------------------------------------------------------------------
# FastF1 extraction setup
# -----------------------------------------------------------------------------
YEARS = [2021, 2022, 2023, 2024, 2025]

# Manual mode switch (no CLI):
# - "PRUEBA": few GPs per year + small lap sample
# - "COMPLETO": all configured GPs/drivers + full laps
RUN_MODE = "COMPLETO"

# Keep this list manual and editable. FastF1 race names are passed directly.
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

# Manual test subset (few GPs per year).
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

# Active extraction setup based on RUN_MODE.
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

# Keep only laps with TrackStatus == "1" (green flag), no pit in/out and accurate lap.
CLEAN_TRACK_STATUS = "1"

# -----------------------------------------------------------------------------
# Time series setup
# -----------------------------------------------------------------------------
SAMPLE_RATE_HZ = 1
TARGET_SECONDS = 1
ROLLING_WINDOW_SECONDS = 5

TSFEL_WINDOW_SECONDS = 5
TSFEL_STEP = 1
TSFEL_INPUT_COLUMNS = ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]

# -----------------------------------------------------------------------------
# TSFEL feature selection setup
# -----------------------------------------------------------------------------
TSFEL_SELECTION_MAX_LAPS = 60
TSFEL_MAX_NAN_RATIO = 0.30
TSFEL_CORRELATION_THRESHOLD = 0.95
TSFEL_MAX_FEATURES = 60
TSFEL_MIN_MUTUAL_INFO = 0.0001

# -----------------------------------------------------------------------------
# Training setup
# -----------------------------------------------------------------------------
TARGET_COLUMN = "y_delta_d_1s"
TEST_LAP_RATIO = 0.20
RANDOM_STATE = 42

# Optional training-only filters on the existing final dataset.
# They do not rebuild the pipeline; they only limit what train_baseline.py reads.
TRAIN_YEARS = [2021, 2022, 2023]
TRAIN_TSFEL_MAX_FEATURES = 30

# Optional RAM guards for local training on large datasets.
TRAIN_MAX_ROWS = 300_000
TEST_MAX_ROWS = 100_000
RANDOM_FOREST_MAX_SAMPLES = 100_000
RANDOM_FOREST_N_JOBS = 1

LINEAR_REGRESSION_USE_SCALING = True
DECISION_TREE_MAX_DEPTH = 12
RANDOM_FOREST_N_ESTIMATORS = 250
RANDOM_FOREST_MAX_DEPTH = 18

# Optional advanced model extension.
TRAIN_EXTRA_MODEL = False

# -----------------------------------------------------------------------------
# Anomaly detection setup
# -----------------------------------------------------------------------------
ANOMALY_MODEL_NAME = "best"
ANOMALY_SCORE_TYPE = "absolute_residual"

ANOMALY_THRESHOLD_METHOD = "quantile"
ANOMALY_THRESHOLD_QUANTILE = 0.99

ANOMALY_USE_ADWIN = True
ADWIN_DELTA = 0.002
ADWIN_CLOCK = 32

# Optional future extensions. Disabled by default.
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
ANOMALY_REFERENCE_MODE = "same_driver_same_gp"
