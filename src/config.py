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

# -----------------------------------------------------------------------------
# Pipeline phases (set True/False in main.py or here)
# -----------------------------------------------------------------------------
RUN_EXTRACT_PHASE = True
RUN_BUILD_BASE_PHASE = True
RUN_TSFEL_SELECTION_PHASE = True
RUN_BUILD_FINAL_PHASE = True
RUN_TRAIN_PHASE = True
RUN_EVALUATION_PHASE = True

# -----------------------------------------------------------------------------
# FastF1 extraction setup
# -----------------------------------------------------------------------------
YEARS = [2023]
GRAND_PRIX = ["Silverstone"]
DRIVERS = ["VER", "NOR"]
SESSION_TYPE = "R"

# Use a small subset when debugging the pipeline quickly.
USE_SMALL_SAMPLE = True
MAX_LAPS_PER_DRIVER = 12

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

LINEAR_REGRESSION_USE_SCALING = True
DECISION_TREE_MAX_DEPTH = 12
RANDOM_FOREST_N_ESTIMATORS = 250
RANDOM_FOREST_MAX_DEPTH = 18

# Optional advanced model extension.
TRAIN_EXTRA_MODEL = False
