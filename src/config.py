"""Configuracion simple del proyecto.

Edita este fichero para controlar que datos se cargan y que fases se ejecutan.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PathConfig:
    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[1]
    )

    def __post_init__(self):
        self.cache_dir = self.project_root / "cache"
        self.data_dir = self.project_root / "data"
        self.raw_data_dir = self.data_dir / "raw"
        self.interim_data_dir = self.data_dir / "interim"
        self.processed_data_dir = self.data_dir / "processed"
        self.artifacts_dir = self.data_dir / "artifacts"
        self.feature_selection_dir = self.artifacts_dir / "feature_selection"
        self.models_dir = self.artifacts_dir / "models"
        self.evaluation_dir = self.artifacts_dir / "evaluation"
        self.anomaly_dir = self.artifacts_dir / "anomaly"


@dataclass
class PipelineConfig:

    run_extract_phase: bool = False
    run_build_base_phase: bool = False
    run_tsfel_selection_phase: bool = False
    run_build_final_phase: bool = False
    run_train_phase: bool = True
    run_evaluation_phase: bool = False
    run_inspect_anomaly_phase: bool = False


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


@dataclass
class TsfelConfig:
    tsfel_selection_max_laps: int = 60
    tsfel_max_nan_ratio: float = 0.30
    tsfel_correlation_threshold: float = 0.95
    tsfel_max_features: int = 60
    tsfel_min_mutual_info: float = 0.0001


@dataclass
class TrainConfig:
    target_column: str = "y_delta_d_1s"
    test_lap_ratio: float = 0.20
    random_state: int = 42
    train_max_rows: Optional[int] = 30_000
    test_max_rows: Optional[int] = 10_000
    cv_max_rows: Optional[int] = 10_000
    cv_n_splits: int = 5
    random_forest_n_estimators: int = 250
    random_forest_max_depth: int = 18
    random_forest_max_samples: Optional[int] = 30_000
    random_forest_n_jobs: int = 1
    decision_tree_max_depth: int = 12
    # run_cv, run_optuna y run_anomaly_detection son subfases del entrenamiento,
    # no fases del pipeline global.
    run_cv: bool = True
    run_optuna: bool = True
    run_anomaly_detection: bool = True


@dataclass
class OptunaConfig:
    models: list = field(
        default_factory=lambda: [
            "RandomForest",
            "HistGradientBoostingRegressor",
            "XGBoost",
            "LightGBM",
        ]
    )
    n_trials: int = 5
    # timeout_per_model evita que un modelo lento bloquee el resto del estudio.
    timeout_per_model: int = 600


@dataclass
class AnomalyConfig:
    model_name: str = "best"
    score_type: str = "absolute_residual"
    threshold_method: str = "quantile"
    # el umbral se calcula sobre train para no filtrar con informacion del futuro.
    threshold_quantile: float = 0.99
    score_batch_rows: int = 50_000
    score_write_rows: int = 100_000
    top_n: int = 50
    plots_top_laps: int = 10
    time_sort_columns: list = field(
        default_factory=lambda: ["Year", "GP", "Driver", "LapUID", "SampleInLap"]
    )
    # ADWIN activo por defecto; KSWIN y PageHinkley quedan para ajuste posterior.
    use_adwin: bool = True
    adwin_delta: float = 0.002
    adwin_clock: int = 32
    use_kswin: bool = False
    kswin_alpha: float = 0.005
    kswin_window_size: int = 100
    kswin_stat_size: int = 30
    use_pagehinkley: bool = False
    pagehinkley_min_instances: int = 30
    pagehinkley_delta: float = 0.005
    pagehinkley_threshold: float = 50.0


paths = PathConfig()
pipeline = PipelineConfig()
train = TrainConfig()
tsfel = TsfelConfig()
optuna = OptunaConfig()
anomaly = AnomalyConfig()
