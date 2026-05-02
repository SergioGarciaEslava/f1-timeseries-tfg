"""Configuracion del proyecto.

Edita este fichero para controlar que datos se cargan y que fases se ejecutan.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

FLOW_VERSION = "1.0.0"


@dataclass
class PathConfig:
    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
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
    run_tsfel_selection_phase: bool = True
    run_build_final_phase: bool = False
    run_train_phase: bool = False
    run_evaluation_phase: bool = False
    run_inspect_anomaly_phase: bool = False
    run_explainability: bool = False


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


@dataclass
class ExtractConfig:
    run_mode: str = "COMPLETO"
    session_type: str = "R"
    clean_track_status: str = "1"
    years: list = field(default_factory=lambda: [2021, 2022, 2023, 2024, 2025])
    gps_by_year: dict = field(default_factory=lambda: FULL_GPS_BY_YEAR)
    drivers_by_year: dict = field(default_factory=lambda: FULL_DRIVERS_BY_YEAR)
    use_small_sample: bool = False
    max_laps_per_driver: Optional[int] = None

    def __post_init__(self):
        if self.run_mode == "PRUEBA":
            self.gps_by_year = TEST_GPS_BY_YEAR
            self.use_small_sample = True
            self.max_laps_per_driver = 6
        elif self.run_mode != "COMPLETO":
            raise ValueError("run_mode must be 'PRUEBA' or 'COMPLETO'.")


@dataclass
class SignalConfig:
    sample_rate_hz: int = 1
    target_seconds: int = 1
    rolling_window_seconds: int = 5


@dataclass
class TsfelConfig:
    window_seconds: int = 5
    step: int = 1
    input_columns: list = field(
        default_factory=lambda: [
            "Speed",
            "Throttle",
            "RPM",
            "Acceleration",
            "AngleChange",
        ]
    )
    selection_max_laps: int = 300
    max_nan_ratio: float = 0.20
    correlation_threshold: float = 0.90
    max_features: int = 30
    min_mutual_info: float = 0.0005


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
    score_type: str = "absolute_prediction_error"
    threshold_method: str = "quantile"
    # el umbral se calcula sobre train para no filtrar con informacion del futuro.
    threshold_quantile: float = 0.99
    # umbral visual p95: no marca anomalia, solo aviso para dashboard/inspeccion.
    warning_quantile: float = 0.95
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


@dataclass
class ExplainabilityConfig:
    top_samples: int = 30
    max_features_per_sample: int = 8
    background_samples: int = 200
    global_sample_size: int = 1000
    random_state: int = 42


paths = PathConfig()
pipeline = PipelineConfig()
extract = ExtractConfig()
signal = SignalConfig()
train = TrainConfig()
tsfel = TsfelConfig()
optuna = OptunaConfig()
anomaly = AnomalyConfig()
explainability = ExplainabilityConfig()
