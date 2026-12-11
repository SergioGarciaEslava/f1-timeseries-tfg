"""Configuracion del proyecto.

Edita este fichero para controlar que datos se cargan y que fases se ejecutan.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from src.config.rosters import FULL_DRIVERS_BY_YEAR, FULL_GPS_BY_YEAR, TEST_GPS_BY_YEAR


@dataclass
class PathConfig:
    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )

    def __post_init__(self):
        cache_override = os.environ.get("F1_CACHE_DIR", "").strip()
        data_override = os.environ.get("F1_DATA_DIR", "").strip()
        self.cache_dir = (
            Path(cache_override).expanduser()
            if cache_override
            else self.project_root / "cache"
        )
        self.data_dir = (
            Path(data_override).expanduser()
            if data_override
            else self.project_root / "data"
        )
        self.raw_data_dir = self.data_dir / "raw"
        self.interim_data_dir = self.data_dir / "interim"
        self.processed_data_dir = self.data_dir / "processed"
        self.artifacts_dir = self.data_dir / "artifacts"
        self.feature_selection_dir = self.artifacts_dir / "feature_selection"
        self.models_dir = self.artifacts_dir / "models"
        self.evaluation_dir = self.artifacts_dir / "evaluation"
        self.anomaly_dir = self.artifacts_dir / "anomaly"
        self.explainability_dir = self.artifacts_dir / "explainability"
        self.react_data_dir = self.project_root / "frontend/public/data"


@dataclass
class PipelineConfig:
    run_extract_phase: bool = False
    run_build_base_phase: bool = False
    run_tsfel_selection_phase: bool = False
    run_build_final_phase: bool = False
    run_train_phase: bool = False
    run_evaluation_phase: bool = False
    run_anomaly_detection_phase: bool = False
    run_inspect_anomaly_phase: bool = False
    run_explainability: bool = True
    run_react_export: bool = True
    parallel_workers: int = field(
        default_factory=lambda: max(1, min(6, (os.cpu_count() or 4) - 2))
    )

    def __post_init__(self):
        self.parallel_workers = max(1, int(self.parallel_workers))


@dataclass
class ExtractConfig:
    run_mode: str = "COMPLETO"
    session_type: str = "R"
    session_name: str = "Race"
    clean_track_status: str = "1"
    years: list = field(default_factory=lambda: [2023, 2024, 2025, 2026])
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
class OpenF1Config:
    base_url: str = "https://api.openf1.org/v1"
    min_request_interval_seconds: float = 0.40
    max_requests_per_minute: int = 28
    max_retries: int = 5
    timeout_seconds: float = 30.0


@dataclass
class SignalConfig:
    # Malla espacial uniforme: todas las senales se remuestrean cada 10 m.
    grid_step_meters: float = 10.0
    horizon_meters: float = 50.0
    rolling_window_meters: float = 100.0
    # FastF1 entrega X, Y en decimetros (1/10 m).
    position_scale_to_meters: float = 0.1
    centerline_smoothing_window: int = 5
    lookahead_distances_meters: tuple[int, ...] = (50, 100, 200)
    # Curvatura 1/R: umbral 0.005 equivale a radios menores de 200 m.
    corner_curvature_threshold: float = 0.005
    # Proyeccion (X, Y) -> centerline: solo se aceptan vecinos dentro de +-200 m
    # del progreso SampleInLap (evita saltar al tramo opuesto en horquillas o
    # cruces) y a menos de 30 m de la muestra (si no, vecino global mas cercano).
    centerline_projection_window_meters: float = 200.0
    centerline_projection_max_distance_meters: float = 30.0

    @property
    def horizon_steps(self) -> int:
        return max(1, int(round(self.horizon_meters / self.grid_step_meters)))

    @property
    def rolling_window_steps(self) -> int:
        return max(1, int(round(self.rolling_window_meters / self.grid_step_meters)))


@dataclass
class TsfelConfig:
    window_meters: float = 100.0
    step: int = 1
    input_columns: list = field(
        default_factory=lambda: [
            "Speed",
            "Throttle",
            "RPM",
            "Acceleration",
            "AngleChange",
            "LateralAcceleration",
        ]
    )
    selection_max_laps: int = 500
    max_nan_ratio: float = 0.20
    correlation_threshold: float = 0.80
    max_features: int = 30
    min_mutual_info: float = 0.005


@dataclass
class DataQualityConfig:
    max_valid_throttle: float = 100.0
    max_raw_time_gap_seconds: float = 0.6
    max_kinematic_error_meters: float = 5.0
    # Limites fisicos de aceleracion longitudinal en F1: por encima de ~2.55 G
    # (traccion) o por debajo de ~-7.1 G (frenada) la muestra es un pico corrupto
    # del feed (p. ej. 176 -> 311 -> 155 km/h en un paquete de OpenF1).
    # El suelo de -65 m/s^2 queda por debajo de las frenadas F1 reales mas
    # fuertes observadas (~-55 m/s^2, p. ej. BOR vuelta 5).
    max_valid_acceleration_mps2: float = 25.0
    min_valid_acceleration_mps2: float = -65.0
    # Deceleracion imposible con gas a fondo y sin freno: el coche no puede
    # perder mas de 20 m/s^2 con Throttle >= 80 y Brake == 0.
    max_full_throttle_decel_mps2: float = -20.0
    full_throttle_threshold: float = 80.0
    # Hombros de interpolacion a 10 m alrededor de un pico crudo de un paquete.
    speed_spike_shoulder_samples: int = 2
    # /location: hueco maximo tolerado antes de dejar (X, Y) como NaN.
    max_position_gap_seconds: float = 1.0
    # (X, Y) identico entre muestras a mas de esta velocidad = posicion congelada.
    min_speed_for_frozen_position_kmh: float = 30.0
    # /car_data congelado: rachas de paquetes con Speed, RPM y nGear identicos.
    min_frozen_car_data_samples: int = 3
    min_speed_for_frozen_car_data_kmh: float = 5.0
    # Paquete aislado con RPM identico al previo y salto de Speed >= 20 km/h.
    min_frozen_rpm_speed_jump_kmh: float = 20.0
    filter_train_on_clean_quality: bool = True
    filter_test_on_clean_quality: bool = True


@dataclass
class TrainConfig:
    target_column: str = "y_speed_residual_mps"
    test_lap_ratio: float = 0.20
    calibration_lap_ratio: float = 0.10
    calibration_max_rows: Optional[int] = 200000
    random_state: int = 42
    train_max_rows: Optional[int] = 1000000
    test_max_rows: Optional[int] = 500000
    cv_max_rows: Optional[int] = 500000
    cv_n_splits: int = 5
    random_forest_n_estimators: int = 150
    random_forest_max_depth: int = 14
    random_forest_max_samples: Optional[int] = None
    random_forest_n_jobs: int = 4
    decision_tree_max_depth: int = 12
    # run_cv, run_optuna y run_anomaly_detection son subfases del entrenamiento,
    # no fases del pipeline global.
    run_cv: bool = False
    run_optuna: bool = True
    # False: el scoring lo hace la fase run_anomaly_detection_phase del pipeline;
    # con ambos activos el dataset completo se puntuaria dos veces.
    run_anomaly_detection: bool = False


@dataclass
class OptunaConfig:
    # RandomForest queda fuera de la busqueda: un solo trial sobre la CV (5 folds,
    # ~500k filas) tarda ~3.7 h y agota el presupuesto de los demas. Se sigue
    # entrenando como baseline con los params fijos de TrainConfig.
    models: list = field(
        default_factory=lambda: [
            "HistGradientBoostingRegressor",
            "XGBoost",
            "LightGBM",
        ]
    )
    n_trials: int = 12
    # Cap por modelo (whichever-first con n_trials). Con ~200-510 s/trial en los
    # tres boosters, 7200 s deja completar los 12 trials con margen y acota un
    # modelo que se desboque.
    timeout_per_model: int = 7200


@dataclass
class AnomalyConfig:
    score_type: str = "absolute_prediction_error"
    threshold_method: str = "quantile"
    # el umbral se calcula sobre train para no filtrar con informacion del futuro.
    threshold_quantile: float = 0.99
    # umbral visual p95: no marca anomalia, solo aviso para dashboard/inspeccion.
    warning_quantile: float = 0.95
    score_batch_rows: int = 50_000
    score_write_rows: int = 100_000
    top_n: int = 100
    plots_top_laps: int = 10
    # Evita que el ranking visual quede dominado por borde temporal al inicio de vuelta.
    report_min_sample_in_lap: int = 10
    time_sort_columns: list = field(
        default_factory=lambda: ["Year", "GP", "Driver", "LapUID", "SampleInLap"]
    )


@dataclass
class ExplainabilityConfig:
    top_samples: int = 30
    max_features_per_sample: int = 8
    background_samples: int = 200
    global_sample_size: int = 50000
    random_state: int = 42


paths = PathConfig()
pipeline = PipelineConfig()
extract = ExtractConfig()
openf1 = OpenF1Config()
signal = SignalConfig()
quality = DataQualityConfig()
train = TrainConfig()
tsfel = TsfelConfig()
optuna = OptunaConfig()
anomaly = AnomalyConfig()
explainability = ExplainabilityConfig()
