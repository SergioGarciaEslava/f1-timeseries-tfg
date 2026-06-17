"""Shared artifact paths for training, scoring, and evaluation."""

from src.config import config

FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
SPLIT_INFO_FILE = config.paths.artifacts_dir / "train_test_laps.json"

METRICS_CSV_FILE = config.paths.artifacts_dir / "model_results.csv"
METRICS_JSON_FILE = config.paths.artifacts_dir / "model_results.json"
PREDICTIONS_FILE = config.paths.artifacts_dir / "test_predictions.parquet"
CV_RESULTS_FILE = config.paths.artifacts_dir / "cv_results.csv"
TRAIN_RESIDUALS_FILE = config.paths.evaluation_dir / "train_residuals.parquet"

ANOMALY_SCORES_FILE = config.paths.anomaly_dir / "anomaly_scores.parquet"
THRESHOLDS_FILE = config.paths.anomaly_dir / "thresholds.json"
SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_summary.json"
TOP_SAMPLES_FILE = config.paths.anomaly_dir / "top_anomalous_samples.parquet"
LAP_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_lap.parquet"
DRIVER_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_driver.parquet"
GP_SUMMARY_FILE = config.paths.anomaly_dir / "anomaly_by_gp.parquet"
