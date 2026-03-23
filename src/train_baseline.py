"""Phase 5: train baseline regression models with lap-based split."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import config
from src.utils import print_phase


FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
METRICS_CSV_FILE = config.ARTIFACTS_DIR / "model_results.csv"
METRICS_JSON_FILE = config.ARTIFACTS_DIR / "model_results.json"
PREDICTIONS_FILE = config.ARTIFACTS_DIR / "test_predictions.parquet"
SPLIT_INFO_FILE = config.ARTIFACTS_DIR / "train_test_laps.json"


def split_by_lap(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into train and test using full LapUID groups."""
    lap_ids = data["LapUID"].drop_duplicates()
    if len(lap_ids) < 2:
        raise ValueError("At least 2 laps are required for train/test split.")

    test_lap_count = max(1, int(round(len(lap_ids) * config.TEST_LAP_RATIO)))
    test_lap_count = min(test_lap_count, len(lap_ids) - 1)

    train_laps, test_laps = train_test_split(
        lap_ids,
        test_size=test_lap_count,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )

    train_data = data[data["LapUID"].isin(train_laps)].copy()
    test_data = data[data["LapUID"].isin(test_laps)].copy()

    split_info = {
        "train_laps": sorted(train_laps.tolist()),
        "test_laps": sorted(test_laps.tolist()),
        "train_lap_count": int(len(train_laps)),
        "test_lap_count": int(len(test_laps)),
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
    }

    with open(SPLIT_INFO_FILE, "w", encoding="utf-8") as file:
        json.dump(split_info, file, indent=2)

    return train_data, test_data


def prepare_features(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Build clean feature matrices and target vectors for train/test."""
    drop_columns = ["Time", "SessionTime", "Date", "LapUID", config.TARGET_COLUMN]

    train_features = train_data.drop(columns=[col for col in drop_columns if col in train_data.columns])
    test_features = test_data.drop(columns=[col for col in drop_columns if col in test_data.columns])

    y_train = train_data[config.TARGET_COLUMN].astype(float)
    y_test = test_data[config.TARGET_COLUMN].astype(float)

    categorical_columns = ["GP", "Driver", "Team", "Compound", "FreshTyre"]
    use_categorical = [col for col in categorical_columns if col in train_features.columns]

    train_features = pd.get_dummies(train_features, columns=use_categorical, drop_first=False)
    test_features = pd.get_dummies(test_features, columns=use_categorical, drop_first=False)

    train_features, test_features = train_features.align(test_features, join="left", axis=1, fill_value=0)

    test_info = test_data[["LapUID", "Year", "GP", "Driver", "LapNumber", "SampleInLap"]].copy()
    return train_features, test_features, y_train, y_test, test_info


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Compute standard regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def run_training() -> None:
    """Train baseline models and save metrics, predictions and model artifacts."""
    print_phase("PHASE 5 - TRAIN BASELINES")

    if not FINAL_DATASET_FILE.exists():
        print(f"Final dataset not found: {FINAL_DATASET_FILE}")
        return

    data = pd.read_parquet(FINAL_DATASET_FILE)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[config.TARGET_COLUMN]).copy()
    data = data.ffill().fillna(0)

    if data["LapUID"].nunique() < 2:
        print("Need at least 2 laps in final dataset to train and evaluate models.")
        return

    train_data, test_data = split_by_lap(data)
    X_train, X_test, y_train, y_test, test_info = prepare_features(train_data, test_data)

    scaler = StandardScaler()
    if config.LINEAR_REGRESSION_USE_SCALING:
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test

    models: dict[str, object] = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=config.DECISION_TREE_MAX_DEPTH,
            random_state=config.RANDOM_STATE,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=config.RANDOM_FOREST_N_ESTIMATORS,
            max_depth=config.RANDOM_FOREST_MAX_DEPTH,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    if config.TRAIN_EXTRA_MODEL:
        try:
            from xgboost import XGBRegressor

            models["XGBoost"] = XGBRegressor(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=config.RANDOM_STATE,
                objective="reg:squarederror",
            )
        except Exception as error:
            print(f"Extra model skipped: {error}")

    metrics_rows = []
    predictions = test_info.copy()
    predictions["y_true"] = y_test.values

    for model_name, model in models.items():
        print(f"Training model: {model_name}")

        if model_name == "LinearRegression" and config.LINEAR_REGRESSION_USE_SCALING:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        metrics = compute_metrics(y_test, y_pred)
        metrics["model"] = model_name
        metrics_rows.append(metrics)

        predictions[f"y_pred_{model_name}"] = y_pred

        model_path = config.MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(model, model_path)

    if config.LINEAR_REGRESSION_USE_SCALING:
        joblib.dump(scaler, config.MODELS_DIR / "linear_scaler.joblib")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE")
    metrics_df.to_csv(METRICS_CSV_FILE, index=False)
    metrics_df.to_json(METRICS_JSON_FILE, orient="records", indent=2)
    predictions.to_parquet(PREDICTIONS_FILE, index=False)

    print(f"Saved metrics CSV: {METRICS_CSV_FILE}")
    print(f"Saved metrics JSON: {METRICS_JSON_FILE}")
    print(f"Saved predictions: {PREDICTIONS_FILE}")
    print(f"Saved models in: {config.MODELS_DIR}")


if __name__ == "__main__":
    run_training()
