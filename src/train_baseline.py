"""Fase 5: entrena modelos baseline de regresion con split por vueltas."""

from __future__ import annotations

import gc
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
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
SELECTED_TSFEL_FILE = config.FEATURE_SELECTION_DIR / "selected_tsfel_features.json"
TSFEL_RANKING_FILE = config.FEATURE_SELECTION_DIR / "tsfel_feature_ranking.csv"

CATEGORICAL_COLUMNS = ["GP", "Driver", "Team", "Compound", "FreshTyre"]
PREDICTION_INFO_COLUMNS = ["LapUID", "Year", "GP", "Driver", "LapNumber", "SampleInLap"]
DROP_COLUMNS = ["Time", "SessionTime", "Date"]

TRAIN_MAX_ROWS = getattr(config, "TRAIN_MAX_ROWS", None)
TEST_MAX_ROWS = getattr(config, "TEST_MAX_ROWS", None)
LINEAR_SCALING_MAX_ROWS = getattr(config, "LINEAR_SCALING_MAX_ROWS", None)
RANDOM_FOREST_MAX_SAMPLES = getattr(config, "RANDOM_FOREST_MAX_SAMPLES", None)
RANDOM_FOREST_N_JOBS = getattr(config, "RANDOM_FOREST_N_JOBS", -1)
TRAIN_YEARS = getattr(config, "TRAIN_YEARS", None)
TRAIN_TSFEL_MAX_FEATURES = getattr(config, "TRAIN_TSFEL_MAX_FEATURES", None)


def get_dataset_filters(lap_ids: list[str] | None = None) -> list[tuple[str, str, object]] | None:
    """Construye filtros parquet para el subconjunto pedido."""
    filters: list[tuple[str, str, object]] = []

    if TRAIN_YEARS:
        filters.append(("Year", "in", list(TRAIN_YEARS)))
    if lap_ids:
        filters.append(("LapUID", "in", lap_ids))

    return filters or None


def load_ranked_tsfel_feature_names() -> list[str] | None:
    """Carga el ranking TSFEL para recortar variables en entrenamiento."""
    if TSFEL_RANKING_FILE.exists():
        ranking = pd.read_csv(TSFEL_RANKING_FILE)
        if "feature" in ranking.columns:
            feature_names = ranking["feature"].dropna().astype(str).tolist()
            if feature_names:
                return feature_names

    if SELECTED_TSFEL_FILE.exists():
        with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as file:
            selected_features = json.load(file)
        if isinstance(selected_features, list):
            return [str(feature) for feature in selected_features]

    return None


def split_by_lap() -> tuple[list[str], list[str]]:
    """Divide el dataset en train y test usando grupos completos de LapUID."""
    lap_ids = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID"],
        filters=get_dataset_filters(),
    )["LapUID"].drop_duplicates()
    if len(lap_ids) < 2:
        raise ValueError("Se necesitan al menos 2 vueltas para hacer el split train/test.")

    test_lap_count = max(1, int(round(len(lap_ids) * config.TEST_LAP_RATIO)))
    test_lap_count = min(test_lap_count, len(lap_ids) - 1)

    train_laps, test_laps = train_test_split(
        lap_ids,
        test_size=test_lap_count,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )

    return sorted(train_laps.tolist()), sorted(test_laps.tolist())


def save_split_info(
    train_laps: list[str],
    test_laps: list[str],
    train_rows: int,
    test_rows: int,
    sampled_train_rows: int,
    sampled_test_rows: int,
) -> None:
    """Guarda en disco el split por vueltas y el muestreo aplicado."""
    split_info = {
        "train_laps": train_laps,
        "test_laps": test_laps,
        "train_lap_count": int(len(train_laps)),
        "test_lap_count": int(len(test_laps)),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "sampled_train_rows": int(sampled_train_rows),
        "sampled_test_rows": int(sampled_test_rows),
        "train_years": list(TRAIN_YEARS) if TRAIN_YEARS else None,
        "train_tsfel_max_features": TRAIN_TSFEL_MAX_FEATURES,
    }

    with open(SPLIT_INFO_FILE, "w", encoding="utf-8") as file:
        json.dump(split_info, file, indent=2)


def get_training_columns() -> list[str]:
    """Lee el esquema parquet y descarta columnas que no usa entrenamiento."""
    schema_columns = pq.ParquetFile(FINAL_DATASET_FILE).schema.names
    columns = [column for column in schema_columns if column not in DROP_COLUMNS]

    if not TRAIN_TSFEL_MAX_FEATURES:
        return columns

    ranked_tsfel_features = load_ranked_tsfel_feature_names()
    if not ranked_tsfel_features:
        print("Se ignora el limite TSFEL: no existe ranking o seleccion previa.")
        return columns

    selected_tsfel = set(ranked_tsfel_features[:TRAIN_TSFEL_MAX_FEATURES])
    trimmed_columns: list[str] = []

    for column_name in columns:
        if column_name in selected_tsfel:
            trimmed_columns.append(column_name)
            continue

        if column_name in ranked_tsfel_features:
            continue

        trimmed_columns.append(column_name)

    print(
        f"Entrenando con {len(selected_tsfel):,} variables TSFEL "
        f"(top {TRAIN_TSFEL_MAX_FEATURES} del ranking guardado)."
    )
    return trimmed_columns


def load_split_frame(lap_ids: list[str], columns: list[str]) -> pd.DataFrame:
    """Carga un split desde parquet sin materializar el dataset completo."""
    data = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=columns,
        filters=get_dataset_filters(lap_ids),
    )
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[config.TARGET_COLUMN]).copy()

    for column_name in data.select_dtypes(include=["bool"]).columns:
        data[column_name] = data[column_name].astype("int8")

    float_columns = data.select_dtypes(include=["float64"]).columns
    if len(float_columns) > 0:
        data[float_columns] = data[float_columns].astype("float32")

    int_columns = data.select_dtypes(include=["int64"]).columns
    for column_name in int_columns:
        data[column_name] = pd.to_numeric(data[column_name], downcast="integer")

    for column_name in data.select_dtypes(include=["object"]).columns:
        fill_value = "" if column_name == "LapUID" else "Unknown"
        data[column_name] = data[column_name].fillna(fill_value)

    for column_name in CATEGORICAL_COLUMNS:
        if column_name in data.columns:
            data[column_name] = data[column_name].astype("string").fillna("Unknown")

    return data.fillna(0)


def sample_rows(data: pd.DataFrame, max_rows: int | None, split_name: str) -> pd.DataFrame:
    """Recorta un split cuando no cabe bien en RAM."""
    if max_rows is None or len(data) <= max_rows:
        return data.reset_index(drop=True)

    print(
        f"El split {split_name} se reduce de {len(data):,} a {max_rows:,} filas "
        "para controlar memoria."
    )

    sampled_data = data.sample(n=max_rows, random_state=config.RANDOM_STATE)
    sort_columns = [column for column in ["LapUID", "SampleInLap"] if column in sampled_data.columns]
    if sort_columns:
        sampled_data = sampled_data.sort_values(sort_columns)

    return sampled_data.reset_index(drop=True)


def prepare_features(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Prepara variables, target y metadatos para train y test."""
    drop_columns = ["LapUID", config.TARGET_COLUMN]

    train_features = train_data.drop(columns=[column for column in drop_columns if column in train_data.columns])
    test_features = test_data.drop(columns=[column for column in drop_columns if column in test_data.columns])

    y_train = train_data[config.TARGET_COLUMN].astype("float32")
    y_test = test_data[config.TARGET_COLUMN].astype("float32")

    categorical_in_use = [column for column in CATEGORICAL_COLUMNS if column in train_features.columns]

    for column_name in categorical_in_use:
        train_values = train_features[column_name].astype("string").fillna("Unknown")
        test_values = test_features[column_name].astype("string").fillna("Unknown")
        categories = pd.Index(train_values.unique()).union(pd.Index(test_values.unique()))

        train_features[column_name] = pd.Categorical(train_values, categories=categories)
        test_features[column_name] = pd.Categorical(test_values, categories=categories)

    encoded_train = pd.get_dummies(train_features, columns=categorical_in_use, drop_first=False, dtype=np.int8)
    encoded_test = pd.get_dummies(test_features, columns=categorical_in_use, drop_first=False, dtype=np.int8)
    encoded_test = encoded_test.reindex(columns=encoded_train.columns, fill_value=0)

    available_info_columns = [column for column in PREDICTION_INFO_COLUMNS if column in test_data.columns]
    test_info = test_data[available_info_columns].copy()
    return encoded_train, encoded_test, y_train, y_test, test_info


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Calcula metricas de regresion estandar."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_models(train_rows: int) -> dict[str, object]:
    """Construye los modelos configurados para entrenamiento."""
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
            n_jobs=RANDOM_FOREST_N_JOBS,
            max_samples=min(RANDOM_FOREST_MAX_SAMPLES, train_rows) if RANDOM_FOREST_MAX_SAMPLES else None,
        ),
    }

    if not config.TRAIN_EXTRA_MODEL:
        return models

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
        print(f"Modelo extra descartado: {error}")

    return models


def fit_and_predict_model(
    model_name: str,
    model: object,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    x_train_scaled,
    x_test_scaled,
    y_train: pd.Series,
) -> np.ndarray:
    """Entrena un modelo y devuelve sus predicciones sobre test."""
    if model_name == "LinearRegression" and config.LINEAR_REGRESSION_USE_SCALING:
        model.fit(x_train_scaled, y_train)
        return model.predict(x_test_scaled)

    model.fit(x_train, y_train)
    return model.predict(x_test)


def run_training() -> None:
    """Entrena modelos baseline y guarda metricas, predicciones y artefactos."""
    print_phase("PHASE 5 - TRAIN BASELINES")

    if not FINAL_DATASET_FILE.exists():
        print(f"No existe el dataset final: {FINAL_DATASET_FILE}")
        return

    if TRAIN_YEARS:
        print(f"Anos usados en entrenamiento: {list(TRAIN_YEARS)}")

    train_laps, test_laps = split_by_lap()
    training_columns = get_training_columns()

    train_data = load_split_frame(train_laps, training_columns)
    test_data = load_split_frame(test_laps, training_columns)

    if train_data.empty or test_data.empty:
        print("El split train/test queda vacio tras cargar el dataset final.")
        return

    full_train_rows = len(train_data)
    full_test_rows = len(test_data)

    train_data = sample_rows(train_data, TRAIN_MAX_ROWS, "train")
    test_data = sample_rows(test_data, TEST_MAX_ROWS, "test")

    save_split_info(
        train_laps=train_laps,
        test_laps=test_laps,
        train_rows=full_train_rows,
        test_rows=full_test_rows,
        sampled_train_rows=len(train_data),
        sampled_test_rows=len(test_data),
    )

    x_train, x_test, y_train, y_test, test_info = prepare_features(train_data, test_data)
    del train_data
    del test_data
    gc.collect()

    use_scaling = config.LINEAR_REGRESSION_USE_SCALING and (
        LINEAR_SCALING_MAX_ROWS is None or len(x_train) <= LINEAR_SCALING_MAX_ROWS
    )

    scaler = StandardScaler(copy=False)
    if config.LINEAR_REGRESSION_USE_SCALING and LINEAR_SCALING_MAX_ROWS is not None and not use_scaling:
        print(
            f"Se omite StandardScaler porque train tiene {len(x_train):,} filas. "
            f"Sube config.LINEAR_SCALING_MAX_ROWS si quieres forzar escalado."
        )

    if use_scaling:
        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)
    else:
        x_train_scaled = x_train
        x_test_scaled = x_test

    models = build_models(len(x_train))

    metrics_rows: list[dict[str, object]] = []
    predictions = test_info.copy()
    predictions["y_true"] = y_test.values

    for model_name, model in models.items():
        print(f"Entrenando modelo: {model_name}")
        y_pred = fit_and_predict_model(
            model_name=model_name,
            model=model,
            x_train=x_train,
            x_test=x_test,
            x_train_scaled=x_train_scaled,
            x_test_scaled=x_test_scaled,
            y_train=y_train,
        )

        metrics = compute_metrics(y_test, y_pred)
        metrics["model"] = model_name
        metrics_rows.append(metrics)

        predictions[f"y_pred_{model_name}"] = y_pred
        joblib.dump(model, config.MODELS_DIR / f"{model_name}.joblib")

    if config.LINEAR_REGRESSION_USE_SCALING:
        joblib.dump(scaler, config.MODELS_DIR / "linear_scaler.joblib")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE")
    metrics_df.to_csv(METRICS_CSV_FILE, index=False)
    metrics_df.to_json(METRICS_JSON_FILE, orient="records", indent=2)
    predictions.to_parquet(PREDICTIONS_FILE, index=False)

    print(f"CSV de metricas guardado en: {METRICS_CSV_FILE}")
    print(f"JSON de metricas guardado en: {METRICS_JSON_FILE}")
    print(f"Predicciones guardadas en: {PREDICTIONS_FILE}")
    print(f"Modelos guardados en: {config.MODELS_DIR}")


if __name__ == "__main__":
    run_training()
