"""Fase 5: entrena modelos baseline de regresion con split por vueltas."""

from __future__ import annotations

import gc
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src import config
from src.utils import imprimir_fase

FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
METRICS_CSV_FILE = config.ARTIFACTS_DIR / "model_results.csv"
METRICS_JSON_FILE = config.ARTIFACTS_DIR / "model_results.json"
PREDICTIONS_FILE = config.ARTIFACTS_DIR / "test_predictions.parquet"
SPLIT_INFO_FILE = config.ARTIFACTS_DIR / "train_test_laps.json"
CV_RESULTS_FILE = config.ARTIFACTS_DIR / "cv_results.csv"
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
CV_MAX_ROWS = getattr(config, "CV_MAX_ROWS", None)
RUN_CV = getattr(config, "RUN_CV", True)


def obtener_filtros_dataset(
    lap_ids: list[str] | None = None,
) -> list[tuple[str, str, object]] | None:
    """Construye filtros parquet para el subconjunto pedido.

    Recibe:
        lap_ids: Lista de identificadores de vuelta que se quiere cargar o filtrar.

    Devuelve:
        Una lista con los elementos resultantes o `None` si no hay resultado.
    """
    filters: list[tuple[str, str, object]] = []

    if TRAIN_YEARS:
        filters.append(("Year", "in", list(TRAIN_YEARS)))
    if lap_ids:
        filters.append(("LapUID", "in", lap_ids))

    return filters or None


def cargar_metadatos_division(lap_ids: list[str]) -> pd.DataFrame:
    """Carga el numero de filas por vuelta y su ano para muestrear sin leer todas las columnas.

    Recibe:
        lap_ids: Lista de identificadores de vuelta que se quiere cargar o filtrar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    metadata = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID", "Year", config.TARGET_COLUMN],
        filters=obtener_filtros_dataset(lap_ids),
    )
    metadata = metadata.replace([np.inf, -np.inf], np.nan)
    metadata = metadata.dropna(subset=[config.TARGET_COLUMN])

    lap_metadata = (
        metadata.groupby("LapUID", sort=False)
        .agg(
            Year=("Year", "first"),
            row_count=(config.TARGET_COLUMN, "size"),
        )
        .reset_index()
    )
    return lap_metadata


def cargar_nombres_tsfel_clasificados() -> list[str] | None:
    """Carga el ranking TSFEL para recortar variables en entrenamiento.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una lista de cadenas con el resultado o `None` si no hay resultado.
    """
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


def dividir_por_vuelta() -> tuple[list[str], list[str]]:
    """Divide el dataset en train y test usando grupos completos de LapUID.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    lap_ids = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID"],
        filters=obtener_filtros_dataset(),
    )["LapUID"].drop_duplicates()
    if len(lap_ids) < 2:
        raise ValueError(
            "Se necesitan al menos 2 vueltas para hacer el split train/test."
        )

    test_lap_count = max(1, int(round(len(lap_ids) * config.TEST_LAP_RATIO)))
    test_lap_count = min(test_lap_count, len(lap_ids) - 1)

    train_laps, test_laps = train_test_split(
        lap_ids,
        test_size=test_lap_count,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )

    return sorted(train_laps.tolist()), sorted(test_laps.tolist())


def guardar_informacion_division(
    train_laps: list[str],
    test_laps: list[str],
    train_rows: int,
    test_rows: int,
    sampled_train_rows: int,
    sampled_test_rows: int,
    sampled_train_laps: list[str],
    sampled_test_laps: list[str],
) -> None:
    """Guarda en disco el split por vueltas y el muestreo aplicado.

    Recibe:
        train_laps: Lista de vueltas asignadas al entrenamiento.
        test_laps: Lista de vueltas asignadas al test.
        train_rows: Numero de filas disponibles para entrenar.
        test_rows: Numero total de filas del conjunto de test.
        sampled_train_rows: Numero de filas conservadas tras el muestreo de entrenamiento.
        sampled_test_rows: Numero de filas conservadas tras el muestreo de test.
        sampled_train_laps: Vueltas finalmente usadas en entrenamiento.
        sampled_test_laps: Vueltas finalmente usadas en test.

    Devuelve:
        No devuelve ningun valor.
    """
    split_info = {
        "train_laps": train_laps,
        "test_laps": test_laps,
        "sampled_train_laps": sampled_train_laps,
        "sampled_test_laps": sampled_test_laps,
        "train_lap_count": int(len(train_laps)),
        "test_lap_count": int(len(test_laps)),
        "sampled_train_lap_count": int(len(sampled_train_laps)),
        "sampled_test_lap_count": int(len(sampled_test_laps)),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "sampled_train_rows": int(sampled_train_rows),
        "sampled_test_rows": int(sampled_test_rows),
        "train_years": list(TRAIN_YEARS) if TRAIN_YEARS else None,
        "train_tsfel_max_features": TRAIN_TSFEL_MAX_FEATURES,
    }

    with open(SPLIT_INFO_FILE, "w", encoding="utf-8") as file:
        json.dump(split_info, file, indent=2)


def obtener_columnas_entrenamiento() -> list[str]:
    """Lee el esquema parquet y descarta columnas que no usa entrenamiento.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    schema_columns = pq.ParquetFile(FINAL_DATASET_FILE).schema.names
    columns = [column for column in schema_columns if column not in DROP_COLUMNS]

    if not TRAIN_TSFEL_MAX_FEATURES:
        return columns

    ranked_tsfel_features = cargar_nombres_tsfel_clasificados()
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


def cargar_tabla_division(lap_ids: list[str], columns: list[str]) -> pd.DataFrame:
    """Carga un split desde parquet sin materializar el dataset completo.

    Recibe:
        lap_ids: Lista de identificadores de vuelta que se quiere cargar o filtrar.
        columns: Columnas que se deben leer desde parquet.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    data = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=columns,
        filters=obtener_filtros_dataset(lap_ids),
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


def _elegir_vueltas_para_objetivo(
    lap_metadata: pd.DataFrame, target_rows: int, seed: int
) -> tuple[list[str], int]:
    """Selecciona vueltas completas hasta aproximarse al objetivo de filas.

    Recibe:
        lap_metadata: Tabla con metadatos y tamano de cada vuelta.
        target_rows: Numero objetivo de filas que se quiere aproximar.
        seed: Semilla aleatoria usada para muestrear.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    if lap_metadata.empty:
        return [], 0

    shuffled = lap_metadata.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    selected_laps: list[str] = []
    selected_rows = 0

    for _, lap_row in shuffled.iterrows():
        lap_uid = str(lap_row["LapUID"])
        lap_rows = int(lap_row["row_count"])

        if selected_laps and selected_rows >= target_rows:
            break

        selected_laps.append(lap_uid)
        selected_rows += lap_rows

    return selected_laps, selected_rows


def muestrear_vueltas_por_ano(
    lap_metadata: pd.DataFrame,
    max_rows: int | None,
    split_name: str,
) -> tuple[list[str], int]:
    """Recorta por vueltas completas y mantiene representacion de cada ano.

    Recibe:
        lap_metadata: Tabla con metadatos y tamano de cada vuelta.
        max_rows: Numero entero de entrada en `max_rows` Puede ser `None`.
        split_name: Nombre del subconjunto que se esta procesando.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    total_rows = int(lap_metadata["row_count"].sum()) if not lap_metadata.empty else 0
    if max_rows is None or total_rows <= max_rows:
        return sorted(lap_metadata["LapUID"].astype(str).tolist()), total_rows

    print(
        f"El split {split_name} se reduce de {total_rows:,} a unas {max_rows:,} filas "
        "muestreando vueltas completas y manteniendo anos."
    )

    selected_laps: list[str] = []
    selected_rows = 0
    remaining_groups: list[pd.DataFrame] = []

    for year_offset, (year, year_frame) in enumerate(
        lap_metadata.groupby("Year", sort=True), start=1
    ):
        year_rows = int(year_frame["row_count"].sum())
        year_target = max(1, int(round(max_rows * year_rows / total_rows)))
        year_laps, year_selected_rows = _elegir_vueltas_para_objetivo(
            year_frame,
            target_rows=year_target,
            seed=config.RANDOM_STATE + year_offset,
        )
        selected_laps.extend(year_laps)
        selected_rows += year_selected_rows
        remaining_groups.append(year_frame[~year_frame["LapUID"].isin(year_laps)])

    if selected_rows < max_rows and remaining_groups:
        remaining_laps = pd.concat(remaining_groups, ignore_index=True)
        extra_laps, extra_rows = _elegir_vueltas_para_objetivo(
            remaining_laps,
            target_rows=max_rows - selected_rows,
            seed=config.RANDOM_STATE + 10_000,
        )
        selected_laps.extend(extra_laps)
        selected_rows += extra_rows

    return sorted(set(selected_laps)), selected_rows


def preparar_variables(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Prepara variables, target y metadatos para train y test.

    Recibe:
        train_data: DataFrame del subconjunto de entrenamiento.
        test_data: DataFrame del subconjunto de test.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    drop_columns = ["LapUID", config.TARGET_COLUMN]

    train_features = train_data.drop(
        columns=[column for column in drop_columns if column in train_data.columns]
    )
    test_features = test_data.drop(
        columns=[column for column in drop_columns if column in test_data.columns]
    )

    y_train = train_data[config.TARGET_COLUMN].astype("float32")
    y_test = test_data[config.TARGET_COLUMN].astype("float32")

    categorical_in_use = [
        column for column in CATEGORICAL_COLUMNS if column in train_features.columns
    ]

    for column_name in categorical_in_use:
        train_values = train_features[column_name].astype("string").fillna("Unknown")
        test_values = test_features[column_name].astype("string").fillna("Unknown")
        categories = pd.Index(train_values.unique()).union(
            pd.Index(test_values.unique())
        )

        train_features[column_name] = pd.Categorical(
            train_values, categories=categories
        )
        test_features[column_name] = pd.Categorical(test_values, categories=categories)

    encoded_train = pd.get_dummies(
        train_features, columns=categorical_in_use, drop_first=False, dtype=np.int8
    )
    encoded_test = pd.get_dummies(
        test_features, columns=categorical_in_use, drop_first=False, dtype=np.int8
    )
    encoded_test = encoded_test.reindex(columns=encoded_train.columns, fill_value=0)

    available_info_columns = [
        column for column in PREDICTION_INFO_COLUMNS if column in test_data.columns
    ]
    test_info = test_data[available_info_columns].copy()
    return encoded_train, encoded_test, y_train, y_test, test_info


def calcular_metricas(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Calcula metricas de regresion estandar.

    Recibe:
        y_true: Valores reales del objetivo.
        y_pred: Predicciones generadas por el modelo.

    Devuelve:
        Un diccionario con los datos generados.
    """
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def construir_modelo_por_nombre(
    name: str,
    params: dict | None = None,
    train_rows: int = 0,
) -> object:
    """Devuelve una instancia del modelo con los hiperparametros dados.

    Recibe:
        name: Nombre del modelo (misma clave que en construir_modelos).
        params: Hiperparametros a aplicar; los ausentes usan el valor
            por defecto de config.
        train_rows: Filas de entrenamiento para limitar max_samples en RF.

    Devuelve:
        Una instancia del modelo lista para entrenar.
    """
    p = params or {}
    if name == "LinearRegression":
        return LinearRegression()
    if name == "DecisionTree":
        return DecisionTreeRegressor(
            max_depth=p.get("max_depth", config.DECISION_TREE_MAX_DEPTH),
            random_state=config.RANDOM_STATE,
        )
    if name == "RandomForest":
        max_s = RANDOM_FOREST_MAX_SAMPLES
        return RandomForestRegressor(
            n_estimators=p.get(
                "n_estimators", config.RANDOM_FOREST_N_ESTIMATORS
            ),
            max_depth=p.get("max_depth", config.RANDOM_FOREST_MAX_DEPTH),
            min_samples_leaf=p.get("min_samples_leaf", 1),
            random_state=config.RANDOM_STATE,
            n_jobs=RANDOM_FOREST_N_JOBS,
            max_samples=(
                min(max_s, train_rows) if max_s and train_rows else None
            ),
        )
    if name == "HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(
            learning_rate=p.get("learning_rate", 0.1),
            max_depth=p.get("max_depth", config.RANDOM_FOREST_MAX_DEPTH),
            max_iter=p.get("max_iter", 100),
            min_samples_leaf=p.get("min_samples_leaf", 20),
            random_state=config.RANDOM_STATE,
        )
    if name == "XGBoost":
        return XGBRegressor(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            max_depth=p.get("max_depth", 6),
            subsample=p.get("subsample", 0.8),
            random_state=config.RANDOM_STATE,
            objective="reg:squarederror",
            n_jobs=1,
        )
    if name == "LightGBM":
        return LGBMRegressor(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            num_leaves=p.get("num_leaves", 31),
            min_child_samples=p.get("min_child_samples", 20),
            random_state=config.RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(f"Modelo desconocido: {name}")


def construir_modelos(train_rows: int) -> dict[str, object]:
    """Construye los modelos configurados para entrenamiento.

    Recibe:
        train_rows: Numero de filas disponibles para entrenar.

    Devuelve:
        Un diccionario con los datos generados.
    """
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
            max_samples=(
                min(RANDOM_FOREST_MAX_SAMPLES, train_rows)
                if RANDOM_FOREST_MAX_SAMPLES
                else None
            ),
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_depth=config.RANDOM_FOREST_MAX_DEPTH,
            random_state=config.RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            random_state=config.RANDOM_STATE,
            objective="reg:squarederror",
            n_jobs=1,
        ),
        "LightGBM": LGBMRegressor(
            random_state=config.RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
        ),
    }
    return models


def entrenar_y_predecir_modelo(
    model: object,
    x_train_scaled,
    x_test_scaled,
    y_train: pd.Series,
) -> np.ndarray:
    """Entrena un modelo y devuelve sus predicciones sobre test.

    Recibe:
        model: Instancia del modelo que se quiere entrenar o usar.
        x_train_scaled: Matriz de entrenamiento escalada.
        x_test_scaled: Matriz de test escalada.
        y_train: Serie objetivo del entrenamiento.

    Devuelve:
        Resultado tipado como `np.ndarray`.
    """

    model.fit(x_train_scaled, y_train)
    return model.predict(x_test_scaled)


def validar_con_group_kfold(
    train_metadata: pd.DataFrame,
    training_columns: list[str],
) -> pd.DataFrame:
    """Valida modelos con GroupKFold agrupando por LapUID.

    Recibe:
        train_metadata: Metadatos de las vueltas de entrenamiento.
        training_columns: Columnas que se deben leer desde parquet.

    Devuelve:
        Un DataFrame con las metricas de cada fold y modelo.
    """
    n_splits = getattr(config, "CV_N_SPLITS", 5)
    cv_laps, cv_rows = muestrear_vueltas_por_ano(
        train_metadata, CV_MAX_ROWS, "cv"
    )
    print(
        f"CV: {len(cv_laps)} vueltas, "
        f"~{cv_rows:,} filas, {n_splits} folds"
    )

    cv_data = cargar_tabla_division(cv_laps, training_columns)
    if cv_data.empty:
        print("No hay datos para CV.")
        return pd.DataFrame()

    groups = cv_data["LapUID"].values
    x_all, _, y_all, _, _ = preparar_variables(cv_data, cv_data.head(0))
    del cv_data
    gc.collect()

    gkf = GroupKFold(n_splits=n_splits)
    fold_results: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        gkf.split(x_all, y_all, groups=groups), start=1
    ):
        print(
            f"  Fold {fold_idx}/{n_splits} "
            f"({len(train_idx):,} train, {len(val_idx):,} val)"
        )
        x_ft = x_all.iloc[train_idx]
        x_fv = x_all.iloc[val_idx]
        y_ft = y_all.iloc[train_idx]
        y_fv = y_all.iloc[val_idx]

        scaler = StandardScaler(copy=False)
        x_ft_sc = scaler.fit_transform(x_ft)
        x_fv_sc = scaler.transform(x_fv)

        for name, model in construir_modelos(len(x_ft)).items():
            y_pred = entrenar_y_predecir_modelo(
                model, x_ft_sc, x_fv_sc, y_ft
            )
            metrics = calcular_metricas(y_fv, y_pred)
            metrics.update({"model": name, "fold": fold_idx})
            fold_results.append(metrics)

        del x_ft, x_fv, x_ft_sc, x_fv_sc
        gc.collect()

    return pd.DataFrame(fold_results)


def ejecutar_entrenamiento() -> None:
    """Entrena modelos baseline y guarda metricas, predicciones y artefactos.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 5 - TRAIN BASELINES")

    if not FINAL_DATASET_FILE.exists():
        print(f"No existe el dataset final: {FINAL_DATASET_FILE}")
        return

    if TRAIN_YEARS:
        print(f"Anos usados en entrenamiento: {list(TRAIN_YEARS)}")

    train_laps, test_laps = dividir_por_vuelta()
    train_metadata = cargar_metadatos_division(train_laps)
    test_metadata = cargar_metadatos_division(test_laps)

    full_train_rows = int(train_metadata["row_count"].sum())
    full_test_rows = int(test_metadata["row_count"].sum())

    sampled_train_laps, sampled_train_rows = muestrear_vueltas_por_ano(
        train_metadata, TRAIN_MAX_ROWS, "train"
    )
    sampled_test_laps, sampled_test_rows = muestrear_vueltas_por_ano(
        test_metadata, TEST_MAX_ROWS, "test"
    )

    training_columns = obtener_columnas_entrenamiento()

    if RUN_CV:
        print("Ejecutando GroupKFold CV...")
        cv_df = validar_con_group_kfold(train_metadata, training_columns)
        if not cv_df.empty:
            cv_summary = (
                cv_df.groupby("model")[["MAE", "RMSE", "R2"]]
                .agg(["mean", "std"])
                .round(4)
            )
            cv_summary.to_csv(CV_RESULTS_FILE)
            print(cv_summary.to_string())
            print(f"CV guardado en: {CV_RESULTS_FILE}")

    train_data = cargar_tabla_division(sampled_train_laps, training_columns)
    test_data = cargar_tabla_division(sampled_test_laps, training_columns)

    if train_data.empty or test_data.empty:
        print("El split train/test queda vacio tras cargar el dataset final.")
        return

    guardar_informacion_division(
        train_laps=train_laps,
        test_laps=test_laps,
        train_rows=full_train_rows,
        test_rows=full_test_rows,
        sampled_train_rows=len(train_data),
        sampled_test_rows=len(test_data),
        sampled_train_laps=sampled_train_laps,
        sampled_test_laps=sampled_test_laps,
    )

    x_train, x_test, y_train, y_test, test_info = preparar_variables(
        train_data, test_data
    )
    del train_data
    del test_data
    gc.collect()

    scaler = StandardScaler(copy=False)

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    models = construir_modelos(len(x_train))

    metrics_rows: list[dict[str, object]] = []
    predictions = test_info.copy()
    predictions["y_true"] = y_test.values

    for model_name, model in models.items():
        print(f"Entrenando modelo: {model_name}")
        y_pred = entrenar_y_predecir_modelo(
            model=model,
            x_train_scaled=x_train_scaled,
            x_test_scaled=x_test_scaled,
            y_train=y_train,
        )

        metrics = calcular_metricas(y_test, y_pred)
        metrics["model"] = model_name
        metrics_rows.append(metrics)

        predictions[f"y_pred_{model_name}"] = y_pred
        joblib.dump(model, config.MODELS_DIR / f"{model_name}.joblib")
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
    ejecutar_entrenamiento()
