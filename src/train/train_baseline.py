"""Fase 5: pipeline unificado de entrenamiento, Optuna y anomalias."""

from __future__ import annotations

import gc
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import config
from src.utils import asegurar_directorios, imprimir_fase

FINAL_DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"
METRICS_CSV_FILE = config.paths.artifacts_dir / "model_results.csv"
METRICS_JSON_FILE = config.paths.artifacts_dir / "model_results.json"
PREDICTIONS_FILE = config.paths.artifacts_dir / "test_predictions.parquet"
SPLIT_INFO_FILE = config.paths.artifacts_dir / "train_test_laps.json"
CV_RESULTS_FILE = config.paths.artifacts_dir / "cv_results.csv"
SELECTED_TSFEL_FILE = (
    config.paths.feature_selection_dir / "selected_tsfel_features.json"
)
TSFEL_RANKING_FILE = config.paths.feature_selection_dir / "tsfel_feature_ranking.csv"
OPTUNA_PARAMS_FILE = config.paths.artifacts_dir / "optuna_best_params.json"
OPTUNA_TRIALS_FILE = config.paths.artifacts_dir / "optuna_trials.csv"

CATEGORICAL_COLUMNS = ["GP", "Driver", "Team", "Compound", "FreshTyre"]
PREDICTION_INFO_COLUMNS = ["LapUID", "Year", "GP", "Driver", "LapNumber", "SampleInLap"]
DROP_COLUMNS = ["Time", "SessionTime", "Date"]
DEFAULT_MODEL_NAMES = [
    "LinearRegression",
    "DecisionTree",
    "RandomForest",
    "HistGradientBoostingRegressor",
    "XGBoost",
    "LightGBM",
]

TRAIN_MAX_ROWS = config.train.train_max_rows
TEST_MAX_ROWS = config.train.test_max_rows
RANDOM_FOREST_MAX_SAMPLES = config.train.random_forest_max_samples
TRAIN_YEARS = getattr(config, "TRAIN_YEARS", None)
TRAIN_TSFEL_MAX_FEATURES = config.tsfel.max_features
CV_MAX_ROWS = config.train.cv_max_rows


def _normalizar_tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza comun para entrenamiento y scoring por lotes."""
    # Se centraliza aqui para reutilizarla tambien desde detect_anomalies.
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[config.train.target_column]).copy()

    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype("int8")

    # Downcast para reducir memoria con datasets grandes y muchas features TSFEL.
    float_cols = df.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        df[float_cols] = df[float_cols].astype("float32")

    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna("" if col == "LapUID" else "Unknown")

    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("Unknown")

    return df.fillna(0)


def _codificar_categoricas(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Codifica categoricas con OHE y alinea test a train."""
    use_cat = [col for col in CATEGORICAL_COLUMNS if col in train_features.columns]

    for col in use_cat:
        train_vals = train_features[col].astype("string").fillna("Unknown")
        test_vals = test_features[col].astype("string").fillna("Unknown")
        # Union previa para que test no genere columnas fantasma tras get_dummies.
        cats = pd.Index(train_vals.unique()).union(pd.Index(test_vals.unique()))
        train_features[col] = pd.Categorical(train_vals, categories=cats)
        test_features[col] = pd.Categorical(test_vals, categories=cats)

    enc_train = pd.get_dummies(
        train_features, columns=use_cat, drop_first=False, dtype=np.int8
    )
    enc_test = pd.get_dummies(
        test_features, columns=use_cat, drop_first=False, dtype=np.int8
    )
    enc_test = enc_test.reindex(columns=enc_train.columns, fill_value=0)
    return enc_train, enc_test


def obtener_filtros_dataset(
    lap_ids: list[str] | None = None,
) -> list[tuple[str, str, object]] | None:
    """Construye filtros parquet para el subconjunto pedido."""
    filters: list[tuple[str, str, object]] = []

    if TRAIN_YEARS:
        filters.append(("Year", "in", list(TRAIN_YEARS)))
    if lap_ids:
        filters.append(("LapUID", "in", lap_ids))

    return filters or None


def cargar_metadatos_division(lap_ids: list[str]) -> pd.DataFrame:
    """Carga filas por vuelta sin leer todo el dataset."""
    metadata = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID", "Year", config.train.target_column],
        filters=obtener_filtros_dataset(lap_ids),
    )
    metadata = metadata.replace([np.inf, -np.inf], np.nan)
    metadata = metadata.dropna(subset=[config.train.target_column])

    return (
        metadata.groupby("LapUID", sort=False)
        .agg(
            Year=("Year", "first"),
            row_count=(config.train.target_column, "size"),
        )
        .reset_index()
    )


def cargar_nombres_tsfel_clasificados() -> list[str] | None:
    """Carga el ranking TSFEL para recortar variables de entrenamiento."""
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
    """Divide el dataset en train y test usando grupos completos de LapUID."""
    # Split por vuelta completa para evitar leakage entre muestras de la misma serie.
    lap_ids = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID"],
        filters=obtener_filtros_dataset(),
    )["LapUID"].drop_duplicates()
    if len(lap_ids) < 2:
        raise ValueError(
            "Se necesitan al menos 2 vueltas para hacer el split train/test."
        )

    test_lap_count = max(1, int(round(len(lap_ids) * config.train.test_lap_ratio)))
    test_lap_count = min(test_lap_count, len(lap_ids) - 1)

    train_laps, test_laps = train_test_split(
        lap_ids,
        test_size=test_lap_count,
        random_state=config.train.random_state,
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
    """Guarda el split por vueltas y el muestreo aplicado."""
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
    """Lee el esquema parquet y descarta columnas que no usa entrenamiento."""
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
    """Carga un split desde parquet sin materializar el dataset completo."""
    data = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=columns,
        filters=obtener_filtros_dataset(lap_ids),
    )
    return _normalizar_tabla(data)


def muestrear_vueltas_por_ano(
    lap_metadata: pd.DataFrame,
    max_rows: int | None,
    split_name: str,
) -> tuple[list[str], int]:
    """Recorta por vueltas completas y mantiene representacion de cada ano."""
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

    for year_offset, (_year, year_frame) in enumerate(
        lap_metadata.groupby("Year", sort=True), start=1
    ):
        year_rows = int(year_frame["row_count"].sum())
        year_target = max(1, int(round(max_rows * year_rows / total_rows)))
        shuffled = year_frame.sample(
            frac=1.0, random_state=config.train.random_state + year_offset
        ).reset_index(drop=True)
        year_laps: list[str] = []
        year_selected_rows = 0
        # Vuelta completa: cortar a mitad rompe la continuidad temporal y TSFEL.
        for _, row in shuffled.iterrows():
            if year_laps and year_selected_rows >= year_target:
                break
            year_laps.append(str(row["LapUID"]))
            year_selected_rows += int(row["row_count"])

        selected_laps.extend(year_laps)
        selected_rows += year_selected_rows
        remaining_groups.append(year_frame[~year_frame["LapUID"].isin(year_laps)])

    if selected_rows < max_rows and remaining_groups:
        remaining_laps = pd.concat(remaining_groups, ignore_index=True)
        shuffled = remaining_laps.sample(
            frac=1.0, random_state=config.train.random_state + 10_000
        ).reset_index(drop=True)
        for _, row in shuffled.iterrows():
            if selected_laps and selected_rows >= max_rows:
                break
            selected_laps.append(str(row["LapUID"]))
            selected_rows += int(row["row_count"])

    return sorted(set(selected_laps)), selected_rows


def preparar_variables(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Prepara features, target y metadatos para train y test."""
    drop_cols = ["LapUID", config.train.target_column]
    train_feat = train_data.drop(
        columns=[col for col in drop_cols if col in train_data.columns]
    )
    test_feat = test_data.drop(
        columns=[col for col in drop_cols if col in test_data.columns]
    )

    y_train = train_data[config.train.target_column].astype("float32")
    y_test = test_data[config.train.target_column].astype("float32")

    enc_train, enc_test = _codificar_categoricas(train_feat, test_feat)
    info_cols = [col for col in PREDICTION_INFO_COLUMNS if col in test_data.columns]
    return enc_train, enc_test, y_train, y_test, test_data[info_cols].copy()


def calcular_metricas(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Calcula metricas de regresion estandar."""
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
    """Devuelve una instancia del modelo con los hiperparametros dados."""
    p = params or {}
    if name == "LinearRegression":
        return LinearRegression()
    if name == "DecisionTree":
        return DecisionTreeRegressor(
            max_depth=p.get("max_depth", config.train.decision_tree_max_depth),
            random_state=config.train.random_state,
        )
    if name == "RandomForest":
        max_s = RANDOM_FOREST_MAX_SAMPLES
        return RandomForestRegressor(
            n_estimators=p.get("n_estimators", config.train.random_forest_n_estimators),
            max_depth=p.get("max_depth", config.train.random_forest_max_depth),
            min_samples_leaf=p.get("min_samples_leaf", 1),
            random_state=config.train.random_state,
            n_jobs=config.train.random_forest_n_jobs,
            # max_samples limita el bootstrap por arbol, no descarta filas de train.
            max_samples=(min(max_s, train_rows) if max_s and train_rows else None),
        )
    if name == "HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(
            learning_rate=p.get("learning_rate", 0.1),
            max_depth=p.get("max_depth", config.train.random_forest_max_depth),
            max_iter=p.get("max_iter", 100),
            min_samples_leaf=p.get("min_samples_leaf", 20),
            random_state=config.train.random_state,
        )
    if name == "XGBoost":
        return XGBRegressor(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            max_depth=p.get("max_depth", 6),
            subsample=p.get("subsample", 0.8),
            random_state=config.train.random_state,
            objective="reg:squarederror",
            n_jobs=1,
        )
    if name == "LightGBM":
        return LGBMRegressor(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            num_leaves=p.get("num_leaves", 31),
            min_child_samples=p.get("min_child_samples", 20),
            random_state=config.train.random_state,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(f"Modelo desconocido: {name}")


def validar_con_group_kfold(
    train_metadata: pd.DataFrame,
    training_columns: list[str],
) -> pd.DataFrame:
    """Valida modelos con GroupKFold agrupando por LapUID."""
    n_splits = config.train.cv_n_splits
    cv_laps, cv_rows = muestrear_vueltas_por_ano(train_metadata, CV_MAX_ROWS, "cv")
    print(f"CV: {len(cv_laps)} vueltas, ~{cv_rows:,} filas, {n_splits} folds")

    cv_data = cargar_tabla_division(cv_laps, training_columns)
    if cv_data.empty:
        print("No hay datos para CV.")
        return pd.DataFrame()

    groups = cv_data["LapUID"].values
    x_all, _, y_all, _, _ = preparar_variables(cv_data, cv_data.head(0))
    del cv_data
    gc.collect()

    # GroupKFold mantiene cada LapUID en un unico lado del fold.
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

        for name in DEFAULT_MODEL_NAMES:
            model = construir_modelo_por_nombre(name, train_rows=len(x_ft))
            model.fit(x_ft_sc, y_ft)
            y_pred = model.predict(x_fv_sc)
            metrics = calcular_metricas(y_fv, y_pred)
            metrics.update({"model": name, "fold": fold_idx})
            fold_results.append(metrics)

        del x_ft, x_fv, x_ft_sc, x_fv_sc
        gc.collect()

    return pd.DataFrame(fold_results)


def cargar_modelo(model_name: str):
    """Carga un modelo sklearn serializado desde el directorio de modelos."""
    model_path = config.paths.models_dir / f"{model_name}.joblib"
    if not model_path.exists():
        print(f"Modelo no encontrado: {model_path}")
        return None
    try:
        return joblib.load(model_path)
    except Exception as error:
        print(f"No se pudo cargar el modelo {model_path}: {error}")
        return None


def predecir_features_modelo(model, features: pd.DataFrame) -> np.ndarray:
    """Aplica el scaler guardado y genera predicciones."""
    scaler_path = config.paths.models_dir / "linear_scaler.joblib"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        model_input = scaler.transform(features)
    else:
        print("Scaler no encontrado. Prediciendo sin escalar.")
        model_input = features
    return np.asarray(model.predict(model_input), dtype=float)


def _ejecutar_optuna(
    x_all: pd.DataFrame,
    y_all: pd.Series,
    groups: np.ndarray,
) -> dict[str, dict]:
    """Ejecuta Optuna para cada modelo configurado."""
    # Lazy import para no cargar dependencias pesadas cuando run_optuna=False.
    import optuna as _optuna

    from src.train.optimize_hyperparams import espacio_busqueda

    _optuna.logging.set_verbosity(_optuna.logging.WARNING)
    n_splits = config.train.cv_n_splits
    best_params: dict[str, dict] = {}
    all_trials: list[pd.DataFrame] = []

    for model_name in config.optuna.models:
        print(f"\nOptimizando: {model_name} ({config.optuna.n_trials} trials)...")

        def objective(trial, name=model_name):
            params = espacio_busqueda(trial, name)
            gkf = GroupKFold(n_splits=n_splits)
            rmses: list[float] = []

            for tr_idx, vl_idx in gkf.split(x_all, y_all, groups=groups):
                scaler = StandardScaler(copy=False)
                x_tr = scaler.fit_transform(x_all.iloc[tr_idx])
                x_vl = scaler.transform(x_all.iloc[vl_idx])
                model = construir_modelo_por_nombre(name, params, len(tr_idx))
                model.fit(x_tr, y_all.iloc[tr_idx])
                rmses.append(
                    calcular_metricas(y_all.iloc[vl_idx], model.predict(x_vl))["RMSE"]
                )

            return float(np.mean(rmses))

        study = _optuna.create_study(
            direction="minimize",
            sampler=_optuna.samplers.TPESampler(seed=config.train.random_state),
            study_name=model_name,
        )
        study.optimize(
            objective,
            n_trials=config.optuna.n_trials,
            timeout=config.optuna.timeout_per_model,
            show_progress_bar=False,
        )

        best = study.best_trial
        print(f"  Mejor RMSE CV: {best.value:.4f} | params: {best.params}")
        best_params[model_name] = {**best.params, "best_rmse_cv": best.value}
        all_trials.append(study.trials_dataframe().assign(model=model_name))

    if all_trials:
        pd.concat(all_trials, ignore_index=True).to_csv(OPTUNA_TRIALS_FILE, index=False)
    with open(OPTUNA_PARAMS_FILE, "w", encoding="utf-8") as file:
        json.dump(best_params, file, indent=2)

    return best_params


def _ejecutar_deteccion_anomalias(
    model_name: str,
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    training_columns: list[str],
) -> None:
    """Calcula umbral en train y puntua todo el dataset."""
    # Lazy import para evitar el ciclo train_baseline <-> detect_anomalies.
    from src.train import detect_anomalies as _da

    print("\nDetectando anomalias...")
    y_hat_train = predecir_features_modelo(model, x_train)
    train_scores = np.abs(y_train.to_numpy() - y_hat_train)

    try:
        threshold = _da.calcular_umbral(train_scores)
    except Exception as error:
        print(f"No se pudo calcular el umbral: {error}")
        return

    try:
        summary, drift_events = _da.puntuar_dataset_completo(
            model_name=model_name,
            model=model,
            reference_columns=x_train.columns,
            training_columns=training_columns,
            threshold=threshold,
        )
    except Exception as error:
        print(f"No se pudo puntuar el dataset: {error}")
        return

    _da._guardar_json(_da.DRIFT_EVENTS_FILE, drift_events)
    _da._guardar_json(
        _da.THRESHOLDS_FILE,
        {
            "model_name": model_name,
            "threshold": threshold,
            "quantile": float(config.anomaly.threshold_quantile),
            "scored_samples": int(summary.total_samples),
            "scored_years": sorted(summary.scored_years),
        },
    )
    print(f"Anomalias totales: {summary.total_anomalies} / {summary.total_samples}")
    print(f"Umbral: {threshold:.6f}")
    print(f"Eventos de drift: {len(drift_events)}")


def ejecutar_entrenamiento() -> None:
    """Pipeline completo: split -> CV -> Optuna -> train -> test -> anomalias."""
    imprimir_fase("PHASE 5 - TRAINING PIPELINE")

    if not FINAL_DATASET_FILE.exists():
        print(f"No existe el dataset final: {FINAL_DATASET_FILE}")
        return

    if TRAIN_YEARS:
        print(f"Anos usados en entrenamiento: {list(TRAIN_YEARS)}")

    asegurar_directorios(
        [
            config.paths.artifacts_dir,
            config.paths.models_dir,
            config.paths.feature_selection_dir,
            config.paths.anomaly_dir,
        ]
    )

    train_laps, test_laps = dividir_por_vuelta()
    train_meta = cargar_metadatos_division(train_laps)
    test_meta = cargar_metadatos_division(test_laps)
    full_train_rows = int(train_meta["row_count"].sum())
    full_test_rows = int(test_meta["row_count"].sum())

    sampled_train_laps, sampled_train_rows = muestrear_vueltas_por_ano(
        train_meta, TRAIN_MAX_ROWS, "train"
    )
    sampled_test_laps, sampled_test_rows = muestrear_vueltas_por_ano(
        test_meta, TEST_MAX_ROWS, "test"
    )
    training_columns = obtener_columnas_entrenamiento()

    if config.train.run_cv:
        print("Ejecutando GroupKFold CV...")
        cv_df = validar_con_group_kfold(train_meta, training_columns)
        if not cv_df.empty:
            cv_summary = (
                cv_df.groupby("model")[["MAE", "RMSE", "R2"]]
                .agg(["mean", "std"])
                .round(4)
            )
            cv_summary.to_csv(CV_RESULTS_FILE)
            print(cv_summary.to_string())
            print(f"CV guardado en: {CV_RESULTS_FILE}")

    best_params: dict[str, dict] = {}
    if config.train.run_optuna:
        cv_laps, cv_rows = muestrear_vueltas_por_ano(
            train_meta, CV_MAX_ROWS, "optuna-cv"
        )
        print(f"Optuna CV: {len(cv_laps)} vueltas, ~{cv_rows:,} filas")
        cv_data = cargar_tabla_division(cv_laps, training_columns)
        groups = cv_data["LapUID"].values
        x_cv, _, y_cv, _, _ = preparar_variables(cv_data, cv_data.head(0))
        del cv_data
        gc.collect()
        best_params = _ejecutar_optuna(x_cv, y_cv, groups)
        del x_cv, y_cv, groups
        gc.collect()

    train_data = cargar_tabla_division(sampled_train_laps, training_columns)
    test_data = cargar_tabla_division(sampled_test_laps, training_columns)

    guardar_informacion_division(
        train_laps=train_laps,
        test_laps=test_laps,
        train_rows=full_train_rows,
        test_rows=full_test_rows,
        sampled_train_rows=(
            len(train_data) if not train_data.empty else sampled_train_rows
        ),
        sampled_test_rows=len(test_data) if not test_data.empty else sampled_test_rows,
        sampled_train_laps=sampled_train_laps,
        sampled_test_laps=sampled_test_laps,
    )

    x_train, x_test, y_train, y_test, test_info = preparar_variables(
        train_data, test_data
    )
    del train_data, test_data
    gc.collect()

    scaler = StandardScaler(copy=False)
    x_train_sc = scaler.fit_transform(x_train)
    x_test_sc = scaler.transform(x_test)

    metrics_rows: list[dict[str, object]] = []
    predictions = test_info.copy()
    predictions["y_true"] = y_test.values

    for model_name in DEFAULT_MODEL_NAMES:
        print(f"Entrenando: {model_name}")
        params = {
            key: value
            for key, value in best_params.get(model_name, {}).items()
            if key != "best_rmse_cv"
        }
        model = construir_modelo_por_nombre(model_name, params, len(x_train))
        model.fit(x_train_sc, y_train)
        y_pred = model.predict(x_test_sc)

        metrics = calcular_metricas(y_test, y_pred)
        metrics["model"] = model_name
        metrics_rows.append(metrics)
        predictions[f"y_pred_{model_name}"] = y_pred
        joblib.dump(model, config.paths.models_dir / f"{model_name}.joblib")

    joblib.dump(scaler, config.paths.models_dir / "linear_scaler.joblib")

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE")
    metrics_df.to_csv(METRICS_CSV_FILE, index=False)
    metrics_df.to_json(METRICS_JSON_FILE, orient="records", indent=2)
    predictions.to_parquet(PREDICTIONS_FILE, index=False)
    print(metrics_df.to_string(index=False))

    if config.train.run_anomaly_detection:
        best_model_name = str(metrics_df.iloc[0]["model"])
        best_model = cargar_modelo(best_model_name)
        if best_model is not None:
            _ejecutar_deteccion_anomalias(
                best_model_name, best_model, x_train, y_train, training_columns
            )


if __name__ == "__main__":
    ejecutar_entrenamiento()
