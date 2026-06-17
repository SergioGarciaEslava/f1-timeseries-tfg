"""Fase 5: pipeline unificado de entrenamiento, Optuna y anomalias."""

from __future__ import annotations

import gc
import json
import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import config
from src.train.artifact_paths import (
    CV_RESULTS_FILE,
    FINAL_DATASET_FILE,
    METRICS_CSV_FILE,
    METRICS_JSON_FILE,
    PREDICTIONS_FILE,
    SPLIT_INFO_FILE,
    TRAIN_RESIDUALS_FILE,
)
from src.train.cross_validation import validar_con_folds_agrupados
from src.train.data_loading import (
    cargar_metadatos_division,
    cargar_tabla_division,
    construir_folds_groupkfold,
    dividir_por_vuelta,
    guardar_informacion_division,
    muestrear_vueltas_por_ano,
    obtener_columnas_entrenamiento,
)
from src.train.hyperparameter_search import ejecutar_optuna
from src.train.models import (
    DEFAULT_MODEL_NAMES,
    calcular_metricas,
    cargar_modelo,
    construir_modelo_por_nombre,
    predecir_features_modelo,
)
from src.train.preprocessing import preparar_variables, construir_contrato_features
from src.utils import asegurar_directorios, imprimir_fase


def _validar_dataset_final_actualizado() -> None:
    selected_file = config.paths.feature_selection_dir / "selected_tsfel_features.json"
    if (
        selected_file.exists()
        and FINAL_DATASET_FILE.stat().st_mtime < selected_file.stat().st_mtime
    ):
        raise RuntimeError(
            "final_dataset.parquet es anterior a selected_tsfel_features.json. "
            "Regenera la fase 4 antes de entrenar."
        )


def _seleccionar_mejor_modelo(
    best_params: dict[str, dict],
    cv_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
) -> tuple[str, str, float]:
    """Elige el mejor modelo priorizando CV de Optuna > CV clásico > test set.

    Si los mejores modelos empatan en la CV de Optuna (diferencia relativa menor
    que selection_tie_threshold), el desempate se hace con el RMSE de test: una
    diferencia inferior al ruido entre folds no justifica la eleccion por si sola.
    """
    if config.train.run_optuna and best_params:
        optuna_scores = {
            name: info["best_rmse_cv"]
            for name, info in best_params.items()
            if "best_rmse_cv" in info
        }
        if optuna_scores:
            best_model_name = min(optuna_scores, key=optuna_scores.get)
            best_score = optuna_scores[best_model_name]
            tie_limit = best_score * (1 + config.train.selection_tie_threshold)
            tied_models = {
                name for name, score in optuna_scores.items() if score <= tie_limit
            }
            if len(tied_models) > 1 and not metrics_df.empty:
                tied_metrics = metrics_df[metrics_df["model"].isin(tied_models)]
                if not tied_metrics.empty:
                    winner = tied_metrics.sort_values("RMSE").iloc[0]
                    return (
                        str(winner["model"]),
                        "RMSE_test_tiebreak",
                        float(winner["RMSE"]),
                    )
            return best_model_name, "RMSE_CV_optuna", best_score

    if config.train.run_cv and not cv_df.empty:
        cv_rmse_mean = cv_df.groupby("model")["RMSE"].mean()
        return (
            str(cv_rmse_mean.idxmin()),
            "RMSE_CV_mean",
            float(cv_rmse_mean.min()),
        )

    sorted_metrics = metrics_df.sort_values("RMSE")
    return (
        str(sorted_metrics.iloc[0]["model"]),
        "RMSE_test",
        float(sorted_metrics.iloc[0]["RMSE"]),
    )


def _ejecutar_deteccion_anomalias(
    model_name: str,
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    contrato: dict,
) -> None:
    """Calcula umbral en train y puntua todo el dataset."""
    # Lazy import para evitar el ciclo train_baseline <-> detect_anomalies.
    from src.train import detect_anomalies as _da

    print("\nDetectando anomalias...")
    y_hat_train = predecir_features_modelo(model, x_train)

    # Residuos con signo (predicho - real) para la figura de la fase 6; la
    # columna `residual` de anomaly_scores.parquet solo guarda el |error|.
    TRAIN_RESIDUALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"prediction_error": (y_hat_train - y_train.to_numpy()).astype("float32")}
    ).to_parquet(TRAIN_RESIDUALS_FILE, index=False)

    train_scores = np.abs(y_train.to_numpy() - y_hat_train)

    try:
        visual_warning_threshold, threshold = _da.calcular_umbrales(train_scores)
    except Exception as error:
        print(f"No se pudieron calcular los umbrales: {error}")
        return

    try:
        summary = _da.puntuar_dataset_completo(
            model_name=model_name,
            model=model,
            contrato=contrato,
            threshold=threshold,
            visual_warning_threshold=visual_warning_threshold,
        )
    except Exception as error:
        print(f"No se pudo puntuar el dataset: {error}")
        return

    _da._guardar_json(
        _da.THRESHOLDS_FILE,
        {
            "model_name": model_name,
            "score_type": config.anomaly.score_type,
            "threshold_method": config.anomaly.threshold_method,
            "threshold_quantile": float(config.anomaly.threshold_quantile),
            "warning_quantile": float(config.anomaly.warning_quantile),
            "threshold": float(threshold),
            "visual_warning_threshold": float(visual_warning_threshold),
            "report_min_sample_in_lap": int(config.anomaly.report_min_sample_in_lap),
            "source_split": "train",
            "scored_samples": int(summary.total_samples),
            "scored_years": sorted(summary.scored_years),
        },
    )
    print(f"Anomalias totales: {summary.total_anomalies} / {summary.total_samples}")
    print(f"Umbral warning visual: {visual_warning_threshold:.6f}")
    print(f"Umbral anomalia: {threshold:.6f}")


def ejecutar_deteccion_anomalias_guardada() -> None:
    """Regenera anomalias usando el modelo, contrato y split ya persistidos."""
    imprimir_fase("PHASE 6B - ANOMALY DETECTION")

    metadata_file = config.paths.models_dir / "model_metadata.json"
    contract_file = config.paths.models_dir / "feature_columns.json"
    required_files = [metadata_file, contract_file, SPLIT_INFO_FILE]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        print("Deteccion de anomalias omitida. Faltan artefactos:")
        for path in missing_files:
            print(f"  - {path}")
        return

    with open(metadata_file, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    with open(contract_file, "r", encoding="utf-8") as file:
        contrato = json.load(file)
    with open(SPLIT_INFO_FILE, "r", encoding="utf-8") as file:
        split_info = json.load(file)

    model_name = str(metadata.get("best_model_name", "")).strip()
    if not model_name:
        print(
            "Deteccion de anomalias omitida. model_metadata.json no tiene best_model_name."
        )
        return

    sampled_train_laps = split_info.get("sampled_train_laps") or split_info.get(
        "train_laps"
    )
    if not sampled_train_laps:
        print("Deteccion de anomalias omitida. train_test_laps.json no tiene train.")
        return

    model = cargar_modelo(model_name)
    if model is None:
        return

    from src.train import detect_anomalies as _da

    train_columns = _da.construir_columnas_puntuacion_con_contrato(contrato)
    train_data = cargar_tabla_division(sampled_train_laps, train_columns)
    x_train, y_train, _ = _da.construir_entradas_puntuacion_con_contrato(
        train_data, contrato
    )
    del train_data
    gc.collect()

    _ejecutar_deteccion_anomalias(model_name, model, x_train, y_train, contrato)


def ejecutar_entrenamiento() -> None:
    """Pipeline completo: split -> CV -> Optuna -> train -> test -> anomalias."""
    imprimir_fase("PHASE 5 - TRAINING PIPELINE")

    if not FINAL_DATASET_FILE.exists():
        print(f"No existe el dataset final: {FINAL_DATASET_FILE}")
        return
    _validar_dataset_final_actualizado()

    train_years = getattr(config.extract, "years", None)
    if train_years:
        print(f"Anos usados en entrenamiento: {list(train_years)}")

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
        train_meta, config.train.train_max_rows, "train"
    )
    sampled_test_laps, sampled_test_rows = muestrear_vueltas_por_ano(
        test_meta, config.train.test_max_rows, "test"
    )
    training_columns = obtener_columnas_entrenamiento()
    cv_df = pd.DataFrame()

    if config.train.run_cv:
        print("Ejecutando CV agrupada por vuelta (GroupKFold)...")
        cv_df = validar_con_folds_agrupados(train_meta, training_columns)
        if not cv_df.empty:
            cv_summary = (
                cv_df.groupby("model")[["MAE", "RMSE", "R2"]]
                .agg(["mean", "std"])
                .round(4)
            )
            cv_summary.to_csv(CV_RESULTS_FILE)
            print(cv_summary.to_string())
            print(f"CV guardado en: {CV_RESULTS_FILE}")

    cv_subset_laps: list[str] | None = None
    if config.train.run_cv:
        cv_subset_laps, _ = muestrear_vueltas_por_ano(
            train_meta, config.train.cv_max_rows, "cv-check"
        )

    best_params: dict[str, dict] = {}
    if config.train.run_optuna:
        cv_laps, cv_rows = muestrear_vueltas_por_ano(
            train_meta, config.train.cv_max_rows, "optuna-cv"
        )
        print(f"Optuna CV: {len(cv_laps)} vueltas, ~{cv_rows:,} filas")
        if cv_subset_laps is not None:
            assert sorted(cv_laps) == sorted(cv_subset_laps), (
                "El subset de CV usado por Optuna difiere del de la validación CV. "
                "Revisa muestrear_vueltas_por_ano y los seeds."
            )
        cv_data = cargar_tabla_division(cv_laps, training_columns)
        folds = construir_folds_groupkfold(cv_data, config.train.cv_n_splits)
        if folds:
            best_params = ejecutar_optuna(cv_data, folds)
        else:
            print("Optuna omitido: no hay suficientes vueltas para CV agrupada.")
        del cv_data, folds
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

    print("Construyendo contrato del modelo...")
    contrato = construir_contrato_features(train_data, x_train)
    contrato_file = config.paths.models_dir / "feature_columns.json"
    with open(contrato_file, "w") as f:
        json.dump(contrato, f, indent=2)
    print(f"Contrato de features guardado en: {contrato_file}")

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

    scaler_file = config.paths.models_dir / "linear_scaler.joblib"
    joblib.dump(scaler, scaler_file)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE")
    metrics_df.to_csv(METRICS_CSV_FILE, index=False)
    metrics_df.to_json(METRICS_JSON_FILE, orient="records", indent=2)
    predictions.to_parquet(PREDICTIONS_FILE, index=False)
    print(metrics_df.to_string(index=False))

    best_model_name, best_model_metric, best_model_metric_value = (
        _seleccionar_mejor_modelo(best_params, cv_df, metrics_df)
    )

    print(f"Guardando metadatos del mejor modelo: {best_model_name}")
    model_metadata = {
        "cv_strategy": "GroupKFold" if config.train.run_cv else "none",
        "best_model_name": best_model_name,
        "best_model_metric": best_model_metric,
        "best_model_metric_value": best_model_metric_value,
        "scaler_file": str(scaler_file.relative_to(config.paths.project_root)),
        "scaler_applied_to": "all_models",
        "models": metrics_df.to_dict(orient="records"),
        "training_rows": len(x_train),
        "training_years": train_years if train_years else [],
        "created_at": datetime.datetime.now().isoformat(),
    }

    metadata_file = config.paths.models_dir / "model_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(model_metadata, f, indent=2)

    if config.train.run_anomaly_detection:
        best_model = cargar_modelo(best_model_name)
        if best_model is not None:
            _ejecutar_deteccion_anomalias(
                best_model_name, best_model, x_train, y_train, contrato
            )


if __name__ == "__main__":
    ejecutar_entrenamiento()
