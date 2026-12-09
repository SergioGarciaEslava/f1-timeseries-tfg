"""Explicabilidad del modelo usando SHAP."""

import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import config
from src.train.artifact_paths import FINAL_DATASET_FILE, SPLIT_INFO_FILE
from src.train.data_loading import (
    cargar_metadatos_division,
    cargar_tabla_division,
    dividir_por_vuelta,
    muestrear_vueltas_por_ano,
    obtener_columnas_entrenamiento,
)
from src.train.preprocessing import reconstruir_matriz_features
from src.utils import asegurar_directorios, imprimir_fase

METADATA_FILE = config.paths.models_dir / "model_metadata.json"
CONTRACT_FILE = config.paths.models_dir / "feature_columns.json"
ANOMALIES_FILE = config.paths.anomaly_dir / "top_anomalous_samples.parquet"
SHAP_LOCAL_FILE = config.paths.artifacts_dir / "explainability" / "shap_local.parquet"
SHAP_GLOBAL_FILE = config.paths.artifacts_dir / "explainability" / "shap_global.parquet"
SHAP_SUMMARY_FILE = config.paths.artifacts_dir / "explainability" / "shap_summary.json"


# Modelos basados en arboles soportados por shap.TreeExplainer. El modelo
# ganador siempre es uno de estos; cualquier otro tipo provoca un ValueError.
_TREE_MODEL_CLASSES = {
    "RandomForestRegressor",
    "DecisionTreeRegressor",
    "HistGradientBoostingRegressor",
    "GradientBoostingRegressor",
    "ExtraTreesRegressor",
    "XGBRegressor",
    "LGBMRegressor",
}


def construir_shap_local_top(
    shap_values: np.ndarray,
    top_samples: pd.DataFrame,
    feature_names: list[str],
    max_features: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for i in range(len(top_samples)):
        row = top_samples.iloc[i]
        for j, feature in enumerate(feature_names):
            shap_value = float(shap_values[i, j])
            rows.append(
                {
                    "LapUID": row["LapUID"],
                    "SampleInLap": row["SampleInLap"],
                    "Year": row.get("Year"),
                    "GP": row.get("GP"),
                    "Driver": row.get("Driver"),
                    "LapNumber": row.get("LapNumber"),
                    "feature": feature,
                    "shap_value": shap_value,
                    "abs_shap_value": abs(shap_value),
                }
            )
    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["LapUID", "SampleInLap", "abs_shap_value"],
        ascending=[True, True, False],
    )
    result = result.groupby(["LapUID", "SampleInLap"]).head(max_features).copy()
    result["rank"] = result.groupby(["LapUID", "SampleInLap"]).cumcount() + 1
    return result


def construir_shap_global(
    shap_values: np.ndarray,
    feature_names: list[str],
    model_name: str,
    sample_size: int,
) -> pd.DataFrame:
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    mean_shap = np.mean(shap_values, axis=0)
    result = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
            "mean_shap": mean_shap,
            "model": model_name,
            "sample_size": sample_size,
        }
    )
    result["rank"] = result["mean_abs_shap"].rank(ascending=False).astype(int)
    return result.sort_values("rank").reset_index(drop=True)


def _crear_explainer(modelo) -> tuple[object, str]:
    """Crea el TreeExplainer SHAP para el modelo seleccionado.

    El modelo ganador siempre es tree-based: Optuna solo optimiza RandomForest,
    HistGradientBoosting, XGBoost y LightGBM, y la regresion lineal es un baseline
    que nunca gana la seleccion. Si llegara un modelo no soportado lo senalamos en
    vez de degradar a otro explainer silenciosamente.
    """
    nombre_clase = type(modelo).__name__
    if nombre_clase not in _TREE_MODEL_CLASSES:
        raise ValueError(
            f"Solo se admiten modelos de arbol para SHAP (TreeExplainer); recibido "
            f"'{nombre_clase}'. Modelos soportados: {sorted(_TREE_MODEL_CLASSES)}."
        )
    return shap.TreeExplainer(modelo), "TreeExplainer"


def _verificar_prerrequisitos() -> tuple[dict, dict, pd.DataFrame] | None:
    """Verifica que existan el contrato, los metadatos y las anomalias antes de correr SHAP."""
    missing = []
    if not METADATA_FILE.exists():
        missing.append("model_metadata.json")
    if not CONTRACT_FILE.exists():
        missing.append("feature_columns.json")
    if not ANOMALIES_FILE.exists():
        missing.append("top_anomalous_samples.parquet")
    if not FINAL_DATASET_FILE.exists():
        missing.append("final_dataset.parquet")

    if missing:
        print(f"Faltan prerrequisitos para explicabilidad: {', '.join(missing)}")
        return None

    with open(METADATA_FILE, "r") as f:
        metadata = json.load(f)

    with open(CONTRACT_FILE, "r") as f:
        contrato = json.load(f)

    anomalias = pd.read_parquet(ANOMALIES_FILE)

    return metadata, contrato, anomalias


def _resolver_ruta_scaler(scaler_ref: str) -> Path:
    """Resuelve la ruta del scaler tanto dentro del repo como con F1_DATA_DIR externo."""
    raw_path = Path(scaler_ref)
    if raw_path.is_absolute() and raw_path.exists():
        return raw_path

    project_candidate = config.paths.project_root / raw_path
    if project_candidate.exists():
        return project_candidate

    return config.paths.models_dir / raw_path.name


def _obtener_vueltas_train_guardadas() -> list[str]:
    """Usa las vueltas de train persistidas si existen para mantener coherencia."""
    if SPLIT_INFO_FILE.exists():
        with open(SPLIT_INFO_FILE, "r", encoding="utf-8") as file:
            split_info = json.load(file)
        saved_laps = split_info.get("sampled_train_laps") or split_info.get(
            "train_laps"
        )
        if saved_laps:
            return [str(lap) for lap in saved_laps]

    train_laps, _, _ = dividir_por_vuelta()
    return train_laps


def _obtener_background_train(contrato: dict) -> pd.DataFrame:
    """Muestrea un conjunto aleatorio de train para SHAP global y background."""
    train_laps = _obtener_vueltas_train_guardadas()
    train_meta = cargar_metadatos_division(
        train_laps,
        solo_calidad_limpia=config.quality.filter_train_on_clean_quality,
    )

    filas_objetivo = (
        max(
            config.explainability.global_sample_size,
            config.explainability.background_samples,
        )
        * 2
    )
    laps_sample, _ = muestrear_vueltas_por_ano(train_meta, filas_objetivo, "shap")

    cols_necesarias = list(
        set(
            contrato["training_columns"]
            + ["LapUID", "SampleInLap", "Year", "GP", "Driver", "LapNumber"]
        )
    )
    raw_train = cargar_tabla_division(
        laps_sample,
        cols_necesarias,
        solo_calidad_limpia=config.quality.filter_train_on_clean_quality,
    )

    sample_size = min(len(raw_train), config.explainability.global_sample_size)
    if sample_size == 0:
        return pd.DataFrame()

    raw_train_sample = raw_train.sample(
        n=sample_size, random_state=config.explainability.random_state
    )

    return raw_train_sample


def ejecutar_explicabilidad() -> None:
    """Fase 7: Calcula SHAP local para top anomalias y SHAP global para el modelo."""
    imprimir_fase("PHASE 7 - EXPLAINABILITY (SHAP)")

    prerrequisitos = _verificar_prerrequisitos()
    if prerrequisitos is None:
        return

    metadata, contrato, anomalias = prerrequisitos

    asegurar_directorios([config.paths.artifacts_dir / "explainability"])

    best_model_name = metadata["best_model_name"]
    model_path = config.paths.models_dir / f"{best_model_name}.joblib"
    scaler_path = _resolver_ruta_scaler(metadata["scaler_file"])

    if not model_path.exists() or not scaler_path.exists():
        print("Archivos del modelo o scaler no encontrados.")
        return

    print(f"Cargando modelo {best_model_name} y scaler...")
    modelo = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print("Cargando muestra global de entrenamiento...")
    raw_train_sample = _obtener_background_train(contrato)

    if raw_train_sample.empty:
        print("No se encontraron datos de entrenamiento para background SHAP.")
        return

    print(f"Reconstruyendo matriz global ({len(raw_train_sample)} filas)...")
    X_global_reconstruido = reconstruir_matriz_features(raw_train_sample, contrato)
    X_global_escalado = scaler.transform(X_global_reconstruido)

    explainer, explainer_name = _crear_explainer(modelo)
    print(f"Iniciando {explainer_name} para {best_model_name}...")

    print("Calculando SHAP Global...")
    shap_values_global = explainer(X_global_escalado)
    matriz_shap_global = shap_values_global.values

    # Generar DataFrame Global
    nombres_features = contrato["encoded_feature_order"]
    mean_abs_shap = np.mean(np.abs(matriz_shap_global), axis=0)
    mean_shap = np.mean(matriz_shap_global, axis=0)

    df_global = pd.DataFrame(
        {
            "feature": nombres_features,
            "mean_abs_shap": mean_abs_shap,
            "mean_shap": mean_shap,
        }
    )
    df_global["model"] = best_model_name
    df_global["sample_size"] = len(raw_train_sample)
    df_global = df_global.sort_values("mean_abs_shap", ascending=False)
    df_global["rank"] = range(1, len(df_global) + 1)

    df_global.to_parquet(SHAP_GLOBAL_FILE, index=False)
    print(f"SHAP Global guardado en {SHAP_GLOBAL_FILE.name}")

    print("Calculando SHAP Local para anomalias...")
    # Seleccionamos las top N anomalias
    top_samples = anomalias.head(config.explainability.top_samples)

    # Cargamos el dataset crudo y hacemos merge para recuperar las features de esas muestras especificas
    print(f"Recuperando filas crudas para las {len(top_samples)} anomalias...")
    # Para ser eficientes con memoria, filtramos al cargar el parquet usando pyarrow
    # obteniendo los LapUID que nos interesan
    laps_objetivo = top_samples["LapUID"].unique().tolist()
    raw_dataset = pd.read_parquet(
        FINAL_DATASET_FILE, filters=[("LapUID", "in", laps_objetivo)]
    )

    # Hacemos join exacto por muestra. Arrastramos los metadatos de top_samples en el
    # mismo merge para que queden alineados por fila con raw_anomalias (y por tanto con
    # las matrices SHAP), en vez de accederlos por posicion (que se desalinea si el
    # merge inner descarta filas).
    meta_cols = [
        col
        for col in ["LapUID", "SampleInLap", "Year", "GP", "Driver", "LapNumber"]
        if col in top_samples.columns
    ]
    raw_anomalias = pd.merge(
        top_samples[meta_cols],
        raw_dataset,
        on=["LapUID", "SampleInLap"],
        how="inner",
        suffixes=("", "_raw"),
    )

    print(f"Reconstruyendo matriz local ({len(raw_anomalias)} filas)...")
    X_local_reconstruido = reconstruir_matriz_features(raw_anomalias, contrato)
    X_local_escalado = scaler.transform(X_local_reconstruido)

    print("Calculando SHAP Local...")
    shap_values_local = explainer(X_local_escalado)
    matriz_shap_local = shap_values_local.values

    # Generar DataFrame Local en formato largo (long format)
    resultados_locales = []

    for i in range(len(raw_anomalias)):
        fila = raw_anomalias.iloc[i]
        lap_uid = fila["LapUID"]
        sample_in_lap = fila["SampleInLap"]

        # Metadatos alineados por fila (provienen de top_samples via merge por claves).
        row_year = fila.get("Year", np.nan)
        row_gp = fila.get("GP", "")
        row_driver = fila.get("Driver", "")
        row_lap = fila.get("LapNumber", np.nan)

        for j, nombre_feature in enumerate(nombres_features):
            shap_val = matriz_shap_local[i, j]

            # Recuperamos el valor pre-scaler de la matriz reconstruida OHE para features numericas continuas
            # Si era numerica continua, el valor real pre-scaler estara en X_local_reconstruido
            # Si es categorica OHE, sera 0 o 1 en X_local_reconstruido.
            # NOTA: no podemos reconstruir facilmente el pre-OHE (ej. "GP=Bahrain" = "Bahrain") de vuelta
            # desde la matriz OHE para cada columna, asi que dejamos el OHE (ej. "GP_Bahrain" = 1)
            raw_val = X_local_reconstruido.iloc[i, j]
            feat_val = X_local_escalado[i, j]

            resultados_locales.append(
                {
                    "LapUID": lap_uid,
                    "Year": row_year,
                    "GP": row_gp,
                    "Driver": row_driver,
                    "LapNumber": row_lap,
                    "SampleInLap": sample_in_lap,
                    "feature": nombre_feature,
                    "feature_value": float(feat_val),
                    "raw_feature_value": float(raw_val),
                    "shap_value": float(shap_val),
                    "abs_shap_value": abs(float(shap_val)),
                    "model": best_model_name,
                }
            )

    df_shap_local = pd.DataFrame(resultados_locales)

    # Filtramos para quedarnos solo con el top N por muestra
    df_shap_local = df_shap_local.sort_values(
        ["LapUID", "SampleInLap", "abs_shap_value"], ascending=[True, True, False]
    )

    # Nos quedamos con las N primeras de cada grupo (muestra)
    df_shap_local_top = (
        df_shap_local.groupby(["LapUID", "SampleInLap"])
        .head(config.explainability.max_features_per_sample)
        .copy()
    )

    # Asignamos rango (1, 2, 3...) local
    df_shap_local_top["rank"] = (
        df_shap_local_top.groupby(["LapUID", "SampleInLap"]).cumcount() + 1
    )

    df_shap_local_top.to_parquet(SHAP_LOCAL_FILE, index=False)
    print(f"SHAP Local guardado en {SHAP_LOCAL_FILE.name}")

    # Resumen JSON
    summary = {
        "status": "ok",
        "model_name": best_model_name,
        "explainer": explainer_name,
        "samples_explained": len(raw_anomalias),
        "max_features_per_sample": config.explainability.max_features_per_sample,
        "background_samples": config.explainability.background_samples,  # No lo usa TreeExplainer activamente, pero se anota
        "global_sample_size": len(raw_train_sample),
        "selection_source": "top_anomalous_samples",
        "created_at": datetime.datetime.now().isoformat(),
        "notes": "SHAP computed only for top anomaly samples and a global train sample, not for the full dataset.",
    }

    with open(SHAP_SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Fase 7 finalizada. Metadatos en {SHAP_SUMMARY_FILE.name}")


if __name__ == "__main__":
    ejecutar_explicabilidad()
