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
from src.utils_rutas import imprimir_fase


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


def obtener_filtros_dataset(lap_ids: list[str] | None = None) -> list[tuple[str, str, object]] | None:
    """Construye filtros parquet para el subconjunto pedido.

    Recibe:
        lap_ids: Lista de identificadores de vuelta que se quiere cargar o filtrar.

    Devuelve:
        Una lista con los elementos resultantes o `None` si no hay resultado.
    """
    filtros: list[tuple[str, str, object]] = []

    if TRAIN_YEARS:
        filtros.append(("Year", "in", list(TRAIN_YEARS)))
    if lap_ids:
        filtros.append(("LapUID", "in", lap_ids))

    return filtros or None


def cargar_metadatos_division(lap_ids: list[str]) -> pd.DataFrame:
    """Carga el numero de filas por vuelta y su ano para muestrear sin leer todas las columnas.

    Recibe:
        lap_ids: Lista de identificadores de vuelta que se quiere cargar o filtrar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    metadatos = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID", "Year", config.TARGET_COLUMN],
        filters=obtener_filtros_dataset(lap_ids),
    )
    metadatos = metadatos.replace([np.inf, -np.inf], np.nan)
    metadatos = metadatos.dropna(subset=[config.TARGET_COLUMN])

    metadatos_vuelta = (
        metadatos.groupby("LapUID", sort=False)
        .agg(
            Year=("Year", "first"),
            row_count=(config.TARGET_COLUMN, "size"),
        )
        .reset_index()
    )
    return metadatos_vuelta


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
            nombres_variables = ranking["feature"].dropna().astype(str).tolist()
            if nombres_variables:
                return nombres_variables

    if SELECTED_TSFEL_FILE.exists():
        with open(SELECTED_TSFEL_FILE, "r", encoding="utf-8") as archivo:
            variables_seleccionadas = json.load(archivo)
        if isinstance(variables_seleccionadas, list):
            return [str(variable) for variable in variables_seleccionadas]

    return None


def dividir_por_vuelta() -> tuple[list[str], list[str]]:
    """Divide el dataset en train y test usando grupos completos de LapUID.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    identificadores_vuelta = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=["LapUID"],
        filters=obtener_filtros_dataset(),
    )["LapUID"].drop_duplicates()
    if len(identificadores_vuelta) < 2:
        raise ValueError("Se necesitan al menos 2 vueltas para hacer el split train/test.")

    numero_vueltas_test = max(1, int(round(len(identificadores_vuelta) * config.TEST_LAP_RATIO)))
    numero_vueltas_test = min(numero_vueltas_test, len(identificadores_vuelta) - 1)

    vueltas_train, vueltas_test = train_test_split(
        identificadores_vuelta,
        test_size=numero_vueltas_test,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )

    return sorted(vueltas_train.tolist()), sorted(vueltas_test.tolist())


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
    informacion_division = {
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

    with open(SPLIT_INFO_FILE, "w", encoding="utf-8") as archivo:
        json.dump(informacion_division, archivo, indent=2)


def obtener_columnas_entrenamiento() -> list[str]:
    """Lee el esquema parquet y descarta columnas que no usa entrenamiento.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    columnas_esquema = pq.ParquetFile(FINAL_DATASET_FILE).schema.names
    columnas = [columna for columna in columnas_esquema if columna not in DROP_COLUMNS]

    if not TRAIN_TSFEL_MAX_FEATURES:
        return columnas

    variables_tsfel_clasificadas = cargar_nombres_tsfel_clasificados()
    if not variables_tsfel_clasificadas:
        print("Se ignora el limite TSFEL: no existe ranking o seleccion previa.")
        return columnas

    variables_tsfel_seleccionadas = set(variables_tsfel_clasificadas[:TRAIN_TSFEL_MAX_FEATURES])
    columnas_recortadas: list[str] = []

    for nombre_columna in columnas:
        if nombre_columna in variables_tsfel_seleccionadas:
            columnas_recortadas.append(nombre_columna)
            continue

        if nombre_columna in variables_tsfel_clasificadas:
            continue

        columnas_recortadas.append(nombre_columna)

    print(
        f"Entrenando con {len(variables_tsfel_seleccionadas):,} variables TSFEL "
        f"(top {TRAIN_TSFEL_MAX_FEATURES} del ranking guardado)."
    )
    return columnas_recortadas


def cargar_tabla_division(lap_ids: list[str], columns: list[str]) -> pd.DataFrame:
    """Carga un split desde parquet sin materializar el dataset completo.

    Recibe:
        lap_ids: Lista de identificadores de vuelta que se quiere cargar o filtrar.
        columns: Columnas que se deben leer desde parquet.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    datos = pd.read_parquet(
        FINAL_DATASET_FILE,
        columns=columns,
        filters=obtener_filtros_dataset(lap_ids),
    )
    datos = datos.replace([np.inf, -np.inf], np.nan)
    datos = datos.dropna(subset=[config.TARGET_COLUMN]).copy()

    for nombre_columna in datos.select_dtypes(include=["bool"]).columns:
        datos[nombre_columna] = datos[nombre_columna].astype("int8")

    columnas_float = datos.select_dtypes(include=["float64"]).columns
    if len(columnas_float) > 0:
        datos[columnas_float] = datos[columnas_float].astype("float32")

    columnas_enteras = datos.select_dtypes(include=["int64"]).columns
    for nombre_columna in columnas_enteras:
        datos[nombre_columna] = pd.to_numeric(datos[nombre_columna], downcast="integer")

    for nombre_columna in datos.select_dtypes(include=["object"]).columns:
        valor_relleno = "" if nombre_columna == "LapUID" else "Unknown"
        datos[nombre_columna] = datos[nombre_columna].fillna(valor_relleno)

    for nombre_columna in CATEGORICAL_COLUMNS:
        if nombre_columna in datos.columns:
            datos[nombre_columna] = datos[nombre_columna].astype("string").fillna("Unknown")

    return datos.fillna(0)


def _elegir_vueltas_para_objetivo(
    metadatos_vueltas: pd.DataFrame,
    objetivo_filas: int,
    semilla: int,
) -> tuple[list[str], int]:
    """Selecciona vueltas completas hasta aproximarse al objetivo de filas.

    Recibe:
        metadatos_vueltas: Tabla con metadatos y tamano de cada vuelta.
        objetivo_filas: Numero objetivo de filas que se quiere aproximar.
        semilla: Semilla aleatoria usada para muestrear.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    if metadatos_vueltas.empty:
        return [], 0

    vueltas_barajadas = metadatos_vueltas.sample(frac=1.0, random_state=semilla).reset_index(drop=True)
    vueltas_seleccionadas: list[str] = []
    filas_seleccionadas = 0

    for _, fila_vuelta in vueltas_barajadas.iterrows():
        identificador_vuelta = str(fila_vuelta["LapUID"])
        filas_vuelta = int(fila_vuelta["row_count"])

        if vueltas_seleccionadas and filas_seleccionadas >= objetivo_filas:
            break

        vueltas_seleccionadas.append(identificador_vuelta)
        filas_seleccionadas += filas_vuelta

    return vueltas_seleccionadas, filas_seleccionadas


def muestrear_vueltas_por_ano(
    metadatos_vueltas: pd.DataFrame,
    max_filas: int | None,
    nombre_split: str,
) -> tuple[list[str], int]:
    """Recorta por vueltas completas y mantiene representacion de cada ano.

    Recibe:
        metadatos_vueltas: Tabla con metadatos y tamano de cada vuelta.
        max_filas: Numero maximo de filas deseadas. Puede ser `None`.
        nombre_split: Nombre del subconjunto que se esta procesando.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    total_filas = int(metadatos_vueltas["row_count"].sum()) if not metadatos_vueltas.empty else 0
    if max_filas is None or total_filas <= max_filas:
        return sorted(metadatos_vueltas["LapUID"].astype(str).tolist()), total_filas

    print(
        f"El split {nombre_split} se reduce de {total_filas:,} a unas {max_filas:,} filas "
        "muestreando vueltas completas y manteniendo anos."
    )

    vueltas_seleccionadas: list[str] = []
    filas_seleccionadas = 0
    grupos_restantes: list[pd.DataFrame] = []

    for desplazamiento_ano, (_, bloque_ano) in enumerate(metadatos_vueltas.groupby("Year", sort=True), start=1):
        filas_ano = int(bloque_ano["row_count"].sum())
        objetivo_ano = max(1, int(round(max_filas * filas_ano / total_filas)))
        vueltas_ano, filas_ano_seleccionadas = _elegir_vueltas_para_objetivo(
            metadatos_vueltas=bloque_ano,
            objetivo_filas=objetivo_ano,
            semilla=config.RANDOM_STATE + desplazamiento_ano,
        )
        vueltas_seleccionadas.extend(vueltas_ano)
        filas_seleccionadas += filas_ano_seleccionadas
        grupos_restantes.append(bloque_ano[~bloque_ano["LapUID"].isin(vueltas_ano)])

    if filas_seleccionadas < max_filas and grupos_restantes:
        vueltas_restantes = pd.concat(grupos_restantes, ignore_index=True)
        vueltas_extra, filas_extra = _elegir_vueltas_para_objetivo(
            metadatos_vueltas=vueltas_restantes,
            objetivo_filas=max_filas - filas_seleccionadas,
            semilla=config.RANDOM_STATE + 10_000,
        )
        vueltas_seleccionadas.extend(vueltas_extra)
        filas_seleccionadas += filas_extra

    return sorted(set(vueltas_seleccionadas)), filas_seleccionadas


def armonizar_categorias_train_test(
    variables_train: pd.DataFrame,
    variables_test: pd.DataFrame,
    columnas_categoricas: list[str],
) -> None:
    """Alinea las categorias presentes en train y test para codificarlas de forma consistente.

    Recibe:
        variables_train: Tabla de variables del conjunto de entrenamiento.
        variables_test: Tabla de variables del conjunto de test.
        columnas_categoricas: Lista de columnas categoricas a armonizar.

    Devuelve:
        No devuelve ningun valor.
    """
    for nombre_columna in columnas_categoricas:
        valores_train = variables_train[nombre_columna].astype("string").fillna("Unknown")
        valores_test = variables_test[nombre_columna].astype("string").fillna("Unknown")
        categorias = pd.Index(valores_train.unique()).union(pd.Index(valores_test.unique()))

        variables_train[nombre_columna] = pd.Categorical(valores_train, categories=categorias)
        variables_test[nombre_columna] = pd.Categorical(valores_test, categories=categorias)


def preparar_variables(
    datos_train: pd.DataFrame,
    datos_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Prepara variables, target y metadatos para train y test.

    Recibe:
        datos_train: DataFrame del subconjunto de entrenamiento.
        datos_test: DataFrame del subconjunto de test.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    columnas_descartar = ["LapUID", config.TARGET_COLUMN]
    columnas_presentes_train = [columna for columna in columnas_descartar if columna in datos_train.columns]
    columnas_presentes_test = [columna for columna in columnas_descartar if columna in datos_test.columns]

    variables_train = datos_train.drop(columns=columnas_presentes_train)
    variables_test = datos_test.drop(columns=columnas_presentes_test)

    y_train = datos_train[config.TARGET_COLUMN].astype("float32")
    y_test = datos_test[config.TARGET_COLUMN].astype("float32")

    columnas_categoricas_activas = [columna for columna in CATEGORICAL_COLUMNS if columna in variables_train.columns]
    armonizar_categorias_train_test(variables_train, variables_test, columnas_categoricas_activas)

    variables_train_codificadas = pd.get_dummies(
        variables_train,
        columns=columnas_categoricas_activas,
        drop_first=False,
        dtype=np.int8,
    )
    variables_test_codificadas = pd.get_dummies(
        variables_test,
        columns=columnas_categoricas_activas,
        drop_first=False,
        dtype=np.int8,
    )
    variables_test_codificadas = variables_test_codificadas.reindex(
        columns=variables_train_codificadas.columns,
        fill_value=0,
    )

    columnas_info_disponibles = [columna for columna in PREDICTION_INFO_COLUMNS if columna in datos_test.columns]
    informacion_test = datos_test[columnas_info_disponibles].copy()
    return variables_train_codificadas, variables_test_codificadas, y_train, y_test, informacion_test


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


def construir_modelos(filas_train: int) -> dict[str, object]:
    """Construye los modelos configurados para entrenamiento.

    Recibe:
        filas_train: Numero de filas disponibles para entrenar.

    Devuelve:
        Un diccionario con los datos generados.
    """
    modelos: dict[str, object] = {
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
            max_samples=min(RANDOM_FOREST_MAX_SAMPLES, filas_train) if RANDOM_FOREST_MAX_SAMPLES else None,
        ),
    }

    if not config.TRAIN_EXTRA_MODEL:
        return modelos

    try:
        from xgboost import XGBRegressor

        modelos["XGBoost"] = XGBRegressor(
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

    return modelos


def entrenar_y_predecir_modelo(
    nombre_modelo: str,
    modelo: object,
    variables_train: pd.DataFrame,
    variables_test: pd.DataFrame,
    variables_train_escaladas,
    variables_test_escaladas,
    y_train: pd.Series,
) -> np.ndarray:
    """Entrena un modelo y devuelve sus predicciones sobre test.

    Recibe:
        nombre_modelo: Nombre del modelo que se quiere usar.
        modelo: Instancia del modelo que se quiere entrenar o usar.
        variables_train: Matriz de entrenamiento sin escalar o ya codificada.
        variables_test: Matriz de test sin escalar o ya codificada.
        variables_train_escaladas: Matriz de entrenamiento escalada.
        variables_test_escaladas: Matriz de test escalada.
        y_train: Serie objetivo del entrenamiento.

    Devuelve:
        Resultado tipado como `np.ndarray`.
    """
    if nombre_modelo == "LinearRegression" and config.LINEAR_REGRESSION_USE_SCALING:
        modelo.fit(variables_train_escaladas, y_train)
        return modelo.predict(variables_test_escaladas)

    modelo.fit(variables_train, y_train)
    return modelo.predict(variables_test)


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

    vueltas_train, vueltas_test = dividir_por_vuelta()
    metadatos_train = cargar_metadatos_division(vueltas_train)
    metadatos_test = cargar_metadatos_division(vueltas_test)

    filas_train_completas = int(metadatos_train["row_count"].sum())
    filas_test_completas = int(metadatos_test["row_count"].sum())

    vueltas_train_muestreadas, _ = muestrear_vueltas_por_ano(metadatos_train, TRAIN_MAX_ROWS, "train")
    vueltas_test_muestreadas, _ = muestrear_vueltas_por_ano(metadatos_test, TEST_MAX_ROWS, "test")

    columnas_entrenamiento = obtener_columnas_entrenamiento()

    datos_train = cargar_tabla_division(vueltas_train_muestreadas, columnas_entrenamiento)
    datos_test = cargar_tabla_division(vueltas_test_muestreadas, columnas_entrenamiento)

    if datos_train.empty or datos_test.empty:
        print("El split train/test queda vacio tras cargar el dataset final.")
        return

    guardar_informacion_division(
        train_laps=vueltas_train,
        test_laps=vueltas_test,
        train_rows=filas_train_completas,
        test_rows=filas_test_completas,
        sampled_train_rows=len(datos_train),
        sampled_test_rows=len(datos_test),
        sampled_train_laps=vueltas_train_muestreadas,
        sampled_test_laps=vueltas_test_muestreadas,
    )

    x_train, x_test, y_train, y_test, informacion_test = preparar_variables(datos_train, datos_test)
    del datos_train
    del datos_test
    gc.collect()

    usar_escalado = config.LINEAR_REGRESSION_USE_SCALING and (
        LINEAR_SCALING_MAX_ROWS is None or len(x_train) <= LINEAR_SCALING_MAX_ROWS
    )

    escalador = StandardScaler(copy=False)
    if config.LINEAR_REGRESSION_USE_SCALING and LINEAR_SCALING_MAX_ROWS is not None and not usar_escalado:
        print(
            f"Se omite StandardScaler porque train tiene {len(x_train):,} filas. "
            f"Sube config.LINEAR_SCALING_MAX_ROWS si quieres forzar escalado."
        )

    if usar_escalado:
        variables_train_escaladas = escalador.fit_transform(x_train)
        variables_test_escaladas = escalador.transform(x_test)
    else:
        variables_train_escaladas = x_train
        variables_test_escaladas = x_test

    modelos = construir_modelos(len(x_train))

    filas_metricas: list[dict[str, object]] = []
    predicciones = informacion_test.copy()
    predicciones["y_true"] = y_test.values

    for nombre_modelo, modelo in modelos.items():
        print(f"Entrenando modelo: {nombre_modelo}")
        prediccion_modelo = entrenar_y_predecir_modelo(
            nombre_modelo=nombre_modelo,
            modelo=modelo,
            variables_train=x_train,
            variables_test=x_test,
            variables_train_escaladas=variables_train_escaladas,
            variables_test_escaladas=variables_test_escaladas,
            y_train=y_train,
        )

        metricas = calcular_metricas(y_test, prediccion_modelo)
        metricas["model"] = nombre_modelo
        filas_metricas.append(metricas)

        predicciones[f"y_pred_{nombre_modelo}"] = prediccion_modelo
        joblib.dump(modelo, config.MODELS_DIR / f"{nombre_modelo}.joblib")

    if config.LINEAR_REGRESSION_USE_SCALING:
        joblib.dump(escalador, config.MODELS_DIR / "linear_scaler.joblib")

    tabla_metricas = pd.DataFrame(filas_metricas).sort_values("RMSE")
    tabla_metricas.to_csv(METRICS_CSV_FILE, index=False)
    tabla_metricas.to_json(METRICS_JSON_FILE, orient="records", indent=2)
    predicciones.to_parquet(PREDICTIONS_FILE, index=False)

    print(f"CSV de metricas guardado en: {METRICS_CSV_FILE}")
    print(f"JSON de metricas guardado en: {METRICS_JSON_FILE}")
    print(f"Predicciones guardadas en: {PREDICTIONS_FILE}")
    print(f"Modelos guardados en: {config.MODELS_DIR}")


if __name__ == "__main__":
    ejecutar_entrenamiento()
