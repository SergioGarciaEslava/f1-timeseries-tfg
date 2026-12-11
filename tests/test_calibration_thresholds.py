import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import config
from src.data.quality import COLUMNAS_CALIDAD_DATOS
from src.train.detect_anomalies import (
    ANOMALY_RESULT_DTYPES,
    construir_entradas_puntuacion_con_contrato,
    construir_info_puntuacion,
    normalizar_schema_resultados_puntuacion,
)
from src.train.explain_model import _resolver_ruta_scaler
from src.train.preprocessing import construir_contrato_features, preparar_variables
from src.train.train_baseline import (
    _formatear_ruta_artefacto,
    _seleccionar_mejor_modelo,
    calcular_residuos_calibracion,
)


def _objetivo(x: np.ndarray) -> np.ndarray:
    return 3.0 * x[:, 0] + 2.0 * x[:, 1] - x[:, 2]


def test_umbral_de_calibracion_evita_compresion_in_sample():
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(400, 6))
    x_calibration = rng.normal(loc=1.5, scale=1.2, size=(250, 6))
    y_train = _objetivo(x_train) + rng.normal(scale=4.0, size=400)
    y_calibration = _objetivo(x_calibration) + rng.normal(scale=4.0, size=250)

    scaler = StandardScaler().fit(x_train)
    x_train_sc = scaler.transform(x_train)
    model = DecisionTreeRegressor(max_depth=12, random_state=42)
    model.fit(x_train_sc, y_train)

    in_sample_error = np.abs(model.predict(x_train_sc) - y_train)
    in_sample_threshold = float(np.quantile(in_sample_error, 0.99))

    prediction_error, absolute_error = calcular_residuos_calibracion(
        model,
        pd.DataFrame(x_calibration),
        pd.Series(y_calibration),
        scaler=scaler,
    )
    calibration_threshold = float(np.quantile(absolute_error, 0.99))

    assert calibration_threshold > in_sample_threshold
    assert np.allclose(
        prediction_error,
        model.predict(scaler.transform(x_calibration)) - y_calibration,
    )


def _crear_tabla_con_calidad() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "LapUID": ["lap_a", "lap_b", "lap_c"],
            "Year": [2021, 2021, 2021],
            "GP": ["Bahrain", "Bahrain", "Bahrain"],
            "Driver": ["HAM", "HAM", "HAM"],
            "Team": ["Mercedes", "Mercedes", "Mercedes"],
            "Compound": ["SOFT", "SOFT", "SOFT"],
            "FreshTyre": [True, True, True],
            "LapNumber": [1, 2, 3],
            "SampleInLap": [0, 1, 2],
            "Time": [0.0, 1.0, 2.0],
            config.train.target_column: [25.0, 26.0, 27.0],
            "Speed": [100.0, 110.0, 120.0],
            "quality_throttle_sentinel": [0, 1, 0],
            "quality_raw_gap": [0, 0, 1],
            "quality_position_stale": [0, 0, 0],
            "quality_car_data_frozen": [0, 0, 0],
            "quality_kinematic_inconsistent": [0, 0, 0],
            "quality_speed_spike": [0, 0, 0],
            "quality_is_clean": [1, 0, 0],
        }
    )


def test_calidad_pasa_a_metadatos_de_scoring_sin_entrar_en_features():
    train_data = _crear_tabla_con_calidad()
    x_train, _, _, _, _ = preparar_variables(train_data, train_data)
    contrato = construir_contrato_features(train_data, x_train)

    x_score, _, score_info = construir_entradas_puntuacion_con_contrato(
        train_data, contrato
    )

    for column in COLUMNAS_CALIDAD_DATOS:
        assert column in score_info.columns
        assert column not in x_score.columns
        assert column not in contrato["training_columns"]
        assert column not in contrato["encoded_feature_order"]
    assert list(x_score.columns) == contrato["encoded_feature_order"]


def test_info_de_puntuacion_incluye_calidad_y_dtypes_de_resultado():
    score_data = _crear_tabla_con_calidad()

    info = construir_info_puntuacion(score_data)
    normalized = normalizar_schema_resultados_puntuacion(info)

    for column in COLUMNAS_CALIDAD_DATOS:
        assert column in info.columns
        assert column in normalized.columns
        assert str(normalized[column].dtype) == "Int8"
        assert ANOMALY_RESULT_DTYPES[column] == "Int8"


def test_info_de_puntuacion_omite_calidad_ausente_en_parquet_legacy():
    legacy = _crear_tabla_con_calidad().drop(columns=COLUMNAS_CALIDAD_DATOS)

    info = construir_info_puntuacion(legacy)

    for column in COLUMNAS_CALIDAD_DATOS:
        assert column not in info.columns


def test_seleccionar_mejor_modelo_no_usa_test_para_desempatar_optuna():
    best_params = {
        "XGBoost": {"best_rmse_cv": 1.000},
        "LightGBM": {"best_rmse_cv": 1.005},
    }
    metrics_df = pd.DataFrame(
        [
            {"model": "LightGBM", "RMSE": 0.900},
            {"model": "XGBoost", "RMSE": 1.100},
        ]
    )

    winner, metric, score = _seleccionar_mejor_modelo(
        best_params, pd.DataFrame(), metrics_df
    )

    assert winner == "XGBoost"
    assert metric == "RMSE_CV_optuna"
    assert score == 1.000


def test_ruta_scaler_funciona_con_directorio_externo_al_repo(tmp_path):
    external_scaler = tmp_path / "external_data" / "models" / "linear_scaler.joblib"
    external_scaler.parent.mkdir(parents=True)
    external_scaler.write_bytes(b"fake")

    serialized = _formatear_ruta_artefacto(external_scaler)
    resolved = _resolver_ruta_scaler(serialized)

    assert resolved == external_scaler
    assert resolved.exists()
