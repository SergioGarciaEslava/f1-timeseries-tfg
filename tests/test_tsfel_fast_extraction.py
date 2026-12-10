"""Tests de equivalencia exacta y paralelismo del extractor rapido TSFEL."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import tsfel
from tsfel.feature_extraction.calc_features import load_combined_feature_modules

from src.config import config
from src.data import feature_selection
from src.data.feature_selection import construir_matriz_tsfel_con_contexto
from src.data.features import (
    _VECTORIZADAS,
    extraer_variables_tsfel_por_vuelta,
    obtener_columnas_entrada_tsfel,
    preparar_tabla_entrada_tsfel,
)


def _crear_vuelta_sintetica(n_rows: int = 45, seed: int = 7) -> pd.DataFrame:
    """Construye una vuelta con tramos variables, mesetas constantes y NaN/inf."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n_rows)
    speed = 220.0 + 40.0 * np.sin(idx / 5.0) + rng.normal(0.0, 1.5, n_rows)
    throttle = np.full(n_rows, 100.0)
    ramp_end = min(25, n_rows)
    if ramp_end > 15:
        throttle[15:ramp_end] = np.linspace(100.0, 20.0, ramp_end - 15)
    rpm = 10500.0 + 1200.0 * np.cos(idx / 4.0)
    accel = np.gradient(speed / 3.6)
    angle = np.abs(0.08 * np.sin(idx / 3.0))
    lat_accel = (speed / 3.6) ** 2 * (0.004 + 0.003 * np.abs(np.cos(idx / 6.0)))

    # Inyectamos un NaN y un inf para comprobar limpieza identica
    speed[5] = np.nan
    accel[12] = np.inf

    return pd.DataFrame(
        {
            "SampleInLap": idx,
            "Speed": speed,
            "Throttle": throttle,
            "RPM": rpm,
            "Acceleration": accel,
            "AngleChange": angle,
            "LateralAcceleration": lat_accel,
            "y_speed_residual_mps": rng.normal(0.0, 0.5, n_rows),
            "quality_is_clean": np.ones(n_rows, dtype="int8"),
        }
    )


def _referencia_tsfel(
    lap_data: pd.DataFrame,
    feature_config: dict,
    step_size: int = 1,
) -> pd.DataFrame:
    """Ejecuta TSFEL oficial con n_jobs=None como oraculo de equivalencia."""
    window_size = max(
        2, int(round(config.tsfel.window_meters / config.signal.grid_step_meters))
    )
    spatial_frequency = 1.0 / config.signal.grid_step_meters
    overlap = 1 - (step_size / window_size)
    input_columns = obtener_columnas_entrada_tsfel(lap_data)
    tsfel_input = preparar_tabla_entrada_tsfel(lap_data, input_columns)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = tsfel.time_series_features_extractor(
            feature_config,
            tsfel_input,
            fs=spatial_frequency,
            window_size=window_size,
            overlap=overlap,
            n_jobs=None,
            verbose=0,
        )
    ref.index = lap_data.index[
        window_size - 1 : window_size - 1 + step_size * len(ref) : step_size
    ]
    return ref


def test_equivalencia_exacta_todas_las_estadisticas_tsfel():
    lap = _crear_vuelta_sintetica(n_rows=45, seed=11)
    cfg = tsfel.get_features_by_domain("statistical")

    ref = _referencia_tsfel(lap, cfg, step_size=1)
    fast = extraer_variables_tsfel_por_vuelta(
        lap, selected_features=None, feature_config=cfg
    )

    assert list(fast.columns) == list(ref.columns)
    assert fast.index.equals(ref.index)
    np.testing.assert_allclose(
        fast.to_numpy(dtype=float),
        ref.to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_equivalencia_subconjunto_seleccionado_y_orden():
    lap = _crear_vuelta_sintetica(n_rows=45, seed=19)
    cfg = tsfel.get_features_by_domain("statistical")
    selected = [
        "Throttle_ECDF Percentile Count_0",
        "Throttle_Entropy",
        "LateralAcceleration_ECDF Percentile_1",
        "AngleChange_Histogram mode",
        "Speed_Skewness",
        "Speed_Kurtosis",
        "Throttle_Median absolute deviation",
    ]

    ref = _referencia_tsfel(lap, cfg, step_size=1)[selected]
    fast = extraer_variables_tsfel_por_vuelta(
        lap, selected_features=selected, feature_config=cfg
    )

    assert list(fast.columns) == selected
    assert fast.index.equals(ref.index)
    np.testing.assert_allclose(
        fast.to_numpy(dtype=float),
        ref.to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_equivalencia_step_mayor_que_uno(monkeypatch):
    lap = _crear_vuelta_sintetica(n_rows=52, seed=23)
    cfg = tsfel.get_features_by_domain("statistical")
    monkeypatch.setattr(config.tsfel, "step", 2)

    ref = _referencia_tsfel(lap, cfg, step_size=2)
    fast = extraer_variables_tsfel_por_vuelta(
        lap, selected_features=None, feature_config=cfg
    )

    assert list(fast.columns) == list(ref.columns)
    assert fast.index.equals(ref.index)
    np.testing.assert_allclose(
        fast.to_numpy(dtype=float),
        ref.to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_fallback_dominio_no_estadistico_equivalente():
    lap = _crear_vuelta_sintetica(n_rows=35, seed=31)
    temporal_cfg = tsfel.get_features_by_domain("temporal")
    subset_cfg = {
        "temporal": {
            "Mean diff": temporal_cfg["temporal"]["Mean diff"],
            "Slope": temporal_cfg["temporal"]["Slope"],
        }
    }

    ref = _referencia_tsfel(lap, subset_cfg, step_size=1)
    fast = extraer_variables_tsfel_por_vuelta(
        lap, selected_features=None, feature_config=subset_cfg
    )

    assert list(fast.columns) == list(ref.columns)
    assert fast.index.equals(ref.index)
    np.testing.assert_allclose(
        fast.to_numpy(dtype=float),
        ref.to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_sin_runtime_warnings_en_ventanas_constantes():
    lap = _crear_vuelta_sintetica(n_rows=30, seed=41)
    lap["Throttle"] = 100.0  # completamente constante

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = extraer_variables_tsfel_por_vuelta(lap, selected_features=None)

    assert not result.empty
    precision_warnings = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning)
        and "Precision loss occurred" in str(w.message)
    ]
    assert precision_warnings == []


def _crear_muestra_fase3(n_laps: int = 28, n_rows: int = 20) -> pd.DataFrame:
    laps = []
    for idx in range(n_laps):
        lap = _crear_vuelta_sintetica(n_rows=n_rows, seed=100 + idx)
        lap["LapUID"] = f"2025_Bahrain_VER_L{idx:02d}"
        laps.append(lap)
    return pd.concat(laps, ignore_index=True)


@pytest.mark.parametrize("step", [1, 2])
def test_fase3_paralela_identica_a_secuencial(monkeypatch, step):
    sample_data = _crear_muestra_fase3()
    existing_cols = ["Speed", "Throttle"]
    # Con step=2 los workers `spawn` reimportan config con step=1: el resultado
    # solo coincide si el padre propaga los parametros de extraccion.
    monkeypatch.setattr(config.tsfel, "step", step)

    monkeypatch.setattr(config.pipeline, "parallel_workers", 1)
    feat_seq, target_seq, exist_seq = construir_matriz_tsfel_con_contexto(
        sample_data, existing_feature_columns=existing_cols
    )

    monkeypatch.setattr(config.pipeline, "parallel_workers", 2)
    feat_par, target_par, exist_par = construir_matriz_tsfel_con_contexto(
        sample_data, existing_feature_columns=existing_cols
    )

    assert list(feat_par.columns) == list(feat_seq.columns)
    pd.testing.assert_frame_equal(feat_par, feat_seq, check_exact=False, rtol=1e-12)
    pd.testing.assert_series_equal(target_par, target_seq)
    pd.testing.assert_frame_equal(exist_par, exist_seq)

    assert len(feat_seq) > 0


def test_fase3_lanza_error_si_fallan_demasiadas_vueltas(monkeypatch):
    sample_data = _crear_muestra_fase3(n_laps=5)
    monkeypatch.setattr(config.pipeline, "parallel_workers", 1)

    def fallar(*_args, **_kwargs):
        raise ValueError("fallo sistematico")

    monkeypatch.setattr(feature_selection, "extraer_variables_tsfel_por_vuelta", fallar)

    with pytest.raises(RuntimeError, match="5/5 vueltas"):
        construir_matriz_tsfel_con_contexto(sample_data)


def test_feature_seleccionada_desconocida_lanza_value_error():
    lap = _crear_vuelta_sintetica(n_rows=30, seed=5)
    selected = ["Speed_Mean", "Speed_Feature inventada", "Presion_Mean"]

    with pytest.raises(ValueError, match="Feature inventada") as error:
        extraer_variables_tsfel_por_vuelta(lap, selected_features=selected)
    assert "Presion_Mean" in str(error.value)
    assert "'Speed_Mean'" not in str(error.value)


def test_parametros_invalidos_lanzan_type_error_como_tsfel():
    lap = _crear_vuelta_sintetica(n_rows=30, seed=6)
    cfg = tsfel.get_features_by_domain("statistical")
    sin_fs = {
        "statistical": {
            "Average power": {**cfg["statistical"]["Average power"], "parameters": ""}
        }
    }

    with pytest.raises(TypeError):
        extraer_variables_tsfel_por_vuelta(lap, feature_config=sin_fs)


def test_claves_vectorizadas_existen_en_tsfel():
    funciones_tsfel = load_combined_feature_modules(None)

    assert set(_VECTORIZADAS) <= set(funciones_tsfel)
    assert "entropy" not in _VECTORIZADAS
    assert "hist_mode" not in _VECTORIZADAS
