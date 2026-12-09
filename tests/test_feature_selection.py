import numpy as np
import pandas as pd

from src.data.build_final_dataset import construir_datos_finales_vuelta
from src.data.feature_selection import (
    construir_matriz_tsfel_con_contexto,
    seleccionar_por_mi_y_correlacion,
)


def test_rechaza_tsfel_correladas_con_variables_existentes():
    rng = np.random.default_rng(0)
    n_rows = 300
    base_speed = rng.normal(size=n_rows)
    base_rpm = rng.normal(size=n_rows)

    features = pd.DataFrame(
        {
            "Speed_mean": base_speed + rng.normal(scale=0.01, size=n_rows),
            "RPM_mean": base_rpm + rng.normal(scale=0.01, size=n_rows),
            "Throttle_std": rng.normal(size=n_rows),
        }
    )
    existing_features = pd.DataFrame({"Speed": base_speed, "RPM": base_rpm})
    target = 3 * features["Throttle_std"] + rng.normal(scale=0.1, size=n_rows)

    ranking, selected, diagnostics = seleccionar_por_mi_y_correlacion(
        features,
        target,
        max_features=10,
        corr_threshold=0.80,
        min_mi=0.0,
        candidate_multiplier=5,
        existing_features=existing_features,
    )

    assert selected == ["Throttle_std"]
    assert diagnostics["dropped_by_existing_corr_count"] == 2
    dropped = {
        example["feature"]
        for example in diagnostics["dropped_by_existing_corr_examples"]
    }
    assert dropped == {"Speed_mean", "RPM_mean"}
    for example in diagnostics["dropped_by_existing_corr_examples"]:
        assert example["max_corr"] >= 0.80
        assert example["vs"] in {"Speed", "RPM"}
    assert not ranking.empty


def test_rechaza_tsfel_redundantes_entre_si():
    rng = np.random.default_rng(1)
    n_rows = 300
    primera = rng.normal(size=n_rows)
    features = pd.DataFrame(
        {
            "Speed_mean": primera,
            "RPM_mean": 0.99 * primera + rng.normal(scale=0.05, size=n_rows),
            "Throttle_std": rng.normal(size=n_rows),
        }
    )
    target = 2 * features["Speed_mean"] + rng.normal(scale=0.1, size=n_rows)

    _, selected, diagnostics = seleccionar_por_mi_y_correlacion(
        features,
        target,
        max_features=10,
        corr_threshold=0.80,
        min_mi=0.0,
        candidate_multiplier=5,
    )

    assert "Speed_mean" in selected
    assert "RPM_mean" not in selected
    assert diagnostics["dropped_by_corr_count"] == 1
    assert diagnostics["dropped_by_corr_examples"][0]["feature"] == "RPM_mean"
    assert diagnostics["dropped_by_existing_corr_count"] == 0


def test_soporta_colision_de_nombres_entre_candidatas_y_existentes():
    rng = np.random.default_rng(2)
    n_rows = 200
    base = rng.normal(size=n_rows)
    orth = rng.normal(size=n_rows)
    features = pd.DataFrame({"Speed_mean": base, "Throttle_skew": orth})
    existing = pd.DataFrame({"Speed_mean": base})
    target = 2 * orth + rng.normal(scale=0.1, size=n_rows)

    _, selected, diagnostics = seleccionar_por_mi_y_correlacion(
        features,
        target,
        max_features=5,
        corr_threshold=0.80,
        min_mi=0.0,
        existing_features=existing,
    )

    assert selected == ["Throttle_skew"]
    assert diagnostics["dropped_by_existing_corr_count"] == 1


def test_construir_matriz_tsfel_filtra_calidad_despues_de_ventanas():
    n_rows = 20
    dirty_index = 15
    speeds = [200.0 + i for i in range(n_rows)]
    speeds[dirty_index] = 207.0
    lap = pd.DataFrame(
        {
            "LapUID": ["2021_Bahrain_HAM_lap_1"] * n_rows,
            "SampleInLap": list(range(n_rows)),
            "Speed": speeds,
            "Throttle": [100.0] * n_rows,
            "RPM": [11000.0 + 10 * i for i in range(n_rows)],
            "Acceleration": [0.5] * n_rows,
            "AngleChange": [0.01] * n_rows,
            "Speed_mean": speeds,
            "y_speed_residual_mps": [55.0] * n_rows,
            "quality_is_clean": [1 if i != dirty_index else 0 for i in range(n_rows)],
        }
    )

    tsfel_features, target, existing = construir_matriz_tsfel_con_contexto(
        lap,
        existing_feature_columns=["Speed_mean"],
    )

    # Ventana de 10 muestras (100 m / 10 m) sobre 20 filas -> 11 ventanas
    # (indices 9..19); excluir la fila sucia en indice 15 deja 10 alineadas.
    assert len(tsfel_features) == 10
    assert len(target) == 10
    assert len(existing) == 10
    assert 207.0 not in existing["Speed_mean"].tolist()


def test_construir_datos_finales_conserva_vuelta_si_tsfel_seleccionadas_esta_vacia():
    lap = pd.DataFrame(
        {
            "LapUID": ["2021_Bahrain_HAM_lap_1"] * 6,
            "SampleInLap": list(range(6)),
            "Speed": [200.0] * 6,
            "Speed_mean": [200.0] * 6,
            "y_speed_residual_mps": [55.0] * 6,
        }
    )

    result = construir_datos_finales_vuelta(
        lap,
        selected_features=[],
        tsfel_config={},
    )

    assert len(result) == 6
    assert "Speed_mean" in result.columns
