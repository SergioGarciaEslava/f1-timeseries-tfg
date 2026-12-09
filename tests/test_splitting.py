import pandas as pd
import pytest

from src.data.splitting import (
    cargar_asignacion_vueltas,
    dividir_vueltas_cronologicamente,
    guardar_asignacion_vueltas,
    obtener_numero_ronda,
    ordenar_vueltas_por_calendario,
    split_lap_ids,
)


def test_obtener_numero_ronda_usa_calendario_por_ano():
    assert obtener_numero_ronda(2021, "Bahrain") == 1
    assert obtener_numero_ronda(2021, "Abu Dhabi") == 22
    assert obtener_numero_ronda(2025, "Australia") == 1


def test_obtener_numero_ronda_normaliza_espacios_y_barra_baja():
    assert obtener_numero_ronda(2021, "Great_Britain") == 10
    assert obtener_numero_ronda(2021, "Abu_Dhabi") == 22


def test_obtener_numero_ronda_ano_desconocido_falla():
    with pytest.raises(ValueError):
        obtener_numero_ronda(1999, "Bahrain")


def test_obtener_numero_ronda_gp_desconocido_falla():
    with pytest.raises(ValueError):
        obtener_numero_ronda(2021, "Nurburgring")


def test_ordenar_vueltas_por_calendario_pone_bahrain_antes_que_abu_dhabi():
    metadatos = pd.DataFrame(
        [
            {"LapUID": "2021_Abu_Dhabi_HAM_lap_1", "Year": 2021},
            {"LapUID": "2021_Bahrain_HAM_lap_1", "Year": 2021},
        ]
    )

    ordenadas = ordenar_vueltas_por_calendario(metadatos)

    assert ordenadas["LapUID"].tolist() == [
        "2021_Bahrain_HAM_lap_1",
        "2021_Abu_Dhabi_HAM_lap_1",
    ]
    assert ordenadas["RoundNumber"].tolist() == [1, 22]


def test_ordenar_vueltas_por_calendario_ordena_lapnumber_numericamente():
    metadatos = pd.DataFrame(
        [
            {"LapUID": "2021_Bahrain_HAM_lap_10", "Year": 2021},
            {"LapUID": "2021_Bahrain_HAM_lap_2", "Year": 2021},
        ]
    )

    ordenadas = ordenar_vueltas_por_calendario(metadatos)

    assert ordenadas["LapNumber"].tolist() == [2, 10]


def test_ordenar_vueltas_por_calendario_usa_fallback_desde_lap_uid():
    metadatos = pd.DataFrame([{"LapUID": "2021_Great_Britain_HAM_lap_5", "Year": 2021}])

    ordenadas = ordenar_vueltas_por_calendario(metadatos)

    fila = ordenadas.iloc[0]
    assert fila["GP"] == "Great_Britain"
    assert fila["Driver"] == "HAM"
    assert fila["LapNumber"] == 5
    assert fila["RoundNumber"] == 10


def _crear_vueltas_bahrain(cantidad: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "LapUID": f"2021_Bahrain_HAM_lap_{numero}",
                "Year": 2021,
                "GP": "Bahrain",
                "Driver": "HAM",
                "LapNumber": numero,
            }
            for numero in range(1, cantidad + 1)
        ]
    )


def test_dividir_vueltas_cronologicamente_tres_splits_disjuntos_y_ordenados():
    metadatos = _crear_vueltas_bahrain(10)

    train_laps, calibration_laps, test_laps = dividir_vueltas_cronologicamente(
        metadatos,
        test_ratio=0.2,
        calibration_ratio=0.1,
    )

    assert train_laps == [f"2021_Bahrain_HAM_lap_{n}" for n in range(1, 8)]
    assert calibration_laps == ["2021_Bahrain_HAM_lap_8"]
    assert test_laps == ["2021_Bahrain_HAM_lap_9", "2021_Bahrain_HAM_lap_10"]

    todos = train_laps + calibration_laps + test_laps
    assert len(todos) == len(set(todos)) == 10
    assert todos == ordenar_vueltas_por_calendario(metadatos)["LapUID"].tolist()


def test_dividir_vueltas_cronologicamente_respeta_el_calendario():
    vueltas = [
        ("2021_Abu_Dhabi_HAM_lap_1", 22),
        ("2021_Monaco_HAM_lap_1", 5),
        ("2021_Italy_HAM_lap_1", 14),
        ("2021_Bahrain_HAM_lap_1", 1),
        ("2021_Spain_HAM_lap_1", 4),
    ]
    nombres = {round_number: lap_uid for lap_uid, round_number in vueltas}
    metadatos = pd.DataFrame(
        [{"LapUID": lap_uid, "Year": 2021, "LapNumber": 1} for lap_uid, _ in vueltas]
    )

    train_laps, calibration_laps, test_laps = dividir_vueltas_cronologicamente(
        metadatos,
        test_ratio=0.2,
        calibration_ratio=0.1,
    )

    assert train_laps == [nombres[1], nombres[4], nombres[5]]
    assert calibration_laps == [nombres[14]]
    assert test_laps == [nombres[22]]


def test_dividir_sin_calibracion_exige_dos_vueltas():
    with pytest.raises(ValueError):
        dividir_vueltas_cronologicamente(
            _crear_vueltas_bahrain(1),
            calibration_ratio=0.0,
        )


def test_dividir_con_calibracion_exige_tres_vueltas():
    with pytest.raises(ValueError):
        dividir_vueltas_cronologicamente(
            _crear_vueltas_bahrain(2),
            calibration_ratio=0.1,
        )


def test_dividir_valida_ratios():
    metadatos = _crear_vueltas_bahrain(5)
    with pytest.raises(ValueError):
        dividir_vueltas_cronologicamente(metadatos, test_ratio=0.0)
    with pytest.raises(ValueError):
        dividir_vueltas_cronologicamente(metadatos, calibration_ratio=-0.1)
    with pytest.raises(ValueError):
        dividir_vueltas_cronologicamente(
            metadatos, test_ratio=0.6, calibration_ratio=0.4
        )


def test_split_lap_ids_backward_compatible_sin_calibracion():
    metadatos = _crear_vueltas_bahrain(10)

    train_laps, test_laps = split_lap_ids(metadatos)

    assert train_laps == [f"2021_Bahrain_HAM_lap_{n}" for n in range(1, 9)]
    assert test_laps == ["2021_Bahrain_HAM_lap_9", "2021_Bahrain_HAM_lap_10"]


def test_asignacion_persistida_impide_que_vueltas_de_train_migren_a_test(tmp_path):
    metadatos = _crear_vueltas_bahrain(10)
    train_laps, cal_laps, test_laps = dividir_vueltas_cronologicamente(
        metadatos,
        test_ratio=0.2,
        calibration_ratio=0.1,
    )
    split_file = tmp_path / "lap_splits.json"
    guardar_asignacion_vueltas(split_file, train_laps, cal_laps, test_laps)

    # Simulamos que fase 4 descarta vueltas 8 y 10: las vueltas 6 y 7 de train
    # no deben desplazarse a calibracion ni a test.
    disponibles = {f"2021_Bahrain_HAM_lap_{n}" for n in [1, 2, 3, 4, 5, 6, 7, 9]}
    loaded = cargar_asignacion_vueltas(split_file, available_laps=disponibles)
    assert loaded is not None
    loaded_train, loaded_cal, loaded_test = loaded

    assert loaded_train == [f"2021_Bahrain_HAM_lap_{n}" for n in range(1, 8)]
    assert loaded_cal == []
    assert loaded_test == ["2021_Bahrain_HAM_lap_9"]
    assert set(loaded_train).isdisjoint(set(loaded_test))
