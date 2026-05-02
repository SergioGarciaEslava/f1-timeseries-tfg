import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import detect_anomalies


class DetectAnomaliesTests(unittest.TestCase):
    def test_iterar_tablas_puntuacion_lee_todos_los_anios_sin_filtro_train(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_file = Path(temp_dir) / "final_dataset.parquet"
            pd.DataFrame(
                {
                    "LapUID": ["lap_2021", "lap_2025"],
                    "Year": [2021, 2025],
                    "GP": ["Spain", "Australia"],
                    "Driver": ["HAM", "NOR"],
                    "y_delta_d_1s": [1.0, 2.0],
                }
            ).to_parquet(dataset_file, index=False)

            original_dataset_file = detect_anomalies.FINAL_DATASET_FILE
            detect_anomalies.FINAL_DATASET_FILE = dataset_file
            try:
                batches = list(
                    detect_anomalies.iterar_tablas_puntuacion_completa(
                        ["LapUID", "Year", "GP", "Driver", "y_delta_d_1s"],
                        batch_size=1,
                    )
                )
            finally:
                detect_anomalies.FINAL_DATASET_FILE = original_dataset_file

        years = pd.concat(batches, ignore_index=True)["Year"].tolist()
        self.assertEqual(years, [2021, 2025])

    def test_construir_entradas_puntuacion_reindexa_a_columnas_entrenadas(self):
        score_data = pd.DataFrame(
            {
                "LapUID": ["lap_2025"],
                "Year": [2025],
                "GP": ["Australia"],
                "Driver": ["NOR"],
                "LapNumber": [7],
                "SampleInLap": [3],
                "Speed": [250.0],
                "y_delta_d_1s": [70.0],
            }
        )
        reference_columns = pd.Index(
            ["Year", "LapNumber", "SampleInLap", "Speed", "GP_Spain", "Driver_HAM"]
        )

        features, target, info = detect_anomalies.construir_entradas_puntuacion(
            score_data,
            reference_columns,
        )

        self.assertEqual(features.columns.tolist(), reference_columns.tolist())
        self.assertEqual(features.loc[0, "GP_Spain"], 0)
        self.assertEqual(features.loc[0, "Driver_HAM"], 0)
        self.assertEqual(target.tolist(), [70.0])
        self.assertEqual(info.loc[0, "LapUID"], "lap_2025")

    def test_clasificar_severidad_respeta_limites_inclusivos(self):
        scores = np.array([0.9, 1.0, 1.5, 2.0, 2.1])

        severity = detect_anomalies.clasificar_severidad(
            scores,
            visual_warning_threshold=1.0,
            threshold=2.0,
        )

        self.assertEqual(
            severity.tolist(),
            ["normal", "normal", "warning", "warning", "high"],
        )

    def test_construir_resultados_puntuacion_anade_error_firmado_y_severidad(self):
        score_info = pd.DataFrame(
            {
                "Year": [2025, 2025, 2025],
                "GP": ["Spain", "Spain", "Spain"],
                "Driver": ["ALO", "ALO", "ALO"],
                "LapUID": ["lap_1", "lap_1", "lap_1"],
                "LapNumber": [4, 4, 4],
                "SampleInLap": [1, 2, 3],
                "RowIndex": [10, 11, 12],
            }
        )
        y_true = pd.Series([10.0, 10.0, 10.0])
        y_hat = np.array([10.5, 8.4, 12.5])

        result = detect_anomalies.construir_resultados_puntuacion(
            score_info,
            y_true,
            y_hat,
            visual_warning_threshold=1.0,
            threshold=2.0,
        )

        np.testing.assert_allclose(
            result["prediction_error"].to_numpy(), np.array([0.5, -1.6, 2.5])
        )
        np.testing.assert_allclose(
            result["absolute_error"].to_numpy(), np.array([0.5, 1.6, 2.5])
        )
        np.testing.assert_allclose(
            result["anomaly_score"].to_numpy(), np.array([0.5, 1.6, 2.5])
        )
        np.testing.assert_allclose(
            result["residual"].to_numpy(), np.array([0.5, 1.6, 2.5])
        )
        self.assertEqual(result["severity"].tolist(), ["normal", "warning", "high"])
        self.assertEqual(result["threshold"].tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(result["visual_warning_threshold"].tolist(), [1.0, 1.0, 1.0])

    def test_resumen_por_vuelta_incluye_max_severity_y_top_sample_in_lap(self):
        summary = detect_anomalies._ResumenPuntuacionAnomalias()
        scores = pd.DataFrame(
            {
                "LapUID": ["lap_1", "lap_1", "lap_2"],
                "Year": [2025, 2025, 2025],
                "GP": ["Spain", "Spain", "Spain"],
                "Driver": ["ALO", "ALO", "SAI"],
                "LapNumber": [4, 4, 5],
                "SampleInLap": [1, 2, 1],
                "anomaly_score": [0.5, 3.0, 1.5],
                "is_anomaly": [False, True, False],
                "severity": ["normal", "high", "warning"],
            }
        )

        summary.actualizar(scores)
        result = summary._combinar_grupos(
            summary.lap_partials,
            ["LapUID", "Year", "GP", "Driver", "LapNumber"],
            "max_anomaly_score",
        )

        lap_1 = result.loc[result["LapUID"] == "lap_1"].iloc[0]
        lap_2 = result.loc[result["LapUID"] == "lap_2"].iloc[0]

        self.assertEqual(lap_1["max_severity"], "high")
        self.assertEqual(lap_1["top_sample_in_lap"], 2)
        self.assertEqual(lap_2["max_severity"], "warning")
        self.assertEqual(lap_2["top_sample_in_lap"], 1)


if __name__ == "__main__":
    unittest.main()
