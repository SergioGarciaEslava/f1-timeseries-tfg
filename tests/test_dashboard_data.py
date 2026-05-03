"""Tests para los loaders y transformaciones del dashboard."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd


class TestDashboardData(unittest.TestCase):
    def test_loaders_devuelven_valores_vacios_si_no_existen_artefactos(self):
        from src.dashboard import data

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            mock_paths = mock.MagicMock()
            mock_paths.anomaly_dir = tmp_path
            mock_paths.artifacts_dir = tmp_path
            mock_paths.models_dir = tmp_path
            mock_paths.explainability_dir = tmp_path

            with mock.patch.object(data.config, "paths", mock_paths):
                anomaly_scores = data.cargar_anomaly_scores()
                anomaly_by_lap = data.cargar_anomaly_by_lap()
                thresholds = data.cargar_thresholds()
                metrics = data.cargar_model_metrics()
                metadata = data.cargar_model_metadata()
                shap_summary = data.cargar_shap_summary()

        self.assertTrue(anomaly_scores.empty)
        self.assertIn("LapUID", anomaly_scores.columns)
        self.assertTrue(anomaly_by_lap.empty)
        self.assertIn("max_anomaly_score", anomaly_by_lap.columns)
        self.assertEqual(thresholds, {})
        self.assertTrue(metrics.empty)
        self.assertEqual(metadata, {})
        self.assertEqual(shap_summary, {})

    def test_unir_telemetria_con_scores_no_duplica_filas(self):
        from src.dashboard import data

        telemetria = pd.DataFrame(
            {
                "LapUID": ["lap-1", "lap-1", "lap-1"],
                "SampleInLap": [1, 2, 3],
                "Speed": [210.0, 212.0, 214.0],
            }
        )
        scores = pd.DataFrame(
            {
                "LapUID": ["lap-1", "lap-1"],
                "SampleInLap": [1, 3],
                "prediction_error": [0.5, -1.2],
                "anomaly_score": [0.5, 1.2],
                "severity": ["normal", "warning"],
            }
        )

        result = data.unir_telemetria_con_scores(telemetria, scores)

        self.assertEqual(len(result), 3)
        self.assertEqual(result.loc[0, "prediction_error"], 0.5)
        self.assertTrue(pd.isna(result.loc[1, "prediction_error"]))
        self.assertEqual(result.loc[2, "severity"], "warning")

    def test_normalizar_scores_antiguos_deriva_columnas_minimas(self):
        from src.dashboard import data

        scores = pd.DataFrame(
            {
                "LapUID": ["lap-1", "lap-1"],
                "SampleInLap": [1, 2],
                "y_true": [10.0, 11.0],
                "y_hat": [12.0, 8.0],
                "residual": [2.0, 3.0],
                "anomaly_score": [2.0, 3.0],
                "is_anomaly": [False, True],
            }
        )

        result = data.normalizar_anomaly_scores(scores, {"threshold": 2.5})

        self.assertEqual(result.loc[0, "prediction_error"], 2.0)
        self.assertEqual(result.loc[1, "prediction_error"], -3.0)
        self.assertEqual(result.loc[0, "absolute_error"], 2.0)
        self.assertEqual(result.loc[1, "severity"], "high")

    def test_calcular_kpis_globales_con_scores_vacios(self):
        from src.dashboard import data

        kpis = data.calcular_kpis_globales(
            pd.DataFrame(), {}, {"best_model_name": "RF"}
        )
        self.assertEqual(kpis["total_anomalies"], 0)
        self.assertEqual(kpis["anomaly_rate"], 0.0)
        self.assertEqual(kpis["model_name"], "RF")

    def test_calcular_kpis_globales_con_scores(self):
        from src.dashboard import data

        scores = pd.DataFrame(
            {
                "is_anomaly": [False, True, True, False],
            }
        )
        kpis = data.calcular_kpis_globales(scores, {"threshold": 2.5}, {})
        self.assertEqual(kpis["total_anomalies"], 2)
        self.assertAlmostEqual(kpis["anomaly_rate"], 0.5)
        self.assertEqual(kpis["total_samples"], 4)

    def test_calcular_kpis_globales_incluye_total_samples_vacio(self):
        from src.dashboard import data

        kpis = data.calcular_kpis_globales(pd.DataFrame(), {}, {})
        self.assertEqual(kpis["total_samples"], 0)

    def test_obtener_top_anomalous_laps_filtra_y_ordena(self):
        from src.dashboard import data

        anomaly_by_lap = pd.DataFrame(
            {
                "LapUID": ["lap-a", "lap-b", "lap-c"],
                "Year": [2023, 2023, 2024],
                "GP": ["Monaco", "Monaco", "Monaco"],
                "Driver": ["VER", "VER", "VER"],
                "LapNumber": [1, 2, 3],
                "max_anomaly_score": [1.5, 5.2, 3.0],
                "max_severity": ["normal", "high", "warning"],
                "mean_anomaly_score": [0.5, 2.0, 1.0],
            }
        )
        result = data.obtener_top_anomalous_laps(
            anomaly_by_lap, year=2023, gp="Monaco", driver="VER", n=2
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["LapUID"], "lap-b")
        self.assertEqual(result.iloc[1]["LapUID"], "lap-a")

    def test_cargar_telemetria_vuelta_referencia_devuelve_vacio_si_no_hay_candidatos(
        self,
    ):
        from src.dashboard import data

        anomaly_by_lap = pd.DataFrame(
            {
                "LapUID": ["lap-1"],
                "Year": [2023],
                "GP": ["Monaco"],
                "Driver": ["VER"],
                "max_severity": ["high"],
                "mean_anomaly_score": [2.0],
            }
        )
        ref = data.cargar_telemetria_vuelta_referencia("lap-1", anomaly_by_lap)
        self.assertTrue(ref.empty)


if __name__ == "__main__":
    unittest.main()
