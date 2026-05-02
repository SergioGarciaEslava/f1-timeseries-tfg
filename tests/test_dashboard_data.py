"""Tests para los loaders y transformaciones del dashboard."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd


class TestDashboardData(unittest.TestCase):
    def test_loaders_devuelven_valores_vacios_si_no_existen_artefactos(self):
        from src.dashboard import data

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = data.DashboardPaths(root=Path(tmpdir))

            anomaly_scores = data.cargar_anomaly_scores(paths)
            anomaly_by_lap = data.cargar_anomaly_by_lap(paths)
            thresholds = data.cargar_thresholds(paths)
            metrics = data.cargar_model_metrics(paths)
            metadata = data.cargar_model_metadata(paths)
            shap_summary = data.cargar_shap_summary(paths)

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


if __name__ == "__main__":
    unittest.main()
