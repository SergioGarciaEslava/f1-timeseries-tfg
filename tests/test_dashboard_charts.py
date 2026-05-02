"""Tests para las figuras Plotly del dashboard."""

import unittest

import pandas as pd
import plotly.graph_objects as go


class TestDashboardCharts(unittest.TestCase):
    def test_circuit_chart_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "X": [0.0, 1.0, 2.0],
                "Y": [0.0, 0.5, 0.0],
                "Distance": [0.0, 10.0, 20.0],
                "SampleInLap": [1, 2, 3],
                "prediction_error": [0.0, 1.0, 5.0],
                "anomaly_score": [0.0, 1.0, 5.0],
                "severity": ["normal", "warning", "high"],
            }
        )

        figure = charts.crear_mapa_circuito(telemetry, selected_sample=3)

        self.assertIsInstance(figure, go.Figure)
        self.assertGreaterEqual(len(figure.data), 3)

    def test_telemetry_chart_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "Distance": [0.0, 10.0, 20.0],
                "SampleInLap": [1, 2, 3],
                "Speed": [210.0, 212.0, 214.0],
                "Throttle": [80.0, 90.0, 100.0],
                "Brake": [0.0, 0.0, 1.0],
                "RPM": [10500.0, 10600.0, 10700.0],
                "prediction_error": [0.0, 1.0, -3.0],
                "severity": ["normal", "warning", "high"],
            }
        )

        figure = charts.crear_grafico_telemetria(
            telemetry, selected_sample=2, thresholds={"threshold": 2.5}
        )

        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(len(figure.data), 5)

    def test_shap_chart_devuelve_figure(self):
        from src.dashboard import charts

        shap_values = pd.DataFrame(
            {
                "feature": ["Speed", "Throttle"],
                "raw_feature_value": [210.0, 85.0],
                "shap_value": [1.5, -0.4],
                "abs_shap_value": [1.5, 0.4],
                "rank": [1, 2],
            }
        )

        figure = charts.crear_grafico_shap_local(shap_values)

        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(len(figure.data), 1)


if __name__ == "__main__":
    unittest.main()
