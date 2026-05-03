"""Tests para las figuras Plotly del dashboard."""

import unittest

import pandas as pd
import plotly.graph_objects as go


class TestDashboardCharts(unittest.TestCase):
    def test_circuit_chart_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "X": [0.0, 1.0, 2.0, 3.0, 4.0],
                "Y": [0.0, 0.5, 0.0, 0.5, 0.0],
                "Distance": [0.0, 10.0, 20.0, 30.0, 40.0],
                "SampleInLap": [1, 2, 3, 4, 5],
                "prediction_error": [0.0, 1.0, 5.0, 2.0, 0.5],
                "anomaly_score": [0.0, 1.0, 5.0, 2.0, 0.5],
                "severity": ["normal", "warning", "high", "warning", "normal"],
            }
        )

        figure = charts.crear_mapa_circuito(telemetry, selected_sample=3)

        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(figure.layout.height, 560)
        # Base + heatmap + markers warning + markers high + seleccionada ≤ 5
        self.assertLessEqual(len(figure.data), 5)

    def test_telemetry_chart_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "Distance": [0.0, 10.0, 20.0, 30.0, 40.0],
                "SampleInLap": [1, 2, 3, 4, 5],
                "Speed": [210.0, 212.0, 214.0, 215.0, 216.0],
                "Throttle": [80.0, 90.0, 100.0, 95.0, 85.0],
                "Brake": [0.0, 0.0, 1.0, 0.0, 0.0],
                "RPM": [10500.0, 10600.0, 10700.0, 10800.0, 10900.0],
                "prediction_error": [0.0, 1.0, -3.0, 2.0, 0.5],
                "y_true": [10.0, 11.0, 12.0, 13.0, 14.0],
                "y_hat": [10.0, 10.0, 15.0, 11.0, 13.5],
                "is_anomaly": [False, False, True, True, False],
                "severity": ["normal", "normal", "high", "warning", "normal"],
            }
        )

        figure = charts.crear_grafico_telemetria(
            telemetry,
            selected_sample=2,
            thresholds={"threshold": 2.5},
        )

        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(figure.layout.height, 640)
        # 4 paneles: Speed&RPM, Throttle&Brake, Prediction error, y_true/y_hat
        self.assertGreaterEqual(len(figure.data), 6)

    def test_telemetry_chart_con_referencia(self):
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
                "y_true": [10.0, 11.0, 12.0],
                "y_hat": [10.0, 10.0, 15.0],
                "is_anomaly": [False, False, True],
            }
        )
        ref = pd.DataFrame(
            {
                "Distance": [0.0, 10.0, 20.0],
                "SampleInLap": [1, 2, 3],
                "Speed": [200.0, 205.0, 210.0],
                "Throttle": [70.0, 80.0, 90.0],
                "Brake": [0.0, 0.0, 0.0],
                "RPM": [10000.0, 10200.0, 10400.0],
            }
        )

        figure = charts.crear_grafico_telemetria(
            telemetry,
            selected_sample=2,
            thresholds={"threshold": 2.5},
            telemetry_referencia=ref,
        )
        self.assertIsInstance(figure, go.Figure)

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

    def test_mapa_circuito_usa_pocos_traces(self):
        from src.dashboard import charts

        df = pd.DataFrame(
            {
                "X": list(range(20)),
                "Y": list(range(20)),
                "SampleInLap": list(range(20)),
                "Distance": list(range(20)),
                "prediction_error": [0.1] * 20,
                "anomaly_score": [0.1] * 20,
                "severity": ["normal"] * 20,
            }
        )
        fig = charts.crear_mapa_circuito(df)
        # Base + heatmap = 2 traces, sin severity markers ni punto seleccionado
        self.assertLessEqual(len(fig.data), 3)

    def test_telemetria_tiene_4_subplots(self):
        from src.dashboard import charts

        df = pd.DataFrame(
            {
                "Distance": list(range(5)),
                "SampleInLap": list(range(5)),
                "Speed": [100, 110, 120, 115, 105],
                "Throttle": [0.5, 0.6, 0.7, 0.6, 0.5],
                "Brake": [0, 0, 0, 0, 0],
                "RPM": [10000, 11000, 12000, 11500, 10500],
                "prediction_error": [0.1, -0.2, 0.5, 0.3, -0.1],
                "y_true": [10.0, 11.0, 12.0, 11.5, 10.5],
                "y_hat": [10.1, 10.8, 12.5, 11.2, 10.6],
                "is_anomaly": [False, False, True, False, False],
            }
        )
        fig = charts.crear_grafico_telemetria(df, thresholds={"threshold": 0.4})
        # 4 filas → al menos 4 ejes y (más el secondary_y de fila 1)
        yaxes = [k for k in fig.layout.to_plotly_json() if k.startswith("yaxis")]
        self.assertGreaterEqual(len(yaxes), 4)
        self.assertEqual(fig.layout.height, 640)

    def test_gauge_score_devuelve_indicator(self):
        from src.dashboard import charts

        fig = charts.crear_gauge_score(
            score=0.5, threshold=0.4, warning_threshold=0.25, severity="high"
        )
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(fig.data[0].type, "indicator")
        self.assertAlmostEqual(fig.data[0].value, 0.5)
        self.assertEqual(fig.layout.height, 240)

    def test_sector_bar_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "Distance": [0.0, 500.0, 1000.0, 1500.0, 2000.0],
                "SampleInLap": [1, 2, 3, 4, 5],
            }
        )
        figure = charts.crear_barra_sectores(telemetry, selected_sample=3)
        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(figure.layout.height, 30)


if __name__ == "__main__":
    unittest.main()
