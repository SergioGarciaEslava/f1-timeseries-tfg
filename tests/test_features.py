"""Tests for basic feature engineering."""

import unittest

import numpy as np
import pandas as pd

from src.data.features import (
    anadir_columna_objetivo,
    anadir_variables_fisicas,
    anadir_variables_ventana_movil,
)


class TestFeatures(unittest.TestCase):
    def test_anadir_columna_objetivo_usa_distancia_futura(self):
        lap = pd.DataFrame({"Distance": [0.0, 10.0, 25.0, 40.0]})

        result = anadir_columna_objetivo(lap, sample_rate_hz=1, target_seconds=1)

        self.assertEqual(result["y_delta_d_1s"].iloc[:3].tolist(), [10.0, 15.0, 15.0])
        self.assertTrue(pd.isna(result["y_delta_d_1s"].iloc[3]))

    def test_anadir_variables_fisicas_envuelve_cambio_de_angulo(self):
        lap = pd.DataFrame(
            {
                "Speed": [36.0, 72.0, 36.0],
                "X": [0.0, -1.0, -2.0],
                "Y": [0.0, -0.01, 0.01],
            }
        )

        result = anadir_variables_fisicas(lap, sample_rate_hz=1)

        self.assertEqual(result["Acceleration"].round(3).tolist(), [0.0, 10.0, -10.0])
        self.assertLess(float(result["AngleChange"].iloc[2]), np.pi / 2)

    def test_anadir_variables_ventana_movil_conserva_filas(self):
        lap = pd.DataFrame(
            {
                "Speed": [100.0, 120.0],
                "Throttle": [10.0, 20.0],
                "RPM": [9000.0, 9500.0],
                "Acceleration": [0.0, 5.0],
                "AngleChange": [0.0, 0.1],
                "Brake": [0, 1],
            }
        )

        result = anadir_variables_ventana_movil(
            lap, sample_rate_hz=1, window_seconds=2
        )

        self.assertEqual(len(result), 2)
        self.assertIn("Speed_mean", result.columns)
        self.assertEqual(result["Speed_mean"].round(1).tolist(), [100.0, 110.0])


if __name__ == "__main__":
    unittest.main()
