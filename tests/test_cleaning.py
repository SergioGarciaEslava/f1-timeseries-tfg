"""Tests for data cleaning rules."""

import unittest

import numpy as np
import pandas as pd

from src.data.cleaning import (
    es_vuelta_limpia,
    normalizar_tipos_y_valores_faltantes,
    unir_meteorologia_en_vuelta,
)


class TestCleaning(unittest.TestCase):
    def test_es_vuelta_limpia_rejects_missing_accuracy(self):
        lap = pd.Series(
            {
                "TrackStatus": "1",
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
                "Deleted": False,
            }
        )

        self.assertFalse(es_vuelta_limpia(lap, clean_track_status="1"))

    def test_es_vuelta_limpia_accepts_green_accurate_no_pit(self):
        lap = pd.Series(
            {
                "IsAccurate": True,
                "TrackStatus": "1",
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
                "Deleted": False,
            }
        )

        self.assertTrue(es_vuelta_limpia(lap, clean_track_status="1"))

    def test_normalizar_tipos_rellena_continuas_sin_bfill(self):
        data = pd.DataFrame(
            {
                "Speed": [np.nan, 200.0, np.nan],
                "RPM": [10000.0, np.nan, 11000.0],
                "Brake": [False, True, False],
                "Rainfall": ["false", "true", ""],
                "Compound": [None, "SOFT", None],
            }
        )

        result = normalizar_tipos_y_valores_faltantes(data)

        self.assertEqual(result["Speed"].tolist(), [0.0, 200.0, 200.0])
        self.assertEqual(result["RPM"].tolist(), [10000.0, 10000.0, 11000.0])
        self.assertEqual(result["Brake"].tolist(), [0, 1, 0])
        self.assertEqual(result["Rainfall"].tolist(), [0, 1, 0])
        self.assertEqual(result["Compound"].tolist(), ["Unknown", "SOFT", "Unknown"])

    def test_unir_meteorologia_en_vuelta_usa_ultimo_dato_pasado(self):
        lap = pd.DataFrame(
            {
                "Time": pd.to_timedelta([1, 3, 5], unit="s"),
                "Speed": [100.0, 110.0, 120.0],
            }
        )
        weather = pd.DataFrame(
            {
                "Time": pd.to_timedelta([0, 4], unit="s"),
                "TrackTemp": [20.0, 25.0],
            }
        )

        result = unir_meteorologia_en_vuelta(lap, weather)

        self.assertEqual(result["TrackTemp"].tolist(), [20.0, 20.0, 25.0])


if __name__ == "__main__":
    unittest.main()
