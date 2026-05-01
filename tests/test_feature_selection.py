import unittest

import pandas as pd

from src.data.feature_selection import seleccionar_laps_muestra


class FeatureSelectionSamplingTests(unittest.TestCase):
    def test_seleccionar_laps_muestra_preserves_all_laps_when_under_limit(self):
        lap_ids = pd.Series(["lap-1", "lap-2", "lap-3"])

        selected = seleccionar_laps_muestra(lap_ids, max_laps=5)

        self.assertEqual(selected.tolist(), ["lap-1", "lap-2", "lap-3"])


if __name__ == "__main__":
    unittest.main()
