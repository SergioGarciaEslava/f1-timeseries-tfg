import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.train import data_loading


class DataLoadingTsfelSelectionTests(unittest.TestCase):
    def test_cargar_nombres_tsfel_clasificados_prefers_selected_features_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            selected_file = tmpdir_path / "selected_tsfel_features.json"
            ranking_file = tmpdir_path / "tsfel_feature_ranking.csv"

            selected_file.write_text(
                json.dumps(["Speed_Max", "Throttle_Min"]),
                encoding="utf-8",
            )
            pd.DataFrame(
                {"feature": ["Speed_Mean", "RPM_Mean", "Throttle_Max"]}
            ).to_csv(ranking_file, index=False)

            with (
                patch.object(data_loading, "SELECTED_TSFEL_FILE", selected_file),
                patch.object(data_loading, "TSFEL_RANKING_FILE", ranking_file),
            ):
                feature_names = data_loading.cargar_nombres_tsfel_clasificados()

        self.assertEqual(feature_names, ["Speed_Max", "Throttle_Min"])

    def test_split_lap_ids_deja_test_al_final_temporal(self):
        lap_metadata = pd.DataFrame(
            {
                "LapUID": ["L2021A", "L2021B", "L2022A", "L2023A", "L2023B"],
                "Year": [2021, 2021, 2022, 2023, 2023],
            }
        )

        train_laps, test_laps = data_loading.split_lap_ids(lap_metadata)

        self.assertEqual(test_laps, ["L2023B"])
        self.assertNotIn("L2023B", train_laps)

    def test_construir_folds_temporales_valida_solo_vueltas_posteriores(self):
        data = pd.DataFrame(
            {
                "LapUID": ["L1", "L2", "L3", "L4"],
                "Year": [2021, 2021, 2022, 2023],
            }
        )

        folds = data_loading.construir_folds_temporales(data, n_splits=2)

        self.assertEqual(len(folds), 2)
        first_train, first_val = folds[0]
        self.assertEqual(data.iloc[first_train]["LapUID"].tolist(), ["L1", "L2"])
        self.assertEqual(data.iloc[first_val]["LapUID"].tolist(), ["L3"])


if __name__ == "__main__":
    unittest.main()
