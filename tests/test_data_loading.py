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

    def test_construir_folds_groupkfold_no_comparte_lapuid_entre_train_y_val(self):
        # Varias filas por vuelta: el split debe mantener cada LapUID en un solo lado.
        data = pd.DataFrame(
            {
                "LapUID": [f"L{lap}" for lap in range(5) for _ in range(3)],
                "Year": [2021] * 15,
            }
        )

        folds = data_loading.construir_folds_groupkfold(data, n_splits=5)

        self.assertEqual(len(folds), 5)
        for train_idx, val_idx in folds:
            train_laps = set(data.iloc[train_idx]["LapUID"])
            val_laps = set(data.iloc[val_idx]["LapUID"])
            self.assertEqual(train_laps & val_laps, set())
            self.assertGreater(len(val_idx), 0)

    def test_construir_folds_groupkfold_reduce_splits_si_faltan_vueltas(self):
        data = pd.DataFrame({"LapUID": ["L1", "L2", "L3"], "Year": [2021] * 3})

        folds = data_loading.construir_folds_groupkfold(data, n_splits=5)

        self.assertEqual(len(folds), 3)


if __name__ == "__main__":
    unittest.main()
