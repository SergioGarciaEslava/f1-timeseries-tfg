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


if __name__ == "__main__":
    unittest.main()
