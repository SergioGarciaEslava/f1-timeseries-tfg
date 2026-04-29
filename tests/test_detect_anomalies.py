import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.train import detect_anomalies


class DetectAnomaliesTests(unittest.TestCase):
    def test_iterar_tablas_puntuacion_lee_todos_los_anios_sin_filtro_train(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_file = Path(temp_dir) / "final_dataset.parquet"
            pd.DataFrame(
                {
                    "LapUID": ["lap_2021", "lap_2025"],
                    "Year": [2021, 2025],
                    "GP": ["Spain", "Australia"],
                    "Driver": ["HAM", "NOR"],
                    "y_delta_d_1s": [1.0, 2.0],
                }
            ).to_parquet(dataset_file, index=False)

            original_dataset_file = detect_anomalies.FINAL_DATASET_FILE
            detect_anomalies.FINAL_DATASET_FILE = dataset_file
            try:
                batches = list(
                    detect_anomalies.iterar_tablas_puntuacion_completa(
                        ["LapUID", "Year", "GP", "Driver", "y_delta_d_1s"],
                        batch_size=1,
                    )
                )
            finally:
                detect_anomalies.FINAL_DATASET_FILE = original_dataset_file

        years = pd.concat(batches, ignore_index=True)["Year"].tolist()
        self.assertEqual(years, [2021, 2025])

    def test_construir_entradas_puntuacion_reindexa_a_columnas_entrenadas(self):
        score_data = pd.DataFrame(
            {
                "LapUID": ["lap_2025"],
                "Year": [2025],
                "GP": ["Australia"],
                "Driver": ["NOR"],
                "LapNumber": [7],
                "SampleInLap": [3],
                "Speed": [250.0],
                "y_delta_d_1s": [70.0],
            }
        )
        reference_columns = pd.Index(
            ["Year", "LapNumber", "SampleInLap", "Speed", "GP_Spain", "Driver_HAM"]
        )

        features, target, info = detect_anomalies.construir_entradas_puntuacion(
            score_data,
            reference_columns,
        )

        self.assertEqual(features.columns.tolist(), reference_columns.tolist())
        self.assertEqual(features.loc[0, "GP_Spain"], 0)
        self.assertEqual(features.loc[0, "Driver_HAM"], 0)
        self.assertEqual(target.tolist(), [70.0])
        self.assertEqual(info.loc[0, "LapUID"], "lap_2025")


if __name__ == "__main__":
    unittest.main()
