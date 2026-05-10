import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from src.train import detect_anomalies


class DetectAnomaliesTests(unittest.TestCase):
    def test_normalizar_schema_resultados_puntuacion_estabiliza_enteros_por_lote(self):
        bloque_int8 = pd.DataFrame(
            {
                "Year": pd.Series([2025], dtype="int16"),
                "GP": ["Spain"],
                "Driver": ["ALO"],
                "LapUID": ["lap_1"],
                "LapNumber": pd.Series([4], dtype="int8"),
                "SampleInLap": pd.Series([10], dtype="int8"),
                "RowIndex": pd.Series([1], dtype="int64"),
                "split": ["scored"],
                "y_true": pd.Series([75.0], dtype="float32"),
                "y_hat": [74.0],
                "prediction_error": [-1.0],
                "absolute_error": [1.0],
                "residual": [1.0],
                "anomaly_score": [1.0],
                "threshold": [2.0],
                "visual_warning_threshold": [1.5],
                "is_anomaly": [False],
                "severity": ["normal"],
            }
        )
        bloque_int16 = bloque_int8.copy()
        bloque_int16["SampleInLap"] = pd.Series([200], dtype="int16")

        schema_1 = pa.Table.from_pandas(
            detect_anomalies.normalizar_schema_resultados_puntuacion(bloque_int8),
            preserve_index=False,
        ).schema
        schema_2 = pa.Table.from_pandas(
            detect_anomalies.normalizar_schema_resultados_puntuacion(bloque_int16),
            preserve_index=False,
        ).schema

        self.assertEqual(schema_1, schema_2)

    def test_columnas_puntuacion_incluyen_features_target_y_metadata(self):
        contrato = {
            "target_column": "y_delta_d_1s",
            "training_columns": ["Speed", "GP", "Year", "SampleInLap"],
        }

        columns = detect_anomalies.construir_columnas_puntuacion_con_contrato(contrato)

        self.assertEqual(
            columns,
            [
                "Speed",
                "GP",
                "Year",
                "SampleInLap",
                "y_delta_d_1s",
                "Driver",
                "LapUID",
                "LapNumber",
            ],
        )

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

    def test_construir_entradas_puntuacion_con_contrato_aplica_categorias_congeladas(
        self,
    ):
        contrato = {
            "target_column": "y_delta_d_1s",
            "training_columns": [
                "Year",
                "GP",
                "Driver",
                "LapNumber",
                "SampleInLap",
                "Speed",
                "LapUID",
            ],
            "categorical_columns": ["GP", "Driver"],
            "categorical_categories": {
                "GP": ["Spain"],
                "Driver": ["HAM"],
            },
            "encoded_feature_order": [
                "Year",
                "LapNumber",
                "SampleInLap",
                "Speed",
                "GP_Spain",
                "Driver_HAM",
            ],
            "drop_columns": ["LapUID", "y_delta_d_1s"],
            "preprocessing_drop_columns": ["Time", "SessionTime", "Date"],
        }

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

        features, target, info = (
            detect_anomalies.construir_entradas_puntuacion_con_contrato(
                score_data, contrato
            )
        )

        self.assertEqual(features.columns.tolist(), contrato["encoded_feature_order"])
        self.assertEqual(features.loc[0, "GP_Spain"], 0)
        self.assertEqual(features.loc[0, "Driver_HAM"], 0)
        self.assertEqual(target.tolist(), [70.0])
        self.assertEqual(info.loc[0, "LapUID"], "lap_2025")

    def test_construir_entradas_puntuacion_reindexa_a_columnas_entrenadas(self):
        contrato = {
            "target_column": "y_delta_d_1s",
            "training_columns": [
                "LapUID",
                "Year",
                "GP",
                "Driver",
                "LapNumber",
                "SampleInLap",
                "Speed",
            ],
            "categorical_columns": ["GP", "Driver"],
            "categorical_categories": {
                "GP": ["Spain"],
                "Driver": ["HAM"],
            },
            "encoded_feature_order": [
                "Year",
                "LapNumber",
                "SampleInLap",
                "Speed",
                "GP_Spain",
                "Driver_HAM",
            ],
            "drop_columns": ["LapUID", "y_delta_d_1s"],
            "preprocessing_drop_columns": ["Time", "SessionTime", "Date"],
        }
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

        features, target, info = (
            detect_anomalies.construir_entradas_puntuacion_con_contrato(
                score_data, contrato
            )
        )

        self.assertEqual(features.columns.tolist(), contrato["encoded_feature_order"])
        self.assertEqual(features.loc[0, "GP_Spain"], 0)
        self.assertEqual(features.loc[0, "Driver_HAM"], 0)
        self.assertEqual(target.tolist(), [70.0])
        self.assertEqual(info.loc[0, "LapUID"], "lap_2025")

    def test_clasificar_severidad_respeta_limites_inclusivos(self):
        scores = np.array([0.9, 1.0, 1.5, 2.0, 2.1])

        severity = detect_anomalies.clasificar_severidad(
            scores,
            visual_warning_threshold=1.0,
            threshold=2.0,
        )

        self.assertEqual(
            severity.tolist(),
            ["normal", "normal", "warning", "warning", "high"],
        )

    def test_construir_resultados_puntuacion_anade_error_firmado_y_severidad(self):
        score_info = pd.DataFrame(
            {
                "Year": [2025, 2025, 2025],
                "GP": ["Spain", "Spain", "Spain"],
                "Driver": ["ALO", "ALO", "ALO"],
                "LapUID": ["lap_1", "lap_1", "lap_1"],
                "LapNumber": [4, 4, 4],
                "SampleInLap": [1, 2, 3],
                "RowIndex": [10, 11, 12],
            }
        )
        y_true = pd.Series([10.0, 10.0, 10.0])
        y_hat = np.array([10.5, 8.4, 12.5])

        result = detect_anomalies.construir_resultados_puntuacion(
            score_info,
            y_true,
            y_hat,
            visual_warning_threshold=1.0,
            threshold=2.0,
        )

        np.testing.assert_allclose(
            result["prediction_error"].to_numpy(), np.array([0.5, -1.6, 2.5])
        )
        np.testing.assert_allclose(
            result["absolute_error"].to_numpy(), np.array([0.5, 1.6, 2.5])
        )
        np.testing.assert_allclose(
            result["anomaly_score"].to_numpy(), np.array([0.5, 1.6, 2.5])
        )
        np.testing.assert_allclose(
            result["residual"].to_numpy(), np.array([0.5, 1.6, 2.5])
        )
        self.assertEqual(result["severity"].tolist(), ["normal", "warning", "high"])
        self.assertEqual(result["threshold"].tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(result["visual_warning_threshold"].tolist(), [1.0, 1.0, 1.0])

    def test_agregar_por_vuelta_incluye_max_severity_y_top_sample_in_lap(self):
        scores = pd.DataFrame(
            {
                "LapUID": ["lap_1", "lap_1", "lap_2"],
                "Year": [2025, 2025, 2025],
                "GP": ["Spain", "Spain", "Spain"],
                "Driver": ["ALO", "ALO", "SAI"],
                "LapNumber": [4, 4, 5],
                "SampleInLap": [1, 2, 1],
                "anomaly_score": [0.5, 3.0, 1.5],
                "is_anomaly": [False, True, False],
                "severity": ["normal", "high", "warning"],
            }
        )

        result = detect_anomalies._agregar_por_vuelta(scores)
        lap_1 = result.loc[result["LapUID"] == "lap_1"].iloc[0]
        lap_2 = result.loc[result["LapUID"] == "lap_2"].iloc[0]

        self.assertEqual(lap_1["max_severity"], "high")
        self.assertEqual(lap_1["top_sample_in_lap"], 2)
        self.assertEqual(lap_2["max_severity"], "warning")
        self.assertEqual(lap_2["top_sample_in_lap"], 1)

    def test_resumen_total_samples_acumula_lotes(self):
        summary = detect_anomalies._ResumenPuntuacionAnomalias()
        lote_1 = pd.DataFrame(
            {
                "LapUID": ["lap_1", "lap_1"],
                "Year": [2025, 2025],
                "GP": ["Spain", "Spain"],
                "Driver": ["ALO", "ALO"],
                "LapNumber": [4, 4],
                "SampleInLap": [1, 2],
                "anomaly_score": [0.5, 1.5],
                "is_anomaly": [False, True],
                "severity": ["normal", "warning"],
            }
        )
        lote_2 = lote_1.assign(
            SampleInLap=[3, 4], anomaly_score=[2.5, 3.5], is_anomaly=[True, True]
        )

        summary.actualizar(lote_1)
        summary.actualizar(lote_2)

        self.assertEqual(summary.total_samples, 4)
        self.assertEqual(summary.total_anomalies, 3)

    def test_agregar_resumenes_desde_parquet_genera_columnas_esperadas(self):
        scores = pd.DataFrame(
            {
                "LapUID": ["lap_1", "lap_1", "lap_2", "lap_2"],
                "Year": [2025, 2025, 2025, 2025],
                "GP": ["Spain", "Spain", "Spain", "Spain"],
                "Driver": ["ALO", "ALO", "SAI", "SAI"],
                "LapNumber": [4, 4, 5, 5],
                "SampleInLap": [1, 2, 1, 2],
                "anomaly_score": [0.5, 3.0, 1.5, 0.2],
                "is_anomaly": [False, True, False, False],
                "severity": ["normal", "high", "warning", "normal"],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            scores_file = Path(temp_dir) / "anomaly_scores.parquet"
            scores.to_parquet(scores_file, index=False)

            top_file = Path(temp_dir) / "top.parquet"
            lap_file = Path(temp_dir) / "lap.parquet"
            driver_file = Path(temp_dir) / "driver.parquet"
            gp_file = Path(temp_dir) / "gp.parquet"

            total_samples, total_anomalies, scored_years = (
                detect_anomalies.agregar_resumenes_desde_parquet(
                    scores_file=scores_file,
                    top_file=top_file,
                    lap_file=lap_file,
                    driver_file=driver_file,
                    gp_file=gp_file,
                    top_n=2,
                )
            )

            self.assertEqual(total_samples, 4)
            self.assertEqual(total_anomalies, 1)
            self.assertEqual(scored_years, [2025])

            lap_summary = pd.read_parquet(lap_file)
            self.assertEqual(
                sorted(lap_summary.columns),
                sorted(
                    [
                        "LapUID",
                        "Year",
                        "GP",
                        "Driver",
                        "LapNumber",
                        "max_anomaly_score",
                        "anomaly_count",
                        "sample_count",
                        "mean_anomaly_score",
                        "anomaly_rate",
                        "top_sample_in_lap",
                        "max_severity",
                    ]
                ),
            )
            lap_1 = lap_summary.loc[lap_summary["LapUID"] == "lap_1"].iloc[0]
            self.assertEqual(lap_1["max_severity"], "high")
            self.assertEqual(lap_1["top_sample_in_lap"], 2)
            self.assertAlmostEqual(lap_1["mean_anomaly_score"], 1.75)

            top = pd.read_parquet(top_file)
            self.assertEqual(len(top), 2)
            self.assertEqual(top.iloc[0]["anomaly_score"], 3.0)

            driver_summary = pd.read_parquet(driver_file)
            self.assertIn("mean_anomaly_score", driver_summary.columns)

            gp_summary = pd.read_parquet(gp_file)
            self.assertIn("mean_anomaly_score", gp_summary.columns)


if __name__ == "__main__":
    unittest.main()
