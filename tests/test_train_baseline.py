import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.train import train_baseline


class TrainBaselineTests(unittest.TestCase):
    def test_seleccionar_mejor_modelo_optuna_gana(self):
        with (
            patch.object(train_baseline.config.train, "run_optuna", True),
            patch.object(train_baseline.config.train, "run_cv", True),
        ):
            best_params = {
                "RandomForest": {"best_rmse_cv": 3.5},
                "LightGBM": {"best_rmse_cv": 2.1},
            }
            cv_df = pd.DataFrame(
                {"model": ["RandomForest", "LightGBM"], "RMSE": [3.0, 2.5]}
            )
            metrics_df = pd.DataFrame(
                {"model": ["RandomForest", "LightGBM"], "RMSE": [3.2, 2.8]}
            )
            name, metric, value = train_baseline._seleccionar_mejor_modelo(
                best_params, cv_df, metrics_df
            )
            self.assertEqual(name, "LightGBM")
            self.assertEqual(metric, "RMSE_CV_optuna")
            self.assertAlmostEqual(value, 2.1)

    def test_seleccionar_mejor_modelo_desempata_con_test_si_optuna_empata(self):
        with (
            patch.object(train_baseline.config.train, "run_optuna", True),
            patch.object(train_baseline.config.train, "run_cv", True),
            patch.object(train_baseline.config.train, "selection_tie_threshold", 0.01),
        ):
            best_params = {
                "RandomForest": {"best_rmse_cv": 1.68},
                "XGBoost": {"best_rmse_cv": 1.3080},
                "LightGBM": {"best_rmse_cv": 1.3139},
            }
            metrics_df = pd.DataFrame(
                {
                    "model": ["LightGBM", "XGBoost", "RandomForest"],
                    "RMSE": [1.4394, 1.4948, 1.6879],
                }
            )
            name, metric, value = train_baseline._seleccionar_mejor_modelo(
                best_params, pd.DataFrame(), metrics_df
            )
            self.assertEqual(name, "LightGBM")
            self.assertEqual(metric, "RMSE_test_tiebreak")
            self.assertAlmostEqual(value, 1.4394)

    def test_seleccionar_mejor_modelo_no_desempata_si_optuna_gana_claro(self):
        with (
            patch.object(train_baseline.config.train, "run_optuna", True),
            patch.object(train_baseline.config.train, "run_cv", True),
            patch.object(train_baseline.config.train, "selection_tie_threshold", 0.01),
        ):
            best_params = {
                "XGBoost": {"best_rmse_cv": 1.10},
                "LightGBM": {"best_rmse_cv": 1.31},
            }
            metrics_df = pd.DataFrame(
                {"model": ["LightGBM", "XGBoost"], "RMSE": [1.43, 1.49]}
            )
            name, metric, value = train_baseline._seleccionar_mejor_modelo(
                best_params, pd.DataFrame(), metrics_df
            )
            self.assertEqual(name, "XGBoost")
            self.assertEqual(metric, "RMSE_CV_optuna")
            self.assertAlmostEqual(value, 1.10)

    def test_seleccionar_mejor_modelo_empate_sin_metricas_test_usa_optuna(self):
        with (
            patch.object(train_baseline.config.train, "run_optuna", True),
            patch.object(train_baseline.config.train, "run_cv", True),
            patch.object(train_baseline.config.train, "selection_tie_threshold", 0.01),
        ):
            best_params = {
                "XGBoost": {"best_rmse_cv": 1.3080},
                "LightGBM": {"best_rmse_cv": 1.3139},
            }
            name, metric, value = train_baseline._seleccionar_mejor_modelo(
                best_params, pd.DataFrame(), pd.DataFrame()
            )
            self.assertEqual(name, "XGBoost")
            self.assertEqual(metric, "RMSE_CV_optuna")
            self.assertAlmostEqual(value, 1.3080)

    def test_seleccionar_mejor_modelo_cv_clasico_gana_cuando_optuna_inactivo(self):
        with (
            patch.object(train_baseline.config.train, "run_optuna", False),
            patch.object(train_baseline.config.train, "run_cv", True),
        ):
            best_params = {}
            cv_df = pd.DataFrame(
                {"model": ["RandomForest", "LightGBM"], "RMSE": [3.0, 2.5]}
            )
            metrics_df = pd.DataFrame(
                {"model": ["RandomForest", "LightGBM"], "RMSE": [3.2, 2.8]}
            )
            name, metric, value = train_baseline._seleccionar_mejor_modelo(
                best_params, cv_df, metrics_df
            )
            self.assertEqual(name, "LightGBM")
            self.assertEqual(metric, "RMSE_CV_mean")
            self.assertAlmostEqual(value, 2.5)

    def test_seleccionar_mejor_modelo_test_gana_cuando_todo_inactivo(self):
        with (
            patch.object(train_baseline.config.train, "run_optuna", False),
            patch.object(train_baseline.config.train, "run_cv", False),
        ):
            best_params = {}
            cv_df = pd.DataFrame()
            metrics_df = pd.DataFrame(
                {"model": ["RandomForest", "LightGBM"], "RMSE": [3.2, 2.8]}
            )
            name, metric, value = train_baseline._seleccionar_mejor_modelo(
                best_params, cv_df, metrics_df
            )
            self.assertEqual(name, "LightGBM")
            self.assertEqual(metric, "RMSE_test")
            self.assertAlmostEqual(value, 2.8)

    def test_deteccion_anomalias_guardada_reutiliza_modelo_contrato_y_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            models_dir = temp_path / "models"
            models_dir.mkdir()
            split_file = temp_path / "train_test_laps.json"

            metadata = {"best_model_name": "LightGBM"}
            contrato = {
                "target_column": "y_delta_d_1s",
                "training_columns": ["Speed"],
                "categorical_columns": [],
                "categorical_categories": {},
                "encoded_feature_order": ["Speed"],
                "drop_columns": ["LapUID", "y_delta_d_1s"],
                "preprocessing_drop_columns": ["Time", "SessionTime", "Date"],
            }
            split_info = {"sampled_train_laps": ["lap_1"]}

            (models_dir / "model_metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            (models_dir / "feature_columns.json").write_text(
                json.dumps(contrato), encoding="utf-8"
            )
            split_file.write_text(json.dumps(split_info), encoding="utf-8")

            x_train = pd.DataFrame({"Speed": pd.Series([280.0], dtype="float32")})
            y_train = pd.Series([75.0], dtype="float32")
            model = object()

            original_models_dir = train_baseline.config.paths.models_dir
            train_baseline.config.paths.models_dir = models_dir
            try:
                with (
                    patch.object(
                        train_baseline, "SPLIT_INFO_FILE", split_file, create=True
                    ),
                    patch.object(
                        train_baseline, "cargar_modelo", return_value=model
                    ) as cargar_modelo,
                    patch.object(
                        train_baseline, "cargar_tabla_division"
                    ) as cargar_tabla,
                    patch.object(
                        train_baseline, "_ejecutar_deteccion_anomalias"
                    ) as ejecutar,
                ):
                    cargar_tabla.return_value = pd.DataFrame(
                        {
                            "LapUID": ["lap_1"],
                            "Year": [2025],
                            "GP": ["Spain"],
                            "Driver": ["ALO"],
                            "LapNumber": [4],
                            "SampleInLap": [1],
                            "Speed": [280.0],
                            "y_delta_d_1s": [75.0],
                        }
                    )

                    train_baseline.ejecutar_deteccion_anomalias_guardada()

                cargar_modelo.assert_called_once_with("LightGBM")
                cargar_tabla.assert_called_once_with(
                    ["lap_1"],
                    [
                        "Speed",
                        "y_delta_d_1s",
                        "Year",
                        "GP",
                        "Driver",
                        "LapUID",
                        "LapNumber",
                        "SampleInLap",
                    ],
                )
                args = ejecutar.call_args.args
                self.assertEqual(args[0], "LightGBM")
                self.assertIs(args[1], model)
                pd.testing.assert_frame_equal(args[2], x_train)
                pd.testing.assert_series_equal(args[3], y_train, check_names=False)
                self.assertEqual(args[4], contrato)
            finally:
                train_baseline.config.paths.models_dir = original_models_dir


if __name__ == "__main__":
    unittest.main()
