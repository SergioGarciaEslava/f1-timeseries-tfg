"""Tests for model helpers."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from src.train.models import entrenar_y_evaluar_modelo, predecir_features_modelo


class TestModels(unittest.TestCase):
    def test_entrenar_y_evaluar_modelo_returns_metrics_and_scaler(self):
        x_train = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 1.0, 1.0]})
        y_train = pd.Series([0.0, 1.0, 2.0])
        x_val = pd.DataFrame({"a": [3.0], "b": [1.0]})
        y_val = pd.Series([3.0])

        model, scaler, metrics, y_pred = entrenar_y_evaluar_modelo(
            model_name="LinearRegression",
            params={},
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
        )

        self.assertIsInstance(model, LinearRegression)
        self.assertIsInstance(scaler, StandardScaler)
        self.assertIn("RMSE", metrics)
        np.testing.assert_allclose(y_pred, np.array([3.0]), atol=1e-6)

    def test_predecir_features_modelo_accepts_scaler_parameter(self):
        x_train = pd.DataFrame({"a": [0.0, 1.0, 2.0]})
        y_train = pd.Series([0.0, 1.0, 2.0])
        scaler = StandardScaler().fit(x_train)
        model = LinearRegression().fit(scaler.transform(x_train), y_train)

        pred = predecir_features_modelo(
            model, pd.DataFrame({"a": [3.0]}), scaler=scaler
        )

        np.testing.assert_allclose(pred, np.array([3.0]), atol=1e-6)

    def test_predecir_features_modelo_loads_scaler_only_when_not_provided(self):
        with tempfile.TemporaryDirectory() as tempdir:
            scaler_path = Path(tempdir) / "linear_scaler.joblib"
            scaler = StandardScaler().fit(pd.DataFrame({"a": [0.0, 1.0]}))
            joblib.dump(scaler, scaler_path)
            model = LinearRegression().fit(
                scaler.transform(pd.DataFrame({"a": [0.0, 1.0]})),
                pd.Series([0.0, 1.0]),
            )

            with patch("src.train.models.config.paths.models_dir", Path(tempdir)):
                pred = predecir_features_modelo(model, pd.DataFrame({"a": [2.0]}))

            np.testing.assert_allclose(pred, np.array([2.0]), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
