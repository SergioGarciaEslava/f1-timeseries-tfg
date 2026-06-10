"""Tests para la fase de explicabilidad con SHAP."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.config import config
from src.train.explain_model import _crear_explainer


class TestExplainModel(unittest.TestCase):
    def setUp(self):
        # Crear datos sinteticos para simular la salida de SHAP
        self.nombres_features = ["F1", "F2", "F3", "F4", "F5"]
        self.best_model_name = "SyntheticTree"

        # 3 Muestras, 5 features
        self.matriz_shap_local = np.array(
            [
                [1.0, -2.0, 0.5, 0.1, -0.2],  # Muestra 1
                [0.1, 0.2, 0.3, 4.0, -5.0],  # Muestra 2
                [-0.5, 0.0, 0.0, -0.1, 1.5],  # Muestra 3
            ]
        )

        self.raw_anomalias = pd.DataFrame(
            {
                "LapUID": ["L1", "L1", "L2"],
                "SampleInLap": [10, 11, 20],
            }
        )

        # Simulamos X escalado (el input al explainer) y X crudo
        self.X_local_escalado = np.random.rand(3, 5)
        self.X_local_reconstruido = pd.DataFrame(
            np.random.rand(3, 5), columns=self.nombres_features
        )

        self.top_samples = pd.DataFrame(
            {
                "LapUID": ["L1", "L1", "L2"],
                "SampleInLap": [10, 11, 20],
                "Year": [2021, 2021, 2022],
                "GP": ["Bahrain", "Bahrain", "Monaco"],
                "Driver": ["VER", "VER", "HAM"],
                "LapNumber": [1, 1, 5],
            }
        )

    def test_formato_y_ranking_shap_local(self):
        """Verifica que el procesamiento de la matriz SHAP local es correcto."""
        # Simulamos el bloque de codigo de explain_model.py que procesa los resultados
        resultados_locales = []
        max_features = 3  # Simulamos config.explainability.max_features_per_sample

        for i in range(len(self.raw_anomalias)):
            lap_uid = self.raw_anomalias.iloc[i]["LapUID"]
            sample_in_lap = self.raw_anomalias.iloc[i]["SampleInLap"]
            row_year = self.top_samples.iloc[i]["Year"]

            for j, nombre_feature in enumerate(self.nombres_features):
                shap_val = self.matriz_shap_local[i, j]
                resultados_locales.append(
                    {
                        "LapUID": lap_uid,
                        "SampleInLap": sample_in_lap,
                        "Year": row_year,
                        "feature": nombre_feature,
                        "shap_value": float(shap_val),
                        "abs_shap_value": abs(float(shap_val)),
                    }
                )

        df_shap_local = pd.DataFrame(resultados_locales)
        df_shap_local = df_shap_local.sort_values(
            ["LapUID", "SampleInLap", "abs_shap_value"], ascending=[True, True, False]
        )
        df_shap_local_top = (
            df_shap_local.groupby(["LapUID", "SampleInLap"]).head(max_features).copy()
        )
        df_shap_local_top["rank"] = (
            df_shap_local_top.groupby(["LapUID", "SampleInLap"]).cumcount() + 1
        )

        # Verificaciones
        # 1. Numero total de filas = 3 muestras * 3 features top = 9
        self.assertEqual(len(df_shap_local_top), 9)

        # 2. Rank 1 de la muestra 1 debe ser F2 (abs_shap = 2.0)
        muestra_1 = df_shap_local_top[
            (df_shap_local_top["LapUID"] == "L1")
            & (df_shap_local_top["SampleInLap"] == 10)
        ]
        self.assertEqual(len(muestra_1), 3)
        top_1 = muestra_1[muestra_1["rank"] == 1].iloc[0]
        self.assertEqual(top_1["feature"], "F2")
        self.assertEqual(top_1["abs_shap_value"], 2.0)
        self.assertEqual(top_1["shap_value"], -2.0)

        # 3. Rank 1 de la muestra 2 debe ser F5 (abs_shap = 5.0)
        muestra_2 = df_shap_local_top[
            (df_shap_local_top["LapUID"] == "L1")
            & (df_shap_local_top["SampleInLap"] == 11)
        ]
        top_1_m2 = muestra_2[muestra_2["rank"] == 1].iloc[0]
        self.assertEqual(top_1_m2["feature"], "F5")

        # 4. Aseguramos que solo llegan hasta rank = max_features
        self.assertEqual(df_shap_local_top["rank"].max(), max_features)

    def test_formato_y_ranking_shap_global(self):
        """Verifica que el calculo de agregacion para SHAP global es correcto."""
        # 10 muestras x 5 features aleatorias
        matriz_global = np.array([[1, -1, 0, 5, 0], [2, -2, 0, 4, 0], [3, -3, 0, 3, 0]])

        mean_abs_shap = np.mean(np.abs(matriz_global), axis=0)
        mean_shap = np.mean(matriz_global, axis=0)

        df_global = pd.DataFrame(
            {
                "feature": self.nombres_features,
                "mean_abs_shap": mean_abs_shap,
                "mean_shap": mean_shap,
            }
        )
        df_global["rank"] = df_global["mean_abs_shap"].rank(ascending=False).astype(int)
        df_global = df_global.sort_values("rank")

        # Verificaciones
        # feature F4 tiene los abs maximos: |5| + |4| + |3| = 12 / 3 = 4.0
        rank_1 = df_global.iloc[0]
        self.assertEqual(rank_1["feature"], "F4")
        self.assertEqual(rank_1["mean_abs_shap"], 4.0)
        self.assertEqual(rank_1["mean_shap"], 4.0)

        # feature F2 tiene media negativa pero abs_shap alto: |-1| + |-2| + |-3| = 6 / 3 = 2.0
        rank_3 = df_global.iloc[2]
        self.assertEqual(rank_3["feature"], "F2")
        self.assertEqual(rank_3["mean_abs_shap"], 2.0)
        self.assertEqual(rank_3["mean_shap"], -2.0)


class TestCrearExplainer(unittest.TestCase):
    def test_modelo_arbol_usa_tree_explainer(self):
        """Un modelo tree-based debe resolverse a TreeExplainer."""
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0.0, 1.0, 2.0, 3.0])
        modelo = DecisionTreeRegressor(max_depth=2).fit(X, y)

        explainer, nombre = _crear_explainer(modelo)

        self.assertEqual(nombre, "TreeExplainer")
        self.assertIsNotNone(explainer)

    def test_modelo_no_arbol_lanza_value_error(self):
        """Un modelo no tree-based (p.ej. LinearRegression) debe lanzar ValueError."""
        modelo = LinearRegression()
        with self.assertRaises(ValueError):
            _crear_explainer(modelo)


if __name__ == "__main__":
    unittest.main()
