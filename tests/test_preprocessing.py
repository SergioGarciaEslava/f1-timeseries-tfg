"""Tests para el modulo de preprocesamiento."""

import unittest

import numpy as np
import pandas as pd

from src.config import config
from src.train.preprocessing import (
    construir_contrato_features,
    reconstruir_matriz_features,
    normalizar_tabla,
    codificar_categoricas,
)


class TestPreprocessingContract(unittest.TestCase):
    def setUp(self):
        # Datos de prueba simulando el dataset original antes de OHE
        self.raw_data = pd.DataFrame(
            {
                "LapUID": ["L1", "L2", "L3"],
                config.train.target_column: [10.0, 20.0, 30.0],
                "Speed": [300.0, 250.0, 280.0],
                "GP": ["Bahrain", "Imola", "Bahrain"],
                "Driver": ["VER", "HAM", "ALO"],
                "Time": [1.0, 2.0, 3.0],  # Columna a dropear
            }
        )

    def test_construir_contrato_y_reconstruir(self):
        """El contrato guarda el estado exacto y reconstruye la matriz identica."""
        # 1. Simulamos lo que hace el entrenamiento
        df_norm = normalizar_tabla(self.raw_data.copy())

        # Eliminamos LapUID y target como en preparar_variables
        df_feat = df_norm.drop(columns=["LapUID", config.train.target_column])

        # Hacemos OHE (simulando train y test iguales para simplificar)
        df_encoded, _ = codificar_categoricas(df_feat.copy(), df_feat.copy())

        # 2. Construimos el contrato (se le pasa raw_data y df_encoded)
        contrato = construir_contrato_features(self.raw_data, df_encoded)

        self.assertEqual(contrato["target_column"], config.train.target_column)
        self.assertIn("Speed", contrato["training_columns"])
        self.assertIn("GP", contrato["categorical_columns"])
        self.assertEqual(
            set(contrato["categorical_categories"]["GP"]), {"Bahrain", "Imola"}
        )
        self.assertEqual(contrato["encoded_feature_order"], df_encoded.columns.tolist())

        # 3. Reconstruimos a partir de raw data (deberia darnos la misma matriz)
        df_reconstruido = reconstruir_matriz_features(self.raw_data, contrato)

        # Verificamos que las columnas y el orden son exactamente iguales
        self.assertEqual(df_reconstruido.columns.tolist(), df_encoded.columns.tolist())

        # Verificamos que los valores son iguales
        pd.testing.assert_frame_equal(df_reconstruido, df_encoded, check_dtype=False)

    def test_reconstruir_con_nuevas_categorias(self):
        """Las categorias nuevas se ignoran (todo ceros) y no rompen la matriz."""
        df_norm = normalizar_tabla(self.raw_data.copy())
        df_feat = df_norm.drop(columns=["LapUID", config.train.target_column])
        df_encoded, _ = codificar_categoricas(df_feat.copy(), df_feat.copy())

        contrato = construir_contrato_features(self.raw_data, df_encoded)

        # Simulamos datos de test/SHAP con una categoria que no existia en train (Monaco, SAI)
        new_data = pd.DataFrame(
            {
                "LapUID": ["L4"],
                config.train.target_column: [40.0],
                "Speed": [200.0],
                "GP": ["Monaco"],  # Nueva categoria
                "Driver": ["SAI"],  # Nueva categoria
                "Time": [4.0],
            }
        )

        df_reconstruido = reconstruir_matriz_features(new_data, contrato)

        # La matriz resultante DEBE tener las mismas columnas que el contrato
        self.assertEqual(
            df_reconstruido.columns.tolist(), contrato["encoded_feature_order"]
        )

        # Como Monaco y SAI no existen en el contrato, sus OHE en Bahrain, Imola, VER, HAM, ALO deben ser 0
        self.assertEqual(df_reconstruido.iloc[0]["GP_Bahrain"], 0)
        self.assertEqual(df_reconstruido.iloc[0]["GP_Imola"], 0)
        self.assertEqual(df_reconstruido.iloc[0]["Driver_VER"], 0)

    def test_codificar_categoricas_no_aprende_categorias_de_test(self):
        train = pd.DataFrame({"Speed": [300.0], "GP": ["Spain"]})
        test = pd.DataFrame({"Speed": [290.0], "GP": ["FutureGP"]})

        enc_train, enc_test = codificar_categoricas(train, test)

        self.assertEqual(enc_train.columns.tolist(), ["Speed", "GP_Spain"])
        self.assertEqual(enc_test.columns.tolist(), ["Speed", "GP_Spain"])
        self.assertEqual(enc_test.loc[0, "GP_Spain"], 0)


if __name__ == "__main__":
    unittest.main()
