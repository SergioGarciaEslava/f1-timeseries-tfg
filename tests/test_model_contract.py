"""Test de integracion para validar el contrato del modelo.

Verifica que reconstruir la matriz a partir del json produce 
las mismas predicciones que el pipeline original.
"""

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import config
from src.train.preprocessing import reconstruir_matriz_features

METADATA_FILE = config.paths.models_dir / "model_metadata.json"
CONTRACT_FILE = config.paths.models_dir / "feature_columns.json"
PREDICTIONS_FILE = config.paths.artifacts_dir / "test_predictions.parquet"
DATASET_FILE = config.paths.processed_data_dir / "final_dataset.parquet"


class TestModelContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Skip if artifacts don't exist
        cls.missing_artifacts = not all(
            [
                METADATA_FILE.exists(),
                CONTRACT_FILE.exists(),
                PREDICTIONS_FILE.exists(),
                DATASET_FILE.exists(),
            ]
        )

    def test_reconstruccion_predicciones(self):
        """La matriz reconstruida produce las mismas predicciones que el test original."""
        if self.missing_artifacts:
            self.skipTest("Artefactos de entrenamiento no encontrados. Ejecuta train primero.")

        # 1. Cargamos metadatos y contrato
        with open(METADATA_FILE, "r") as f:
            metadata = json.load(f)
        
        with open(CONTRACT_FILE, "r") as f:
            contrato = json.load(f)

        best_model_name = metadata["best_model_name"]
        
        # 2. Cargamos modelos
        model_path = config.paths.models_dir / f"{best_model_name}.joblib"
        scaler_path = config.paths.project_root / metadata["scaler_file"]
        
        if not model_path.exists() or not scaler_path.exists():
            self.skipTest("Archivos joblib del modelo o scaler no encontrados.")
            
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        # 3. Muestreamos algunas predicciones originales
        preds = pd.read_parquet(PREDICTIONS_FILE)
        # Tomamos hasta 50 filas para que sea rapido
        sample_preds = preds.sample(n=min(50, len(preds)), random_state=42)
        
        # 4. Recuperamos las filas crudas exactas del dataset original
        raw_dataset = pd.read_parquet(DATASET_FILE)
        
        # Join para recuperar solo las filas que coinciden en LapUID y SampleInLap
        merged = pd.merge(
            sample_preds[["LapUID", "SampleInLap"]], 
            raw_dataset, 
            on=["LapUID", "SampleInLap"], 
            how="inner"
        )
        
        # Aseguramos el orden original de las predicciones
        raw_sample = pd.merge(
            sample_preds[["LapUID", "SampleInLap"]], 
            merged, 
            on=["LapUID", "SampleInLap"], 
            how="left"
        )

        # 5. Reconstruimos la matriz
        x_reconstructed = reconstruir_matriz_features(raw_sample, contrato)
        
        # 6. Escalar
        x_scaled = scaler.transform(x_reconstructed)
        
        # 7. Predecir
        y_hat_reconstructed = model.predict(x_scaled)
        y_hat_original = sample_preds[f"y_pred_{best_model_name}"].values
        
        # 8. Comparar
        # Utilizamos np.allclose para ignorar pequeños errores de redondeo de punto flotante
        np.testing.assert_allclose(
            y_hat_original, 
            y_hat_reconstructed, 
            rtol=1e-4, 
            atol=1e-4,
            err_msg="Las predicciones sobre la matriz reconstruida no coinciden."
        )


if __name__ == "__main__":
    unittest.main()
