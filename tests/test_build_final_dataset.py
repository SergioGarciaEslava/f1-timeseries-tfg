import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data import build_final_dataset


class BuildFinalDatasetParallelTests(unittest.TestCase):
    def test_iterar_chunks_vueltas_desde_parquet_limita_vueltas_en_memoria(self):
        base_df = pd.DataFrame(
            {
                "LapUID": ["L1", "L1", "L2", "L3"],
                "SampleInLap": [0, 1, 0, 0],
                "Speed": [100.0, 101.0, 102.0, 103.0],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_file = Path(tmpdir) / "base.parquet"
            base_df.to_parquet(parquet_file, index=False)

            result = list(
                build_final_dataset._iterar_chunks_vueltas_desde_parquet(
                    parquet_file,
                    laps_per_chunk=2,
                )
            )

        self.assertEqual([chunk_id for chunk_id, _, _ in result], [1, 2])
        self.assertEqual(result[0][1], ["L1", "L2"])
        self.assertEqual(result[1][1], ["L3"])
        self.assertEqual(result[0][2]["LapUID"].tolist(), ["L1", "L1", "L2"])
        self.assertEqual(result[1][2]["LapUID"].tolist(), ["L3"])
        self.assertEqual(list(result[0][2].columns), list(base_df.columns))

    def test_contar_vueltas_desde_parquet_no_carga_dataframe_completo(self):
        base_df = pd.DataFrame(
            {
                "LapUID": ["L1", "L1", "L2", "L3"],
                "SampleInLap": [0, 1, 0, 0],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_file = Path(tmpdir) / "base.parquet"
            base_df.to_parquet(parquet_file, index=False)
            with patch.object(
                build_final_dataset.pd,
                "read_parquet",
                side_effect=AssertionError("No debe cargar el parquet completo"),
            ):
                total_laps = build_final_dataset._contar_vueltas_desde_parquet(
                    parquet_file
                )

        self.assertEqual(total_laps, 3)

    def test_procesar_chunk_usa_dataframe_recibido_sin_releer_parquet(self):
        lap_data = pd.DataFrame(
            {
                "LapUID": ["L1", "L1", "L2"],
                "SampleInLap": [0, 1, 0],
                "Speed": [100.0, 101.0, 102.0],
            }
        )

        def fake_build(group, selected_features, tsfel_config):
            return group.copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "chunk.parquet"
            with (
                patch.object(
                    build_final_dataset.pd,
                    "read_parquet",
                    side_effect=AssertionError("No debe releer parquet por chunk"),
                ),
                patch.object(
                    build_final_dataset,
                    "construir_datos_finales_vuelta",
                    side_effect=fake_build,
                ),
            ):
                _, n_laps = build_final_dataset._procesar_chunk(
                    lap_uids=["L1"],
                    lap_data=lap_data.loc[lap_data["LapUID"] == "L1"],
                    output_file=str(output_file),
                    selected_features=None,
                    tsfel_config={},
                )

        self.assertEqual(n_laps, 1)

    def test_procesar_chunk_descarta_vuelta_fallida_sin_abortar_chunk(self):
        lap_data = pd.DataFrame(
            {
                "LapUID": ["L1", "L2"],
                "SampleInLap": [0, 0],
                "Speed": [100.0, 102.0],
            }
        )

        def fake_build(group, selected_features, tsfel_config):
            if group["LapUID"].iloc[0] == "L2":
                raise ValueError("TSFEL fallo")
            return group.copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "chunk.parquet"
            with (
                patch.object(
                    build_final_dataset,
                    "construir_datos_finales_vuelta",
                    side_effect=fake_build,
                ),
                patch("builtins.print"),
            ):
                _, n_laps = build_final_dataset._procesar_chunk(
                    lap_uids=["L1", "L2"],
                    lap_data=lap_data,
                    output_file=str(output_file),
                    selected_features=None,
                    tsfel_config={},
                )

        self.assertEqual(n_laps, 1)


if __name__ == "__main__":
    unittest.main()
