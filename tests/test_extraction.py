import unittest

import pandas as pd

from src.data.extraction import _normalizar_canal_entero


class ExtractionLeakageTests(unittest.TestCase):
    def test_normalizar_canal_entero_no_rellena_hacia_atras(self):
        telemetry = pd.DataFrame({"Brake": [None, 1, 0]})

        _normalizar_canal_entero(telemetry, "Brake", "int8")

        self.assertEqual(telemetry["Brake"].tolist(), [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
