import ast
import unittest
from pathlib import Path


RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
CARPETA_SRC = RAIZ_PROYECTO / "src"

ARCHIVOS_ANTIGUOS = {
    "extract_data.py",
    "build_dataset.py",
    "data_pipeline.py",
    "feature_selection_tsfel.py",
    "train_baseline.py",
    "evaluate_models.py",
    "detect_anomalies.py",
    "inspect_anomalies.py",
}

ARCHIVOS_NUEVOS = {
    "extraer_datos.py",
    "construir_dataset.py",
    "pipeline_datos.py",
    "seleccion_tsfel.py",
    "entrenar_modelos.py",
    "evaluar_modelos.py",
    "detectar_anomalias.py",
    "inspeccionar_anomalias.py",
}

ARCHIVOS_UTILITARIOS_NUEVOS = {
    "utils_rutas.py",
    "utils_datos.py",
    "utils_parquet.py",
    "utils_serializacion.py",
}

MODULOS_ANTIGUOS = {
    "src.extract_data",
    "src.build_dataset",
    "src.data_pipeline",
    "src.feature_selection_tsfel",
    "src.train_baseline",
    "src.evaluate_models",
    "src.detect_anomalies",
    "src.inspect_anomalies",
}

MODULOS_NUEVOS = {
    "src.extraer_datos",
    "src.construir_dataset",
    "src.pipeline_datos",
    "src.seleccion_tsfel",
    "src.entrenar_modelos",
    "src.evaluar_modelos",
    "src.detectar_anomalias",
    "src.inspeccionar_anomalias",
}


def iterar_imports_desde_python() -> set[str]:
    modulos_importados: set[str] = set()

    rutas_python = [RAIZ_PROYECTO / "main.py", *sorted(CARPETA_SRC.glob("*.py"))]
    for ruta in rutas_python:
        arbol = ast.parse(ruta.read_text(encoding="utf-8"))
        for nodo in ast.walk(arbol):
            if isinstance(nodo, ast.ImportFrom) and nodo.module is not None:
                modulos_importados.add(nodo.module)

    return modulos_importados


class RefactorEstructuraSrcTests(unittest.TestCase):
    def test_no_quedan_archivos_principales_antiguos(self) -> None:
        archivos_actuales = {ruta.name for ruta in CARPETA_SRC.glob("*.py")}
        self.assertTrue(
            ARCHIVOS_NUEVOS.issubset(archivos_actuales),
            "Deben existir los modulos principales con nombres en espanol.",
        )
        self.assertFalse(
            bool(ARCHIVOS_ANTIGUOS & archivos_actuales),
            "No deben quedar archivos principales con nombres antiguos.",
        )
        self.assertTrue(
            ARCHIVOS_UTILITARIOS_NUEVOS.issubset(archivos_actuales),
            "Deben existir los modulos utilitarios nuevos por responsabilidad.",
        )
        self.assertNotIn("utils.py", archivos_actuales, "El modulo utils.py antiguo no debe seguir presente.")

    def test_no_quedan_imports_a_modulos_antiguos(self) -> None:
        modulos_importados = iterar_imports_desde_python()
        self.assertTrue(
            MODULOS_NUEVOS.issubset(modulos_importados),
            "Los imports deben apuntar a los modulos principales renombrados.",
        )
        self.assertFalse(
            bool(MODULOS_ANTIGUOS & modulos_importados),
            "No deben quedar imports a los modulos principales antiguos.",
        )


if __name__ == "__main__":
    unittest.main()
