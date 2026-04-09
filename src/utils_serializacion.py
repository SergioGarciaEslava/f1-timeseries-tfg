"""Utilidades de serializacion y conversion segura a JSON."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def a_valor_json(valor: Any) -> Any:
    """Convierte escalares de numpy y pandas a valores compatibles con JSON.

    Recibe:
        valor: Valor que se quiere convertir a un formato JSON seguro.

    Devuelve:
        El valor calculado por la funcion.
    """
    if isinstance(valor, np.integer):
        return int(valor)
    if isinstance(valor, np.floating):
        numero = float(valor)
        if np.isnan(numero):
            return None
        return numero
    if pd.isna(valor):
        return None
    return valor


def guardar_json(ruta: Path, contenido: Any) -> None:
    """Guarda un JSON con indentacion legible.

    Recibe:
        ruta: Ruta del fichero que se quiere escribir.
        contenido: Contenido que se quiere guardar en formato JSON.

    Devuelve:
        No devuelve ningun valor.
    """
    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(contenido, archivo, indent=2, ensure_ascii=False)
