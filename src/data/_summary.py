"""Helper para escribir JSONs de resumen con metadatos."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import config


def construir_meta(phase: str, scopes: list[str]) -> dict[str, Any]:
    """Construye el bloque meta con flow_version, timestamp y snapshot de config."""
    snapshot: dict[str, Any] = {}
    for scope in scopes:
        instance = getattr(config, scope)
        snapshot[scope] = _serializable(asdict(instance))

    return {
        "flow_version": config.pipeline.flow_version,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "phase": phase,
        "config_snapshot": snapshot,
    }


def escribir_resumen(
    path: Path, phase: str, scopes: list[str], body: dict[str, Any]
) -> None:
    """Escribe un JSON con meta al inicio y el cuerpo aportado por la fase."""
    payload = {"meta": construir_meta(phase, scopes), **body}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=str)


def _serializable(value: Any) -> Any:
    """Convierte rutas y otros tipos no JSON a valores serializables."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serializable(item) for item in value]
    return value
