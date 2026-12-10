"""Cliente HTTP de OpenF1 con cache atomica en disco y limite de peticiones."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests

from src.config import config
from src.config.rosters import OPENF1_CIRCUIT_BY_GP


class ClienteOpenF1:
    """Cliente con cache determinista, ventana deslizante (req/s y req/min) y reintentos."""

    def __init__(
        self,
        base_url: str | None = None,
        cache_dir: str | Path | None = None,
        min_interval_seconds: float | None = None,
        max_requests_per_minute: int | None = None,
        max_retries: int | None = None,
        timeout_seconds: float | None = None,
        session: requests.Session | None = None,
    ):
        self.base_url = (base_url or config.openf1.base_url).rstrip("/")
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else config.paths.cache_dir / "openf1"
        )
        self.min_interval_seconds = (
            config.openf1.min_request_interval_seconds
            if min_interval_seconds is None
            else min_interval_seconds
        )
        self.max_requests_per_minute = (
            config.openf1.max_requests_per_minute
            if max_requests_per_minute is None
            else max_requests_per_minute
        )
        self.max_retries = (
            config.openf1.max_retries if max_retries is None else max_retries
        )
        self.timeout_seconds = (
            config.openf1.timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self.session = session or requests.Session()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._request_timestamps: deque[float] = deque()

    def obtener(
        self, endpoint: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Devuelve las filas de un endpoint, usando cache atomica en disco si existe."""
        raw_params = params or {}
        claves_nulas = [clave for clave, valor in raw_params.items() if valor is None]
        if claves_nulas:
            raise ValueError(
                f"Parametros nulos no permitidos en {endpoint}: {claves_nulas}"
            )

        cache_path = self._ruta_cache(endpoint, raw_params)
        cached = self._leer_cache(cache_path)
        if cached is not None:
            return cached

        payload = self._consultar_con_reintentos(endpoint, raw_params)
        self._escribir_cache_atomica(cache_path, payload)
        return payload

    def _ruta_cache(self, endpoint: str, params: dict[str, Any]) -> Path:
        clave = json.dumps(
            [endpoint, sorted(params.items())], sort_keys=True, default=str
        )
        digest = hashlib.sha256(clave.encode("utf-8")).hexdigest()[:16]
        prefijo = endpoint.strip("/").replace("/", "_") or "openf1"
        return self.cache_dir / f"{prefijo}_{digest}.json"

    @staticmethod
    def _leer_cache(cache_path: Path) -> list[dict[str, Any]] | None:
        if not cache_path.exists():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cache_path.unlink(missing_ok=True)
            return None
        if not isinstance(payload, list):
            cache_path.unlink(missing_ok=True)
            return None
        return payload

    @staticmethod
    def _escribir_cache_atomica(
        cache_path: Path, payload: list[dict[str, Any]]
    ) -> None:
        tmp_path = cache_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, cache_path)

    def _esperar_turno(self) -> None:
        """Respeta separacion minima por segundo y ventana deslizante de 60 s."""
        now = time.monotonic()
        espera = 0.0

        if self._request_timestamps and self.min_interval_seconds > 0:
            espera = max(
                espera,
                self.min_interval_seconds - (now - self._request_timestamps[-1]),
            )

        if self.max_requests_per_minute > 0:
            while (
                self._request_timestamps and now - self._request_timestamps[0] >= 60.0
            ):
                self._request_timestamps.popleft()
            if len(self._request_timestamps) >= self.max_requests_per_minute:
                espera = max(espera, 60.05 - (now - self._request_timestamps[0]))

        if espera > 0:
            time.sleep(espera)

        timestamp = time.monotonic()
        if self.max_requests_per_minute > 0:
            while (
                self._request_timestamps
                and timestamp - self._request_timestamps[0] >= 60.0
            ):
                self._request_timestamps.popleft()
        self._request_timestamps.append(timestamp)

    def _consultar_con_reintentos(
        self, endpoint: str, params: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Ejecuta GET con reintentos exponenciales; 404 devuelve lista vacia."""
        url = f"{self.base_url}{endpoint}"
        for intento in range(self.max_retries + 1):
            self._esperar_turno()
            espera: float | None = None
            try:
                response = self.session.get(
                    url, params=params, timeout=self.timeout_seconds
                )
            except requests.RequestException:
                if intento >= self.max_retries:
                    raise
                espera = float(2**intento)
            else:
                if response.status_code == 404:
                    return []
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    if intento >= self.max_retries:
                        response.raise_for_status()
                    espera = self._espera_reintento(response, intento)
                else:
                    response.raise_for_status()
                    payload = response.json()
                    if not isinstance(payload, list):
                        raise ValueError(
                            f"Respuesta inesperada de OpenF1 en {endpoint}: "
                            f"{type(payload).__name__}"
                        )
                    return payload

            time.sleep(espera)

        return []

    @staticmethod
    def _espera_reintento(response: requests.Response, intento: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        return float(2**intento)


def obtener_sesion_carrera(
    cliente: ClienteOpenF1,
    year: int,
    grand_prix: str,
    session_name: str = "Race",
) -> dict[str, Any] | None:
    """Localiza la sesion de OpenF1 por `circuit_short_name` canonico."""
    circuito = OPENF1_CIRCUIT_BY_GP.get(grand_prix)
    if circuito is None:
        return None

    objetivo = circuito.strip().casefold()
    sesiones = cliente.obtener(
        "/sessions", {"year": year, "session_name": session_name}
    )
    for sesion in sesiones:
        nombre = str(sesion.get("circuit_short_name") or "").strip().casefold()
        if nombre == objetivo:
            return sesion
    return None
