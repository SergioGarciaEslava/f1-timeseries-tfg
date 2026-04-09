"""Fase 1: extrae telemetria limpia a 1 Hz con FastF1 y la guarda en parquet."""

from __future__ import annotations

import fastf1
import pandas as pd

from src import config
from src.pipeline_datos import TELEMETRY_COLUMNS, es_vuelta_limpia, unir_meteorologia_en_vuelta
from src.utils_rutas import construir_identificador_vuelta, asegurar_directorios, imprimir_fase, crear_nombre_seguro


def _construir_regla_remuestreo(sample_rate_hz: int) -> str:
    """Convierte una frecuencia en Hz en una regla de resample para pandas.

    Recibe:
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.

    Devuelve:
        Una cadena con el resultado.
    """
    milisegundos = int(round(1000 / sample_rate_hz))
    return f"{milisegundos}ms"


def _normalizar_canal_entero(telemetria: pd.DataFrame, nombre_columna: str, tipo_dato: str) -> None:
    """Normaliza un canal discreto y lo convierte al tipo entero indicado.

    Recibe:
        telemetria: DataFrame con los canales de telemetria a normalizar.
        nombre_columna: Nombre de la columna o canal que se quiere tratar.
        tipo_dato: Tipo numerico final que se quiere aplicar al canal.

    Devuelve:
        No devuelve ningun valor.
    """
    if nombre_columna not in telemetria.columns:
        return

    telemetria[nombre_columna] = (
        pd.to_numeric(telemetria[nombre_columna], errors="coerce")
        .ffill()
        .bfill()
        .fillna(0)
        .astype(tipo_dato)
    )


def obtener_vueltas_limpias_por_piloto(sesion, piloto: str):
    """Devuelve las vueltas limpias disponibles para un piloto en una sesion.

    Recibe:
        sesion: Sesion de FastF1 que aporta vueltas, telemetria o datos auxiliares.
        piloto: Codigo del piloto que se quiere procesar.

    Devuelve:
        El resultado calculado por la funcion.
    """
    vueltas_piloto = sesion.laps.pick_drivers([piloto])
    if vueltas_piloto.empty:
        print(f"  - {piloto}: descartado (no corrio este GP o no hay vueltas)")
        return vueltas_piloto

    mascara_limpias = vueltas_piloto.apply(
        lambda lap_row: es_vuelta_limpia(lap_row, config.CLEAN_TRACK_STATUS),
        axis=1,
    )
    vueltas_limpias = vueltas_piloto[mascara_limpias]

    if config.USE_SMALL_SAMPLE and config.MAX_LAPS_PER_DRIVER is not None:
        vueltas_limpias = vueltas_limpias.head(config.MAX_LAPS_PER_DRIVER)

    return vueltas_limpias


def extraer_telemetria_vuelta(lap) -> pd.DataFrame:
    """Extrae la telemetria de una vuelta a frecuencia fija.

    Recibe:
        lap: Vuelta individual sobre la que trabaja la funcion.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    regla_remuestreo = _construir_regla_remuestreo(config.SAMPLE_RATE_HZ)

    datos_coche = lap.get_car_data(interpolate_edges=True).add_distance()
    datos_posicion = lap.get_pos_data(interpolate_edges=True)

    datos_coche_remuestreados = datos_coche.resample_channels(rule=regla_remuestreo)
    datos_posicion_remuestreados = datos_posicion.resample_channels(rule=regla_remuestreo)

    columnas_posicion = [columna for columna in ["Date", "X", "Y"] if columna in datos_posicion_remuestreados.columns]
    telemetria = datos_coche_remuestreados.merge(
        datos_posicion_remuestreados[columnas_posicion],
        on="Date",
        how="left",
    )
    telemetria = telemetria.sort_values("Date", kind="mergesort").reset_index(drop=True)

    if "X" in telemetria.columns:
        telemetria["X"] = pd.to_numeric(telemetria["X"], errors="coerce").interpolate(limit_direction="both")
    if "Y" in telemetria.columns:
        telemetria["Y"] = pd.to_numeric(telemetria["Y"], errors="coerce").interpolate(limit_direction="both")

    _normalizar_canal_entero(telemetria, "Brake", "int8")
    _normalizar_canal_entero(telemetria, "DRS", "int16")
    _normalizar_canal_entero(telemetria, "nGear", "int8")

    columnas_disponibles = [columna for columna in TELEMETRY_COLUMNS if columna in telemetria.columns]
    if "Distance" not in columnas_disponibles:
        return pd.DataFrame()

    return telemetria[columnas_disponibles].copy()


def construir_metadatos_vuelta(vuelta, ano: int, gran_premio: str, piloto: str) -> dict[str, object]:
    """Construye los metadatos que se anaden a cada muestra de una vuelta.

    Recibe:
        vuelta: Vuelta individual sobre la que trabaja la funcion.
        ano: Ano de la temporada que se esta usando.
        gran_premio: Nombre del gran premio asociado a la operacion.
        piloto: Codigo del piloto que se quiere procesar.

    Devuelve:
        Un diccionario con los datos generados.
    """
    numero_vuelta = int(vuelta["LapNumber"])
    return {
        "Year": ano,
        "GP": gran_premio,
        "Driver": piloto,
        "Team": vuelta.get("Team"),
        "Stint": vuelta.get("Stint"),
        "Compound": vuelta.get("Compound"),
        "TyreLife": vuelta.get("TyreLife"),
        "FreshTyre": vuelta.get("FreshTyre"),
        "LapNumber": numero_vuelta,
        "LapUID": construir_identificador_vuelta(ano, gran_premio, piloto, numero_vuelta),
    }


def anadir_metadatos_vuelta(datos_vuelta: pd.DataFrame, metadatos: dict[str, object]) -> pd.DataFrame:
    """Anade los metadatos de vuelta a cada fila de telemetria.

    Recibe:
        datos_vuelta: DataFrame con las muestras de una vuelta.
        metadatos: Diccionario con metadatos que se anaden a una vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    datos_vuelta_con_metadatos = datos_vuelta.copy()
    for nombre_columna, valor in metadatos.items():
        datos_vuelta_con_metadatos[nombre_columna] = valor

    datos_vuelta_con_metadatos["SampleInLap"] = range(len(datos_vuelta_con_metadatos))
    return datos_vuelta_con_metadatos


def extraer_telemetria_piloto(sesion, ano: int, gran_premio: str, piloto: str) -> pd.DataFrame:
    """Extrae la telemetria de vueltas limpias para un piloto en una sesion.

    Recibe:
        sesion: Sesion de FastF1 que aporta vueltas, telemetria o datos auxiliares.
        ano: Ano de la temporada que se esta usando.
        gran_premio: Nombre del gran premio asociado a la operacion.
        piloto: Codigo del piloto que se quiere procesar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    vueltas_limpias = obtener_vueltas_limpias_por_piloto(sesion, piloto)
    if vueltas_limpias.empty:
        print(f"  - {piloto}: sin vueltas limpias")
        return pd.DataFrame()

    datos_meteorologia = sesion.weather_data.copy()
    vueltas_extraidas: list[pd.DataFrame] = []

    for _, vuelta in vueltas_limpias.iterlaps():
        try:
            telemetria_vuelta = extraer_telemetria_vuelta(vuelta)
        except Exception as error:
            print(f"    Vuelta {vuelta['LapNumber']} descartada ({error})")
            continue

        if telemetria_vuelta.empty:
            continue

        datos_vuelta_con_meteorologia = unir_meteorologia_en_vuelta(telemetria_vuelta, datos_meteorologia)
        metadatos_vuelta = construir_metadatos_vuelta(vuelta, ano, gran_premio, piloto)
        datos_vuelta_finales = anadir_metadatos_vuelta(datos_vuelta_con_meteorologia, metadatos_vuelta)
        vueltas_extraidas.append(datos_vuelta_finales)

    if not vueltas_extraidas:
        return pd.DataFrame()

    return pd.concat(vueltas_extraidas, ignore_index=True)


def ejecutar_extraccion() -> None:
    """Ejecuta la extraccion FastF1 para temporadas, carreras y pilotos configurados.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 1 - EXTRACT DATA")
    print(f"Modo de extraccion: {config.RUN_MODE}")

    asegurar_directorios(
        [
            config.CACHE_DIR,
            config.RAW_DATA_DIR,
            config.INTERIM_DATA_DIR,
            config.PROCESSED_DATA_DIR,
            config.FEATURE_SELECTION_DIR,
            config.MODELS_DIR,
            config.EVALUATION_DIR,
        ]
    )

    fastf1.Cache.enable_cache(str(config.CACHE_DIR))

    total_filas = 0
    total_vueltas = 0

    for ano in config.YEARS:
        try:
            lista_grandes_premios = config.GPS_BY_YEAR[ano]
            lista_pilotos = config.DRIVERS_BY_YEAR[ano]
        except KeyError as error:
            print(f"Ano {ano} descartado: falta una clave en config -> {error}")
            continue

        for gran_premio in lista_grandes_premios:
            print(f"Cargando sesion: {ano} {gran_premio} ({config.SESSION_TYPE})")
            try:
                sesion = fastf1.get_session(ano, gran_premio, config.SESSION_TYPE)
                sesion.load()
            except Exception as error:
                print(f"Sesion descartada: {ano} {gran_premio} ({config.SESSION_TYPE}) -> {error}")
                continue

            etiqueta_gran_premio = crear_nombre_seguro(gran_premio)

            for piloto in lista_pilotos:
                print(f"Extrayendo piloto {piloto}...")
                datos_piloto = extraer_telemetria_piloto(sesion, ano, gran_premio, piloto)
                if datos_piloto.empty:
                    continue

                archivo_salida = (
                    config.RAW_DATA_DIR
                    / f"{ano}_{etiqueta_gran_premio}_{piloto}_{config.SESSION_TYPE}.parquet"
                )
                datos_piloto.to_parquet(archivo_salida, index=False)

                filas_piloto = len(datos_piloto)
                vueltas_piloto = datos_piloto["LapUID"].nunique()
                total_filas += filas_piloto
                total_vueltas += vueltas_piloto

                print(f"  Guardado: {archivo_salida}")
                print(f"  Filas: {filas_piloto:,} | Vueltas: {vueltas_piloto}")

    print(f"\nExtraccion terminada. Filas totales: {total_filas:,}, vueltas totales: {total_vueltas}")


if __name__ == "__main__":
    ejecutar_extraccion()
