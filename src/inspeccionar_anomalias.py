"""Fase 8: inspeccion visual offline de vueltas anomalas."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
import sys

try:
    from src import config
    from src.utils_rutas import asegurar_directorios, imprimir_fase, crear_nombre_seguro
except ModuleNotFoundError:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src import config
    from src.utils_rutas import asegurar_directorios, imprimir_fase, crear_nombre_seguro

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FINAL_DATASET_FILE = config.PROCESSED_DATA_DIR / "final_dataset.parquet"
ANOMALY_SCORES_FILE = config.ANOMALY_DIR / "anomaly_scores.parquet"
ANOMALY_BY_LAP_FILE = config.ANOMALY_DIR / "anomaly_by_lap.parquet"
INSPECTION_SUMMARY_FILE = config.ANOMALY_DIR / "inspected_anomalies_summary.csv"
TELEMETRY_COLUMNS = [
    "LapUID",
    "SampleInLap",
    "Distance",
    "Speed",
    "Throttle",
    "Brake",
    "RPM",
    "X",
    "Y",
]
REQUIRED_TELEMETRY_COLUMNS = {"LapUID", "SampleInLap", "Distance"}


def cargar_tablas_entrada() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Carga las tablas ligeras necesarias para la fase de inspeccion de anomalias.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion o `None` si no hay resultado.
    """
    archivos_requeridos = [
        ANOMALY_SCORES_FILE,
        ANOMALY_BY_LAP_FILE,
    ]
    archivos_faltantes = [str(ruta) for ruta in archivos_requeridos if not ruta.exists()]
    if archivos_faltantes:
        print("Anomaly inspection skipped. Missing required files:")
        for ruta in archivos_faltantes:
            print(f" - {ruta}")
        return None

    puntuaciones_anomalia = pd.read_parquet(ANOMALY_SCORES_FILE)
    resumen_anomalias_vuelta = pd.read_parquet(ANOMALY_BY_LAP_FILE)

    columnas_scores_requeridas = {"LapUID", "SampleInLap", "anomaly_score"}
    columnas_vuelta_requeridas = {"LapUID", "Driver", "GP", "Year", "mean_anomaly_score", "max_anomaly_score"}

    columnas_scores_faltantes = sorted(columnas_scores_requeridas - set(puntuaciones_anomalia.columns))
    columnas_vuelta_faltantes = sorted(columnas_vuelta_requeridas - set(resumen_anomalias_vuelta.columns))

    if columnas_scores_faltantes:
        print(f"Anomaly inspection skipped. Missing columns in anomaly scores: {columnas_scores_faltantes}")
        return None
    if columnas_vuelta_faltantes:
        print(f"Anomaly inspection skipped. Missing columns in lap summary: {columnas_vuelta_faltantes}")
        return None

    return puntuaciones_anomalia, resumen_anomalias_vuelta


def obtener_columnas_telemetria_disponibles(dataset_path: Path) -> list[str]:
    """Devuelve las columnas disponibles en el parquet final sin cargar sus filas.

    Recibe:
        dataset_path: Ruta al parquet que contiene la telemetria final.

    Devuelve:
        Una lista de cadenas con el resultado.
    """
    columnas_esquema = pq.ParquetFile(dataset_path).schema_arrow.names
    return [columna for columna in TELEMETRY_COLUMNS if columna in columnas_esquema]


def cargar_telemetria_requerida(dataset_path: Path, identificadores_vuelta: list[str]) -> pd.DataFrame:
    """Lee solo las vueltas y columnas necesarias para la inspeccion visual.

    Recibe:
        dataset_path: Ruta al parquet que contiene la telemetria final.
        identificadores_vuelta: Lista de identificadores de vuelta que se quieren recuperar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    vueltas_unicas = list(dict.fromkeys(str(identificador) for identificador in identificadores_vuelta))
    columnas_disponibles = obtener_columnas_telemetria_disponibles(dataset_path)

    if not vueltas_unicas or not columnas_disponibles:
        return pd.DataFrame(columns=columnas_disponibles or TELEMETRY_COLUMNS)

    return pd.read_parquet(
        dataset_path,
        columns=columnas_disponibles,
        filters=[("LapUID", "in", vueltas_unicas)],
    )


def construir_tabla_puntuacion_vueltas(puntuaciones_anomalia: pd.DataFrame) -> pd.DataFrame:
    """Construye estadisticos por vuelta a partir de scores por muestra.

    Recibe:
        puntuaciones_anomalia: Tabla con scores de anomalia por muestra.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    columnas_agrupacion = [
        columna
        for columna in ["LapUID", "Year", "GP", "Driver", "LapNumber"]
        if columna in puntuaciones_anomalia.columns
    ]
    puntuaciones_vuelta = (
        puntuaciones_anomalia.groupby(columnas_agrupacion, dropna=False)
        .agg(
            mean_anomaly_score=("anomaly_score", "mean"),
            max_anomaly_score=("anomaly_score", "max"),
            sample_count=("anomaly_score", "size"),
        )
        .reset_index()
    )
    return puntuaciones_vuelta.sort_values(
        ["mean_anomaly_score", "max_anomaly_score"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)


def seleccionar_vueltas_anomalas_principales(resumen_anomalias_vuelta: pd.DataFrame) -> pd.DataFrame:
    """Selecciona las vueltas mas anomalas usando el ranking configurado.

    Recibe:
        resumen_anomalias_vuelta: Tabla resumen con scores agregados por vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    ranking = resumen_anomalias_vuelta.sort_values(
        ["mean_anomaly_score", "max_anomaly_score"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    return ranking.head(int(config.ANOMALY_PLOTS_TOP_LAPS)).copy()


def construir_fila_referencia_faltante(vuelta_objetivo: pd.Series) -> dict[str, object]:
    """Construye una fila resumen cuando no se encuentra referencia para una vuelta.

    Recibe:
        vuelta_objetivo: Fila que describe la vuelta anomala que se quiere inspeccionar.

    Devuelve:
        Un diccionario con los datos generados.
    """
    return {
        "LapUID": vuelta_objetivo["LapUID"],
        "Driver": vuelta_objetivo["Driver"],
        "GP": vuelta_objetivo["GP"],
        "Year": vuelta_objetivo["Year"],
        "mean_anomaly_score": float(vuelta_objetivo["mean_anomaly_score"]),
        "max_anomaly_score": float(vuelta_objetivo["max_anomaly_score"]),
        "reference_lap_uid": "",
        "reference_found": False,
        "reference_mode": "not_found",
        "comparison_plot_file": "",
        "delta_plot_file": "",
        "track_plot_file": "",
    }


def resolver_pares_inspeccion(
    vueltas_anomalas: pd.DataFrame,
    puntuaciones_vuelta: pd.DataFrame,
) -> tuple[list[tuple[pd.Series, pd.Series, str]], list[dict[str, object]], list[str]]:
    """Resuelve referencias antes de cargar la telemetria necesaria para inspeccion.

    Recibe:
        vueltas_anomalas: Tabla con las vueltas anomalas seleccionadas para inspeccion.
        puntuaciones_vuelta: Tabla con puntuaciones agregadas por vuelta.

    Devuelve:
        Una tupla con los valores generados por la funcion.
    """
    pares_inspeccion: list[tuple[pd.Series, pd.Series, str]] = []
    filas_resumen: list[dict[str, object]] = []
    vueltas_requeridas: list[str] = []

    for _, vuelta_objetivo in vueltas_anomalas.iterrows():
        vuelta_referencia, modo_referencia = buscar_vuelta_referencia(vuelta_objetivo, puntuaciones_vuelta)
        if vuelta_referencia is None:
            print(
                f"Skipped {vuelta_objetivo['LapUID']}: no reference lap found for "
                "same driver/same GP or same driver/same Year."
            )
            filas_resumen.append(construir_fila_referencia_faltante(vuelta_objetivo))
            continue

        pares_inspeccion.append((vuelta_objetivo, vuelta_referencia, modo_referencia))
        vueltas_requeridas.extend([str(vuelta_objetivo["LapUID"]), str(vuelta_referencia["LapUID"])])

    vueltas_requeridas = list(dict.fromkeys(vueltas_requeridas))
    return pares_inspeccion, filas_resumen, vueltas_requeridas


def buscar_vuelta_referencia(
    vuelta_objetivo: pd.Series,
    puntuaciones_vuelta: pd.DataFrame,
) -> tuple[pd.Series | None, str]:
    """Busca una vuelta de referencia con mismo piloto/GP y luego mismo piloto/ano.

    Recibe:
        vuelta_objetivo: Fila que describe la vuelta anomala que se quiere inspeccionar.
        puntuaciones_vuelta: Tabla con puntuaciones agregadas por vuelta.

    Devuelve:
        Una `Series` con el resultado calculado o `None` si no hay resultado.
    """
    filtro_base = puntuaciones_vuelta["LapUID"] != vuelta_objetivo["LapUID"]

    misma_referencia_gp = puntuaciones_vuelta.loc[
        filtro_base
        & (puntuaciones_vuelta["Driver"] == vuelta_objetivo["Driver"])
        & (puntuaciones_vuelta["GP"] == vuelta_objetivo["GP"])
    ]
    if not misma_referencia_gp.empty:
        return misma_referencia_gp.iloc[0], "same_driver_same_gp"

    misma_referencia_ano = puntuaciones_vuelta.loc[
        filtro_base
        & (puntuaciones_vuelta["Driver"] == vuelta_objetivo["Driver"])
        & (puntuaciones_vuelta["Year"] == vuelta_objetivo["Year"])
    ]
    if not misma_referencia_ano.empty:
        return misma_referencia_ano.iloc[0], "same_driver_same_year"

    return None, "not_found"


def unir_muestras_vuelta(
    dataset_final: pd.DataFrame,
    puntuaciones_anomalia: pd.DataFrame,
    identificador_vuelta: str,
) -> pd.DataFrame:
    """Une telemetria y scores de anomalia para una vuelta usando claves locales.

    Recibe:
        dataset_final: DataFrame con la telemetria final ya cargada.
        puntuaciones_anomalia: Tabla con scores de anomalia por muestra.
        identificador_vuelta: Identificador unico de la vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    telemetria = dataset_final.loc[dataset_final["LapUID"] == identificador_vuelta].copy()
    puntuaciones = puntuaciones_anomalia.loc[puntuaciones_anomalia["LapUID"] == identificador_vuelta].copy()

    if telemetria.empty or puntuaciones.empty:
        return pd.DataFrame()

    claves_union = ["LapUID", "SampleInLap"]
    tabla_unida = telemetria.merge(
        puntuaciones[claves_union + ["anomaly_score"]],
        on=claves_union,
        how="inner",
    )
    if tabla_unida.empty:
        return tabla_unida

    columnas_orden = [columna for columna in ["Distance", "SampleInLap"] if columna in tabla_unida.columns]
    tabla_unida = tabla_unida.sort_values(columnas_orden, kind="mergesort").reset_index(drop=True)
    return tabla_unida


def preparar_tabla_distancia(muestras_vuelta: pd.DataFrame) -> pd.DataFrame:
    """Conserva distancias validas y fuerza un eje monotono para interpolar.

    Recibe:
        muestras_vuelta: Muestras temporales de una vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    tabla_distancia = muestras_vuelta.dropna(subset=["Distance"]).copy()
    if tabla_distancia.empty:
        return tabla_distancia

    tabla_distancia = tabla_distancia.sort_values("Distance", kind="mergesort")
    tabla_distancia = tabla_distancia.drop_duplicates(subset=["Distance"], keep="first")
    return tabla_distancia.reset_index(drop=True)


def interpolar_serie_referencia(
    tabla_anomala: pd.DataFrame,
    tabla_referencia: pd.DataFrame,
    nombre_columna: str,
) -> np.ndarray:
    """Interpola una senal de referencia sobre la malla de distancia de la vuelta anomala.

    Recibe:
        tabla_anomala: `DataFrame` con la informacion de la vuelta anomala.
        tabla_referencia: Tabla de referencia que se quiere interpolar.
        nombre_columna: Nombre de la columna o canal que se quiere tratar.

    Devuelve:
        Resultado tipado como `np.ndarray`.
    """
    if nombre_columna not in tabla_anomala.columns or nombre_columna not in tabla_referencia.columns:
        return np.full(len(tabla_anomala), np.nan)

    referencia_valida = tabla_referencia.dropna(subset=[nombre_columna]).copy()
    if len(referencia_valida) < 2:
        return np.full(len(tabla_anomala), np.nan)

    return np.interp(
        tabla_anomala["Distance"].to_numpy(dtype=float),
        referencia_valida["Distance"].to_numpy(dtype=float),
        referencia_valida[nombre_columna].to_numpy(dtype=float),
    )


def construir_tabla_alineada(muestras_anomalas: pd.DataFrame, muestras_referencia: pd.DataFrame) -> pd.DataFrame:
    """Alinea la vuelta de referencia con la vuelta anomala por interpolacion en distancia.

    Recibe:
        muestras_anomalas: `DataFrame` con la informacion de la vuelta anomala.
        muestras_referencia: Muestras de la vuelta de referencia.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    tabla_anomala = preparar_tabla_distancia(muestras_anomalas)
    tabla_referencia = preparar_tabla_distancia(muestras_referencia)

    if len(tabla_anomala) < 2 or len(tabla_referencia) < 2:
        return pd.DataFrame()

    tabla_alineada = pd.DataFrame()
    tabla_alineada["Distance"] = tabla_anomala["Distance"].to_numpy(dtype=float)

    for nombre_columna in ["Speed", "Throttle", "Brake", "RPM", "anomaly_score", "X", "Y"]:
        if nombre_columna in tabla_anomala.columns:
            tabla_alineada[f"anomaly_{nombre_columna}"] = tabla_anomala[nombre_columna].to_numpy()
        else:
            tabla_alineada[f"anomaly_{nombre_columna}"] = np.nan

        tabla_alineada[f"reference_{nombre_columna}"] = interpolar_serie_referencia(
            tabla_anomala=tabla_anomala,
            tabla_referencia=tabla_referencia,
            nombre_columna=nombre_columna,
        )

    tabla_alineada["speed_delta"] = tabla_alineada["anomaly_Speed"] - tabla_alineada["reference_Speed"]
    tabla_alineada["throttle_delta"] = tabla_alineada["anomaly_Throttle"] - tabla_alineada["reference_Throttle"]
    tabla_alineada["brake_delta"] = tabla_alineada["anomaly_Brake"] - tabla_alineada["reference_Brake"]
    return tabla_alineada


def guardar_figura_principal(
    tabla_alineada: pd.DataFrame,
    vuelta_objetivo: pd.Series,
    vuelta_referencia: pd.Series,
    modo_referencia: str,
    ruta_salida: Path,
) -> None:
    """Guarda la figura principal de comparacion con telemetria y score de anomalia.

    Recibe:
        tabla_alineada: Tabla ya alineada para generar figuras.
        vuelta_objetivo: Fila que describe la vuelta anomala que se quiere inspeccionar.
        vuelta_referencia: `Series` con los datos de entrada de `vuelta_referencia`.
        modo_referencia: Cadena de texto asociada a `modo_referencia`.
        ruta_salida: Ruta donde se guardara la figura.

    Devuelve:
        No devuelve ningun valor.
    """
    filas_metricas = [
        ("Speed", "Speed (km/h)"),
        ("Throttle", "Throttle (%)"),
        ("Brake", "Brake"),
        ("RPM", "RPM"),
        ("anomaly_score", "Anomaly score"),
    ]

    figura, ejes = plt.subplots(len(filas_metricas), 1, figsize=(14, 16), sharex=True)

    for eje, (nombre_metrica, etiqueta_eje) in zip(ejes, filas_metricas):
        eje.plot(
            tabla_alineada["Distance"],
            tabla_alineada[f"anomaly_{nombre_metrica}"],
            label=f"Anomalous lap {vuelta_objetivo['LapUID']}",
            linewidth=1.8,
            color="#c0392b",
        )
        eje.plot(
            tabla_alineada["Distance"],
            tabla_alineada[f"reference_{nombre_metrica}"],
            label=f"Reference lap {vuelta_referencia['LapUID']}",
            linewidth=1.5,
            color="#34495e",
            alpha=0.9,
        )
        eje.set_ylabel(etiqueta_eje)
        eje.grid(alpha=0.25)

    ejes[0].set_title(
        "Anomalous lap vs reference lap\n"
        f"Driver={vuelta_objetivo['Driver']} | GP={vuelta_objetivo['GP']} | Year={vuelta_objetivo['Year']} | "
        f"reference_mode={modo_referencia}"
    )
    ejes[-1].set_xlabel("Distance")
    ejes[0].legend(loc="upper right")

    figura.tight_layout()
    figura.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.close(figura)


def guardar_figura_delta(tabla_alineada: pd.DataFrame, vuelta_objetivo: pd.Series, ruta_salida: Path) -> None:
    """Guarda la figura de deltas frente a la vuelta de referencia elegida.

    Recibe:
        tabla_alineada: Tabla ya alineada para generar figuras.
        vuelta_objetivo: Fila que describe la vuelta anomala que se quiere inspeccionar.
        ruta_salida: Ruta donde se guardara la figura.

    Devuelve:
        No devuelve ningun valor.
    """
    filas_metricas = [
        ("speed_delta", "Speed delta"),
        ("throttle_delta", "Throttle delta"),
        ("brake_delta", "Brake delta"),
    ]

    figura, ejes = plt.subplots(len(filas_metricas), 1, figsize=(14, 10), sharex=True)

    for eje, (nombre_columna, etiqueta_eje) in zip(ejes, filas_metricas):
        eje.plot(
            tabla_alineada["Distance"],
            tabla_alineada[nombre_columna],
            linewidth=1.6,
            color="#d35400",
        )
        eje.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.7)
        eje.set_ylabel(etiqueta_eje)
        eje.grid(alpha=0.25)

    ejes[0].set_title(f"Telemetry deltas for {vuelta_objetivo['LapUID']}")
    ejes[-1].set_xlabel("Distance")

    figura.tight_layout()
    figura.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.close(figura)


def guardar_figura_trazado(tabla_alineada: pd.DataFrame, vuelta_objetivo: pd.Series, ruta_salida: Path) -> bool:
    """Guarda un mapa simple del circuito coloreado por anomalia si hay X/Y.

    Recibe:
        tabla_alineada: Tabla ya alineada para generar figuras.
        vuelta_objetivo: Fila que describe la vuelta anomala que se quiere inspeccionar.
        ruta_salida: Ruta donde se guardara la figura.

    Devuelve:
        Un valor booleano con el resultado.
    """
    columnas_requeridas = ["anomaly_X", "anomaly_Y", "anomaly_anomaly_score"]
    if any(columna not in tabla_alineada.columns for columna in columnas_requeridas):
        return False

    tabla_trazado = tabla_alineada.dropna(subset=["anomaly_X", "anomaly_Y"]).copy()
    if tabla_trazado.empty:
        return False

    figura, eje = plt.subplots(figsize=(10, 8))
    eje.plot(
        tabla_alineada["reference_X"],
        tabla_alineada["reference_Y"],
        color="#95a5a6",
        linewidth=1.4,
        alpha=0.9,
        label="Reference trace",
    )
    dispersion = eje.scatter(
        tabla_trazado["anomaly_X"],
        tabla_trazado["anomaly_Y"],
        c=tabla_trazado["anomaly_anomaly_score"],
        cmap="inferno",
        s=18,
        label="Anomalous trace",
    )
    eje.set_title(f"Track view colored by anomaly score: {vuelta_objetivo['LapUID']}")
    eje.set_xlabel("X")
    eje.set_ylabel("Y")
    eje.set_aspect("equal", adjustable="box")
    eje.grid(alpha=0.15)
    eje.legend(loc="best")
    figura.colorbar(dispersion, ax=eje, label="Anomaly score")

    figura.tight_layout()
    figura.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.close(figura)
    return True


def inspeccionar_una_vuelta(
    vuelta_objetivo: pd.Series,
    vuelta_referencia: pd.Series,
    modo_referencia: str,
    dataset_final: pd.DataFrame,
    puntuaciones_anomalia: pd.DataFrame,
) -> dict[str, object]:
    """Genera artefactos visuales para una vuelta anomala y devuelve una fila resumen.

    Recibe:
        vuelta_objetivo: Fila que describe la vuelta anomala que se quiere inspeccionar.
        vuelta_referencia: `Series` con los datos de entrada de `vuelta_referencia`.
        modo_referencia: Cadena de texto asociada a `modo_referencia`.
        dataset_final: DataFrame con la telemetria final ya cargada.
        puntuaciones_anomalia: Tabla con scores de anomalia por muestra.

    Devuelve:
        Un diccionario con los datos generados.
    """
    fila_resumen = {
        "LapUID": vuelta_objetivo["LapUID"],
        "Driver": vuelta_objetivo["Driver"],
        "GP": vuelta_objetivo["GP"],
        "Year": vuelta_objetivo["Year"],
        "mean_anomaly_score": float(vuelta_objetivo["mean_anomaly_score"]),
        "max_anomaly_score": float(vuelta_objetivo["max_anomaly_score"]),
        "reference_lap_uid": vuelta_referencia["LapUID"],
        "reference_found": True,
        "reference_mode": modo_referencia,
        "comparison_plot_file": "",
        "delta_plot_file": "",
        "track_plot_file": "",
    }

    muestras_anomalas = unir_muestras_vuelta(
        dataset_final,
        puntuaciones_anomalia,
        str(vuelta_objetivo["LapUID"]),
    )
    muestras_referencia = unir_muestras_vuelta(
        dataset_final,
        puntuaciones_anomalia,
        str(vuelta_referencia["LapUID"]),
    )

    if muestras_anomalas.empty:
        print(f"Skipped {vuelta_objetivo['LapUID']}: no telemetry + anomaly score samples found.")
        fila_resumen["reference_found"] = False
        return fila_resumen

    if muestras_referencia.empty:
        print(
            f"Skipped {vuelta_objetivo['LapUID']}: "
            f"reference lap {vuelta_referencia['LapUID']} has no merged samples."
        )
        fila_resumen["reference_found"] = False
        return fila_resumen

    tabla_alineada = construir_tabla_alineada(muestras_anomalas, muestras_referencia)
    if tabla_alineada.empty:
        print(f"Skipped {vuelta_objetivo['LapUID']}: could not align laps by Distance.")
        fila_resumen["reference_found"] = False
        return fila_resumen

    nombre_base = crear_nombre_seguro(str(vuelta_objetivo["LapUID"]))
    ruta_comparacion = config.ANOMALY_PLOTS_OUTPUT_DIR / f"{nombre_base}_comparison.png"
    ruta_delta = config.ANOMALY_PLOTS_OUTPUT_DIR / f"{nombre_base}_delta.png"
    ruta_trazado = config.ANOMALY_PLOTS_OUTPUT_DIR / f"{nombre_base}_track.png"

    guardar_figura_principal(tabla_alineada, vuelta_objetivo, vuelta_referencia, modo_referencia, ruta_comparacion)
    guardar_figura_delta(tabla_alineada, vuelta_objetivo, ruta_delta)
    tiene_trazado = guardar_figura_trazado(tabla_alineada, vuelta_objetivo, ruta_trazado)

    fila_resumen["comparison_plot_file"] = str(ruta_comparacion)
    fila_resumen["delta_plot_file"] = str(ruta_delta)
    fila_resumen["track_plot_file"] = str(ruta_trazado) if tiene_trazado else ""
    return fila_resumen


def ejecutar_inspeccion_anomalias() -> None:
    """Ejecuta una inspeccion visual offline simple de las vueltas mas anomalas.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 8 - VISUAL ANOMALY INSPECTION")

    if config.ANOMALY_REFERENCE_MODE != "same_driver_same_gp":
        print(
            "Unsupported ANOMALY_REFERENCE_MODE. "
            "Falling back to same_driver_same_gp with same_driver_same_year fallback."
        )

    tablas_entrada = cargar_tablas_entrada()
    if tablas_entrada is None:
        return

    puntuaciones_anomalia, resumen_anomalias_vuelta = tablas_entrada
    asegurar_directorios([config.ANOMALY_PLOTS_OUTPUT_DIR])

    vueltas_anomalas = seleccionar_vueltas_anomalas_principales(resumen_anomalias_vuelta)
    if vueltas_anomalas.empty:
        print("Anomaly inspection skipped. No anomalous laps found in anomaly_by_lap.parquet.")
        return

    puntuaciones_vuelta = construir_tabla_puntuacion_vueltas(puntuaciones_anomalia)
    pares_inspeccion, filas_resumen, vueltas_requeridas = resolver_pares_inspeccion(
        vueltas_anomalas,
        puntuaciones_vuelta,
    )

    if not FINAL_DATASET_FILE.exists():
        print(f"Anomaly inspection skipped. Final dataset not found: {FINAL_DATASET_FILE}")
        return

    dataset_final = cargar_telemetria_requerida(FINAL_DATASET_FILE, vueltas_requeridas)
    columnas_telemetria_faltantes = sorted(REQUIRED_TELEMETRY_COLUMNS - set(dataset_final.columns))
    if columnas_telemetria_faltantes:
        print(f"Anomaly inspection skipped. Missing columns in final dataset: {columnas_telemetria_faltantes}")
        return

    if vueltas_requeridas:
        puntuaciones_anomalia = puntuaciones_anomalia.loc[
            puntuaciones_anomalia["LapUID"].isin(vueltas_requeridas)
        ].copy()

    for vuelta_objetivo, vuelta_referencia, modo_referencia in pares_inspeccion:
        filas_resumen.append(
            inspeccionar_una_vuelta(
                vuelta_objetivo=vuelta_objetivo,
                vuelta_referencia=vuelta_referencia,
                modo_referencia=modo_referencia,
                dataset_final=dataset_final,
                puntuaciones_anomalia=puntuaciones_anomalia,
            )
        )

    tabla_resumen = pd.DataFrame(filas_resumen)
    tabla_resumen.to_csv(INSPECTION_SUMMARY_FILE, index=False)

    graficos_generados = int(tabla_resumen["reference_found"].fillna(False).sum()) if not tabla_resumen.empty else 0
    print(f"Saved anomaly inspection summary: {INSPECTION_SUMMARY_FILE}")
    print(f"Generated visual inspections for {graficos_generados} laps in: {config.ANOMALY_PLOTS_OUTPUT_DIR}")


if __name__ == "__main__":
    ejecutar_inspeccion_anomalias()
