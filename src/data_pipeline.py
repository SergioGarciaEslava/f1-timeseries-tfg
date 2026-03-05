import fastf1
import numpy as np
import pandas as pd
import tsfel

SIGNALS_WEATHER = [
    "Time",
    "AirTemp",
    "Humidity",
    "Pressure",
    "Rainfall",
    "TrackTemp",
    "WindDirection",
    "WindSpeed",
]  # Time solo para merge


SIGNALS_LAP = [
    "Stint",
    "Compound",
    "TyreLife",
    "FreshTyre",
    "Team",
    "Driver",
    "LapNumber",
]  # Estos son los datos de vuelta que queremos añadir a cada fila de telemetría, para que el modelo pueda aprender a relacionar las condiciones de la vuelta con el delta de distancia en 1 segundo

CONT_SIGNALS = ["Speed", "Throttle", "RPM", "Acceleration", "Angle_change"]
DISC_SIGNALS = ["Brake", "DRS", "nGear"]
ALL_SIGNALS = CONT_SIGNALS + DISC_SIGNALS

COLUMNAS_DESCARTADAS = [
    "Time",
    "Date",
    "SessionTime",
    "DriverAhead",
    "DistanceToDriverAhead",
    "Source",
    "Distance",
    "RelativeDistance",
    "Status",
    "X",
    "Y",
    "Z",
]


class sesion:
    def __init__(
        self, año, gp, tipo_sesion, ruta_cache, hz=5, h_sec=1, n_mini=10, k_sec=5
    ):
        self.año = año
        self.gp = gp
        self.tipo_sesion = tipo_sesion
        self.ruta_cache = ruta_cache
        self.hz = hz
        self.h_sec = h_sec
        self.n_mini = n_mini
        self.k_sec = k_sec
        fastf1.Cache.enable_cache(self.ruta_cache)

        self.session = None

    def cargar_sesion(self):
        print(f"Cargando sesión: {self.año} {self.gp} {self.tipo_sesion}")
        self.session = fastf1.get_session(self.año, self.gp, self.tipo_sesion)
        self.session.load()
        print("Sesión cargada exitosamente.")

    def cargar_clima(self):
        return self.session.weather_data

    def cargar_vueltas(self, piloto):
        return self.session.laps.pick_drivers(piloto)

    def cargar_telemetria(self, piloto):
        laps = self.cargar_vueltas(piloto)
        telemetria = laps.get_telemetry()
        return telemetria

    def _add_target_delta_distance(self, tel):
        filas = int(self.hz * self.h_sec)
        tel["y_delta_d_1s"] = (
            tel["Distance"].shift(-filas) - tel["Distance"]
        )  # Con esto lo que hacemos es restar la distancia actual a la distancia que hay dentro de 1 segundo, lo que nos da el delta de distancia en 1 segundo
        return tel

    def _add_minisector(self, tel):
        max_distance = tel["Distance"].max()
        mini_sector_length = max_distance / self.n_mini
        tel["minisector"] = (
            np.floor(tel["Distance"] / mini_sector_length) + 1
        )  # +1 para que el primer minisector sea 1 en lugar de 0
        tel["minisector"] = np.clip(
            tel["minisector"], 1, self.n_mini
        )  # La funcion clip asegura que siempre haya minisectores entre 1 y n_mini
        return tel

    def _añadir_weather_laps(self, tel, laps, weather):

        weather = weather[SIGNALS_WEATHER]

        for col in SIGNALS_LAP:
            tel[col] = laps[col]

        tel = pd.merge_asof(
            tel.sort_values("Time"),
            weather.sort_values("Time"),
            on="Time",
            direction="backward",
        )
        return tel

    def _crear_ventanas_temporales(self, tel):
        tamaño_ventana = int(self.hz * self.k_sec)
        for signal in ALL_SIGNALS:
            if signal in tel.columns:
                ventana = tel[signal].rolling(
                    window=tamaño_ventana, min_periods=tamaño_ventana
                )
                if signal in CONT_SIGNALS:

                    tel[f"{signal}_mean"] = ventana.mean()
                    tel[f"{signal}_std"] = ventana.std()
                    tel[f"{signal}_min"] = ventana.min()
                    tel[f"{signal}_max"] = ventana.max()
                    tel[f"{signal}_last"] = tel[signal]
                if (
                    signal in DISC_SIGNALS and signal != "nGear"
                ):  # nGear es un caso especial porque no es un indicador de estado sino una variable discreta que indica la marcha, por lo que no tiene sentido calcular su media o desviación estándar
                    tel[f"{signal}_mean"] = ventana.mean()
                if signal in ALL_SIGNALS:
                    tel[f"{signal}_last"] = tel[signal]
        return tel

    def _add_physical_features(self, tel):

        velocidad_ms = tel["Speed"] / 3.6
        tiempo = 1 / self.hz
        tel["Acceleration"] = velocidad_ms.diff() / tiempo
        dx = tel["X"].diff()
        dy = tel["Y"].diff()
        angulo = np.arctan2(dy, dx)
        tel["Angle_change"] = angulo.diff().abs()

        tel = tel.ffill().fillna(0)

        return tel

    def _extraer_features_tsfel(self, tel):

        window_size = int(self.hz * self.k_sec)
        step = 1
        solapamiento = 1 - (step / window_size)

        cfg = tsfel.get_features_by_domain("statistical")
        X = tsfel.time_series_features_extractor(
            cfg,
            tel[CONT_SIGNALS],
            fs=self.hz,
            window_size=window_size,
            step=step,
            verbose=0,
            overlap=solapamiento,
        )

        # 1. Creamos la lista correcta de índices
        last_sample_idx = np.arange(
            window_size - 1, window_size - 1 + step * len(X), step
        )
        # 2. Reemplazamos los índices tontos de TSFEL por nuestros índices correctos
        X = X.set_index(last_sample_idx)

        tel = tel.join(X, how="left")

        return tel

    def _limpiar_y_empaquetar_vuelta(self, tel):

        tel = tel.dropna(
            subset=["y_delta_d_1s"]
        )  # El dropna es necesario porque las primeras filas no tendrán valor para y_delta_d_1s, ya que no hay suficientes datos para calcular el delta de distancia en 1 segundo
        tel = tel.ffill().fillna(
            0
        )  # El ffillna es para rellenar los valores faltantes con el último valor válido, y el fillna(0) es para rellenar cualquier valor que siga siendo NaN después del ffillna con 0, lo que puede ocurrir al principio de la serie temporal
        
        if "Rainfall" in tel.columns:
            tel["Rainfall"] = tel["Rainfall"].astype(int)
            
        if "FreshTyre" in tel.columns:
            tel["FreshTyre"] = tel["FreshTyre"].astype(int)
        
        tel = tel[[c for c in tel.columns if c not in COLUMNAS_DESCARTADAS]].copy()

        tel["LapUID"] = tel["Driver"] + tel["LapNumber"].astype(str)

        return tel

    def procesar_vueltas(self, laps, weather, piloto=None) -> pd.DataFrame:
        res = []

        for _, lap in laps.pick_driver(piloto).iterlaps():
            tel_lap = lap.get_telemetry(frequency=self.hz).add_distance()
            tel_lap = self._add_target_delta_distance(tel_lap)
            tel_lap = self._add_minisector(tel_lap)
            tel_lap = self._añadir_weather_laps(tel_lap, lap, weather)
            tel_lap = self._add_physical_features(tel_lap)
            tel_lap = self._extraer_features_tsfel(tel_lap)
            tel_lap = self._limpiar_y_empaquetar_vuelta(tel_lap)
            res.append(tel_lap)

        return pd.concat(res, ignore_index=True)
