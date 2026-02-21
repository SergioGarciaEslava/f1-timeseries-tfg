from src.data_pipeline import sesion

if __name__ == "__main__":

    sesion = sesion(
        año=2023,
        gp="Spain",
        tipo_sesion="Q",
        ruta_cache="/home/sergio/TFG/f1-timeseries-tfg/cache",
    )
    sesion.cargar_sesion()

    laps = sesion.session.laps
    weather = sesion.cargar_clima()

    df = sesion.procesar_vueltas(laps, weather, "VER")
    df.to_csv(
        "/home/sergio/TFG/f1-timeseries-tfg/data/processed/2023_Spain_Q_VER.csv",
        index=False,
    )
    print(df.head())
