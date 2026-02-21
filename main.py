import os
from src.data_pipeline import sesion


def obtener_datos():
    ruta_cache = "/home/sergio/TFG/f1-timeseries-tfg/cache"
    # Aseguramos que la carpeta de destino existe antes de guardar nada
    os.makedirs(
        "/home/sergio/TFG/f1-timeseries-tfg/data/processed/prueba1", exist_ok=True
    )

    for año in [2023, 2024]:
        for gp in ["Silverstone", "Monza", "Barcelona", "Monaco"]:

            print(f"\n{'='*40}")
            print(f"Procesando Gran Premio: {gp} {año}")
            print(f"{'='*40}")

            # 1. Cargamos la sesión UNA SOLA VEZ por carrera (Ahorro masivo de tiempo)
            sesion_f1 = sesion(año, gp, "R", ruta_cache)
            try:
                sesion_f1.cargar_sesion()
                clima = sesion_f1.cargar_clima()
            except Exception as e:
                print(f"Error cargando la sesión general {gp} {año}: {e}")
                continue  # Si falla la carrera entera, saltamos a la siguiente

            # 2. Ahora sí, iteramos sobre los pilotos usando la sesión que ya está en memoria
            for piloto in ["VER", "PER", "LEC", "SAI", "HAM", "RUS", "NOR", "ALO"]:
                print(f" Extrayendo piloto: {piloto}...")

                try:
                    vueltas = sesion_f1.cargar_vueltas(piloto)

                    # Control de seguridad: Si el piloto abandonó en la vuelta 0
                    if len(vueltas) == 0:
                        print(f"     Sin datos de vueltas para {piloto}. Saltando.")
                        continue

                    # Procesamos y guardamos
                    df_model = sesion_f1.procesar_vueltas(vueltas, clima, piloto)

                    ruta_guardado = f"/home/sergio/TFG/f1-timeseries-tfg/data/processed/prueba1/{año}_{gp}_{piloto}.csv"
                    df_model.to_csv(ruta_guardado, index=False)
                    print(f"  Guardado con éxito.")

                except Exception as e:
                    # Si falla un piloto concreto, no se cae todo el programa, solo salta al siguiente
                    print(f"     Error procesando a {piloto}: {e}")


if __name__ == "__main__":
    obtener_datos()
