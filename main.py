import os
from src.data_pipeline import sesion
import warnings
import concurrent.futures

warnings.filterwarnings("ignore", message="Precision loss occurred in moment calculation.*")

warnings.filterwarnings("ignore", message="Downcasting object dtype arrays.*")

# --- CIRCUITOS ---
circuitos_2023 = [
    "Bahrain", "Saudi Arabia", "Australia", "Azerbaijan", "Miami", 
    "Monaco", "Spain", "Canada", "Austria", "Great Britain", 
    "Hungary", "Belgium", "Netherlands", "Italy", "Singapore", 
    "Japan", "Qatar", "United States", "Mexico", "Brazil", 
    "Las Vegas", "Abu Dhabi"
]

circuitos_2024 = [
    "Bahrain", "Saudi Arabia", "Australia", "Japan", "China", 
    "Miami", "Emilia Romagna", "Monaco", "Canada", "Spain", 
    "Austria", "Great Britain", "Hungary", "Belgium", "Netherlands", 
    "Italy", "Azerbaijan", "Singapore", "United States", "Mexico", 
    "Brazil", "Las Vegas", "Qatar", "Abu Dhabi"
]

# --- PILOTOS ---
# 2023 incluye a De Vries (DEV) y los suplentes
pilotos_2023 = [
    "VER", "PER", "LEC", "SAI", "HAM", "RUS", "ALO", "STR", 
    "NOR", "PIA", "GAS", "OCO", "MAG", "HUL", "BOT", "ZHO", 
    "TSU", "DEV", "RIC", "LAW", "SAR"
]

# 2024 incluye a Colapinto (COL) y Bearman (BEA)
pilotos_2024 = [
    "VER", "PER", "LEC", "SAI", "HAM", "RUS", "ALO", "STR", 
    "NOR", "PIA", "GAS", "OCO", "MAG", "HUL", "BOT", "ZHO", 
    "TSU", "RIC", "SAR", "COL", "BEA", "LAW"
]

def procesar_un_piloto(piloto, sesion_f1, clima, año, gp):
    print(f"  🏎️ Extrayendo piloto: {piloto}...")
    try:
        vueltas = sesion_f1.cargar_vueltas(piloto)
        if len(vueltas) == 0:
            return f"     ⚠️ Sin datos para {piloto}. Saltando."

        df_model = sesion_f1.procesar_vueltas(vueltas, clima, piloto)
        
        ruta_guardado = f"/home/sergio/TFG/f1-timeseries-tfg/data/processed/prueba1/{año}_{gp}_{piloto}.parquet"
        df_model.to_parquet(ruta_guardado, index=False, engine="pyarrow")
        return f"     ✅ {piloto} guardado con éxito."

    except Exception as e:
        return f"     ❌ Error procesando a {piloto}: {e}"

def obtener_datos():
    ruta_cache = "/home/sergio/TFG/f1-timeseries-tfg/cache"
    carpeta_destino = "/home/sergio/TFG/f1-timeseries-tfg/data/processed/prueba1"
    os.makedirs(carpeta_destino, exist_ok=True)

    temporadas = {
        2023: {"circuitos": circuitos_2023, "pilotos": pilotos_2023},
    }

    for año, datos in temporadas.items():
        for gp in datos["circuitos"]:
            
            # --- 1. RADAR DE ARCHIVOS YA CREADOS ---
            # Miramos qué pilotos nos faltan realmente antes de cargar nada
            pilotos_pendientes = []
            for piloto in datos["pilotos"]:
                ruta_guardado = f"{carpeta_destino}/{año}_{gp}_{piloto}.parquet"
                if not os.path.exists(ruta_guardado):
                    pilotos_pendientes.append(piloto)
            
            # Si la lista de pendientes está vacía, nos saltamos la carrera entera
            if len(pilotos_pendientes) == 0:
                print(f"\n⏭️ GP {gp} {año} ya está completo al 100%. Saltando...")
                continue

            print(f"\n{'='*40}")
            print(f"🏁 Procesando Gran Premio: {gp} {año} (Faltan {len(pilotos_pendientes)} pilotos)")
            print(f"{'='*40}")

            # 2. Cargamos la sesión solo si nos falta algún piloto
            sesion_f1 = sesion(año, gp, "R", ruta_cache)
            try:
                sesion_f1.cargar_sesion()
                clima = sesion_f1.cargar_clima()
            except Exception as e:
                print(f"❌ Error cargando la sesión general {gp} {año}: {e}")
                continue  

            # 3. Lanzamos el multiproceso SOLO para los pilotos pendientes
            with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
                futuros = {
                    executor.submit(procesar_un_piloto, piloto, sesion_f1, clima, año, gp): piloto
                    for piloto in pilotos_pendientes
                }

                for futuro in concurrent.futures.as_completed(futuros):
                    print(futuro.result())

if __name__ == "__main__":
    obtener_datos()
