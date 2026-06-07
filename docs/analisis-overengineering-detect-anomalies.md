---
title: "Analisis de sobreingenieria en detect_anomalies.py y consolidacion de modulos"
tags: [arquitectura, refactorizacion, anomalias, plots]
status: draft
created: 2026-05-03
---

## Contexto

Tras revisar la estructura del proyecto `f1-timeseries-tfg`, se identificaron tres areas
de mejora:

1. `laps.py` (23 lineas) era un archivo con una sola funcion que pertenecia logicamente
   a `cleaning.py`. Ya se movio.
2. `detect_anomalies.py` (645 lineas) contiene codigo muerto, duplicado y sobreingenieria.
3. Las funciones de plot estan dispersas entre `evaluate_models.py` e `inspect_anomalies.py`.

Este documento detalla cada caso y propone acciones concretas.

---

## 1. `laps.py` -> `cleaning.py` (HECHO)

### Situacion original

`laps.py` contenia una unica funcion, `es_vuelta_limpia()`, importada exclusivamente
por `extraction.py`. Eran 23 lineas en un archivo independiente.

### Por que era problema

- Archivo minusculo sin entidad propia.
- La funcion es logica de validacion/limpieza, igual que el resto de `cleaning.py`.

### Cambio realizado

El cambio ya esta aplicado. `es_vuelta_limpia` se movio a `cleaning.py`, el import en
`extraction.py:11` se actualizo, `laps.py` se borro, y el README refleja el cambio.
27 tests pasan.

---

## 2. Sobreingenieria en `detect_anomalies.py`

El archivo tiene 645 lineas. La funcionalidad real que necesita (~240 lineas) esta inflada
por cinco problemas principales, ordenados de mayor a menor impacto.

### 2.1 Drift detection (ADWIN/KSWIN/PageHinkley) -- CODIGO MUERTO

**Ubicacion**: `detect_anomalies.py:474-588` (~115 LOC) + dependencia externa `river`.

**Configuracion actual**: `AnomalyConfig.use_adwin: bool = True`.

#### Que hace

Alimenta el stream de `anomaly_score` a detectores de drift online (ADWIN, KSWIN,
PageHinkley de la libreria `river`). Si la distribucion de scores cambia
segun el criterio del detector, dispara un evento que se guarda en `drift_events.json`.

Los eventos contienen: detector, indice en el stream, RowIndex, Year, GP, Driver,
LapUID, SampleInLap, anomaly_score.

#### Por que esta mal

1. **Es conceptualmente circular**. El `anomaly_score` ya mide cuanto se equivoca
   el modelo. Si el score sube, ya lo sabemos: es anomalo. Detectar un "cambio en
   la distribucion de scores" es redundante con la propia puntuacion de anomalias.
   ADWIN sobre anomaly_scores no detecta drift de datos; detecta drift del error,
   que es justo lo que el sistema de anomalias ya senala.

2. **Nadie consume el resultado**. `drift_events.json` se guarda en
   `train_baseline.py:76` pero jamas se lee en ninguna otra parte del sistema.
   Ni el dashboard, ni `inspect_anomalies.py`, ni `evaluate_models.py`. Solo se
   imprime `Eventos de drift: N` en consola. Es codigo sin consumidor.

3. **No tiene sentido en analisis offline**. Los detectores de drift online (ADWIN,
   KSWIN, PageHinkley) estan disenados para streams en tiempo real donde necesitas
   reaccionar en el momento (ej. reentrenar el modelo). En un analisis offline,
   si quieres saber donde estan los errores grandes, un `groupby` por vuelta o piloto
   ya te lo dice. No necesitas un algoritmo incremental que te diga "en el sample
   45321 cambio la distribucion".

4. **ADWIN con delta=0.002 es extremadamente sensible**. Este parametro controla
   la sensibilidad del detector: valores mas bajos detectan cambios mas sutiles.
   Con 0.002 generara decenas o cientos de eventos que nadie revisara. Si de verdad
   interesase ver cambios de distribucion a lo largo del tiempo, bastaria un grafico
   de `anomaly_score` medio por vuelta con una linea de tendencia.

5. **Dependencia externa injustificada**. `river` es una libreria de machine learning
   online con su propio ecosistema. Anade una dependencia con riesgo de
   compatibilidad solo para funcionalidad que no se usa.

#### Accion recomendada

Eliminar:
- Las funciones `construir_detectores_drift`, `detectar_eventos_drift` y
  `actualizar_eventos_drift` (lineas 474-588).
- La constante `DRIFT_EVENTS_FILE`.
- La llamada a `_da._guardar_json(_da.DRIFT_EVENTS_FILE, drift_events)` en
  `train_baseline.py:76`.
- La creacion y actualizacion de detectores dentro de `puntuar_dataset_completo`
  (lineas 605-631).
- Los parametros de config: `use_adwin`, `adwin_delta`, `adwin_clock`, `use_kswin`,
  `kswin_alpha`, `kswin_window_size`, `kswin_stat_size`, `use_pagehinkley`,
  `pagehinkley_min_instances`, `pagehinkley_delta`, `pagehinkley_threshold`
  (lineas 399-410 de `config.py`).
- La dependencia de `river` en `pyproject.toml` / `uv.lock`.

**Ahorro**: ~115 lineas en `detect_anomalies.py`, ~11 lineas en `config.py`,
~3 lineas en `train_baseline.py`, y una dependencia externa menos.

### 2.2 `_ResumenPuntuacionAnomalias` -- AGREGACION INCREMENTAL INNECESARIA

**Ubicacion**: `detect_anomalies.py:155-315` (~160 LOC).

#### Que hace

La clase `_ResumenPuntuacionAnomalias` acumula resumenes por lote a medida que
`puntuar_dataset_completo` procesa el dataset en bloques de 50k filas. Mantiene
acumuladores de:
- Top-N muestras mas anomalas (top_samples).
- Agregados por vuelta (lap_partials).
- Agregados por piloto (driver_partials).
- Agregados por GP (gp_partials).

Cada lote se agrega parcialmente con `_acumular_grupo`. Despues, `guardar_resumenes`
llama a `_combinar_grupos` (lineas 243-289) que re-agrega los parciales consolidando
sumas, maximos, y recalculando medias y tasas.

#### Por que sobra

El proposito declarado es "no cargar `anomaly_scores.parquet` entero en memoria".
Pero el parquet de scores solo necesita ~8 columnas para la agregacion:
`LapUID, Year, GP, Driver, SampleInLap, anomaly_score, is_anomaly, severity`.

Escala maxima realista del proyecto (todos los GP de 2021-2025 a 1 Hz):
- ~20 pilotos por GP
- ~60 vueltas limpias por piloto
- ~90 segundos por vuelta a 1 Hz = 90 muestras
- Total maximo teorico: 24 GP x 20 pilotos x 60 vueltas x 90 muestras x 5 anios ~= 13M filas

Pero el dataset ya esta limitado por muestreo (`config.train.max_rows`). En la practica
el dataset completo no supera 2-3M de filas. Y para la agregacion solo necesitamos
8 columnas de las ~100+ totales.

Estimacion de memoria: 2M filas x 8 columnas x 8 bytes (float64) = **128 MB**.
Cabe perfectamente en RAM incluso en un portatil modesto.

Las 160 lineas de agregacion incremental se sustituyen por un post-procesado simple
tras escribir el parquet:

```python
cols = ["LapUID", "Year", "GP", "Driver", "LapNumber",
        "SampleInLap", "anomaly_score", "is_anomaly", "severity"]
scores = pd.read_parquet(ANOMALY_SCORES_FILE, columns=cols)

# Top-N muestras
top = scores.nlargest(config.anomaly.top_n, "anomaly_score")

# Por vuelta
by_lap = (
    scores.groupby(["LapUID", "Year", "GP", "Driver", "LapNumber"])
    .agg(
        mean_anomaly_score=("anomaly_score", "mean"),
        max_anomaly_score=("anomaly_score", "max"),
        anomaly_count=("is_anomaly", "sum"),
        sample_count=("anomaly_score", "size"),
        anomaly_rate=("is_anomaly", "mean"),
    )
    .reset_index()
)

# Por piloto y GP (mismo patron)
by_driver = scores.groupby(["Driver", "Year"]).agg(...)
by_gp = scores.groupby(["Year", "GP"]).agg(...)
```

#### Accion recomendada

Eliminar la clase `_ResumenPuntuacionAnomalias` completa y hacer la agregacion en
un paso post-hoc con `pd.read_parquet()` + `groupby().agg()`.

**Ahorro**: ~160 lineas.

### 2.3 `_EscritorParquetIncremental` -- DUPLICADO DE `parquet_io`

**Ubicacion**: `detect_anomalies.py:82-153` (~71 LOC).

#### Que hace

Escritura parquet por bloques:
1. Acumula chunks de `pd.DataFrame` en `pending_chunks`.
2. Cuando `pending_rows >= target_rows`, vuelca a archivo temporal via
   `pyarrow.ParquetWriter`.
3. `finalizar()` cierra el writer y renombra el temporal al destino final
   (`temp_file.replace(output_file)`).
4. `descartar()` limpia si hay error.

#### El duplicado

`src/data/parquet_io._EscritorParquetPorBloques` (lineas 17-117) implementa
exactamente el mismo patron:
- Mismo buffer `pending_chunks` + `pending_rows`.
- Mismo metodo `_volcar_pendiente()` -> `pa.Table.from_pandas()` -> writer.
- Mismo patron temp+rename atomico en `finalizar()`.
- Mismo `target_rows` configurable en el constructor.

La unica diferencia menor: `_EscritorParquetPorBloques` tiene una optimizacion
para chunks unitarios (evita `pd.concat` si solo hay un chunk), pero la logica
es identica.

#### Accion recomendada

Eliminar `_EscritorParquetIncremental` de `detect_anomalies.py` y en su lugar
importar y usar `_EscritorParquetPorBloques` de `src.data.parquet_io`.

**Ahorro**: ~71 lineas (la clase) + simplificacion en `puntuar_dataset_completo`. Neto: ~60 lineas.

### 2.4 OHE reimplementado a mano -- DUPLICADO DE `preprocessing.py`

**Ubicacion**: `detect_anomalies.py:344-370` (`construir_entradas_puntuacion`).

#### Que hace

Aplica one-hot encoding a las columnas categoricas del lote de scoring y alinea
con las columnas de entrenamiento:

```python
use_categorical = [col for col in CATEGORICAL_COLUMNS if col in score_features.columns]
for col in use_categorical:
    score_features[col] = score_features[col].astype("string").fillna("Unknown")
score_features = pd.get_dummies(score_features, columns=use_categorical, ...)
score_features = score_features.reindex(columns=reference_columns, fill_value=0)
```

#### Por que es fragil

`src/train/preprocessing.py` ya tiene `codificar_categoricas()` que hace
exactamente esto, pero ademas:
1. Usa un contrato guardado en `feature_columns.json` para garantizar alineacion
   train/test/scoring.
2. Maneja categorias nuevas (las ignora en vez de crear columnas extra).
3. Esta cubierto por tests (`test_preprocessing.py`).

Si `codificar_categoricas` cambia (ej. se migra de OHE a OrdinalEncoder, o cambia
el manejo de nulos), el codigo en `detect_anomalies` queda desincronizado
silenciosamente. La reimplementacion manual es un punto de divergencia.

#### Accion recomendada

Hacer que `construir_entradas_puntuacion` llame a `codificar_categoricas` usando
el contrato cargado desde `feature_columns.json`, igual que `train_baseline.py` lo
guarda en `contrato_file`.

**Ahorro**: ~15 lineas.

### 2.5 Severidad de 3 niveles -- DESCARTADA

> **Revision 2026-05-03**: el analisis original era incorrecto. La severidad
> SI tiene consumidor en el dashboard. Se conserva tal cual.
>
> Evidencia:
> - `src/dashboard/charts.py:80-92`: mapea `severity` a color (`color_by_severity`)
>   y dibuja zonas sombreadas usando `warning_threshold`.
> - `src/dashboard/charts.py:189-220`: dibuja markers diferenciados para
>   `warning` vs `high` con `SEVERITY_COLORS`.
> - `src/dashboard/components.py:96-97`: lee `visual_warning_threshold` para
>   el panel de muestra anomala.
> - `src/dashboard/data.py:47-48`: declara `max_severity` y `top_sample_in_lap`
>   como columnas esperadas en `anomaly_by_lap`.
> - `src/dashboard/copy.py:64-82`: documenta los tres niveles en el glosario.
>
> El argumento del analisis ("nadie consume warning") era falso. Si en el
> futuro se demuestra que algun nivel es ruido, la simplificacion debera
> ir acompanada del cambio en el dashboard, no antes.

**Ubicacion**: `detect_anomalies.py:406-416` + logica de `visual_warning_threshold`.

#### Que hace

Clasifica cada muestra en tres categorias segun el `anomaly_score`:
- `normal`: score <= visual_warning_threshold (p95)
- `warning`: visual_warning_threshold < score <= threshold (p99)
- `high`: score > threshold (p99)

Ademas, `calcular_umbrales` (linea 419) devuelve ambos umbrales, y
`construir_resultados_puntuacion` (linea 373) los aplica a cada lote.

#### Por que sobra

El dashboard actual (`src/dashboard/`) solo consulta `is_anomaly` (booleano derivado
del umbral p99). El nivel `warning` no tiene:
- Representacion visual en el dashboard.
- Impacto en el ranking de vueltas anomalas.
- Uso en `inspect_anomalies.py`.
- Ningun consumidor.

La propia documentacion de config dice: `"no marca anomalia, solo aviso para
dashboard/inspeccion"` pero ese aviso nunca llega a producirse.

#### Accion recomendada

Simplificar a:
```python
is_anomaly = anomaly_score > threshold  # booleano
```
Si en el futuro el dashboard necesita un sistema de severidad visual, reintroducirlo
entonces con un consumidor real. Por ahora, las 3 categorias son complejidad sin
proposito.

**Ahorro**: ~25 lineas.

### Resumen de ahorro estimado

| Bloque | Antes | Despues | Ahorro |
|---|---|---|---|
| Drift detection | 115 | 0 | -115 |
| `_ResumenPuntuacionAnomalias` | 160 | 25 | -135 |
| `_EscritorParquetIncremental` | 71 | 10 | -61 |
| OHE reimplementado | 30 | 15 | -15 |
| Utilidades sueltas (`_a_valor_json`, `_guardar_json`) | 30 | 15 | -15 |
| **Total** | **406** | **65** | **-341** |

El archivo pasaria de **645 a ~305 lineas**. Las ~210 lineas restantes son la funcion
principal de puntuacion, el calculo de umbrales y la orquestacion, que si son
necesarias.

---

## 3. Consolidacion de funciones de plot

Actualmente las funciones matplotlib que generan graficos offline estan en dos archivos:

### `src/train/evaluate_models.py` (~80 lineas de plot)

| Funcion | Linea | Que genera |
|---|---|---|
| `crear_grafico_metricas` | 20 | Barras de MAE/RMSE/R2 por modelo |
| `crear_grafico_dispersion` | 72 | Scatter real vs predicho por modelo |
| `crear_grafico_residuos` | 108 | Histograma de distribucion de residuos |

### `src/train/inspect_anomalies.py` (~200 lineas de plot)

| Funcion | Linea | Que genera |
|---|---|---|
| `guardar_figura_principal` | 662 | Telemetria multicanal con zonas anomalas resaltadas |
| `guardar_figura_delta` | 740 | Comparacion delta entre vuelta anomala y referencia |
| `guardar_figura_trazado` | 954 | Track map (X/Y) coloreado por error |

Estas 6 funciones comparten:
- Biblioteca: `matplotlib` con backend `Agg`
- Proposito: generar graficos offline para inspeccion post-entrenamiento
- Patron: `plt.subplots()` -> dibujar -> `plt.savefig()` -> `plt.close()`

### Propuesta: `src/train/plots.py`

Mover las 6 funciones a un unico modulo `src/train/plots.py`. Los archivos originales
(`evaluate_models.py`, `inspect_anomalies.py`) importarian desde ahi.

**Que NO se mueve**: `src/dashboard/charts.py` usa `plotly` (graficos interactivos
para Streamlit) y cumple un proposito distinto. Permanece donde esta.

**Ventajas**:
- Un solo lugar para toda la logica de visualizacion offline.
- Si cambia el backend (ej. de Agg a otro), se toca un archivo.
- `evaluate_models.py` pasa de 183 a ~100 lineas (solo carga de datos).
- `inspect_anomalies.py` pasa de 1290 a ~1090 lineas (sigue siendo grande, pero
  la parte de plot se extrae).

---

## Orden de prioridad recomendado

| # | Cambio | Esfuerzo | Impacto |
|---|---|---|---|
| 1 | Eliminar drift detection | Bajo | Alto (elimina codigo muerto + dependencia) |
| 2 | Consolidar plots en `plots.py` | Bajo-Medio | Medio (organizacion) |
| 3 | Reutilizar `_EscritorParquetPorBloques` | Medio | Medio (elimina duplicado) |
| 4 | Simplificar `_ResumenPuntuacionAnomalias` | Medio | Alto (elimina 160 LOC) |
| 5 | Reutilizar `codificar_categoricas` | Medio | Bajo (robustez) |
