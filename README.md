# F1 Time Series TFG

Proyecto de TFG para predecir dinámica temporal de telemetría de Fórmula 1 usando FastF1 y series temporales a **1 Hz**.

El objetivo principal es predecir:

- **`y_delta_d_1s`**: distancia recorrida en el siguiente segundo.

El diseño del código prioriza:

- simplicidad
- ejecución por fases
- trazabilidad de datos
- facilidad para defender decisiones metodológicas

## Objetivo del TFG

Construir un pipeline reproducible que:

1. extraiga telemetría limpia con FastF1,
2. construya un dataset temporal por muestras dentro de vuelta,
3. incorpore features físicas + rolling + TSFEL,
4. entrene modelos baseline defendibles,
5. compare resultados de forma offline,
6. detecte anomalías puntuales con residual y cambios de régimen con ADWIN,
7. inspeccione visualmente vueltas anómalas frente a una vuelta de referencia.

## Decisiones metodológicas (fijas)

- Frecuencia de trabajo: **1 Hz**.
- Unidad de análisis: **muestra temporal dentro de vuelta**.
- Target: **`y_delta_d_1s`**.
- Fase actual con **vueltas limpias**.
- Uso obligatorio de **TSFEL**.
- Selección de TSFEL con filtros simples:
  - limpieza de columnas problemáticas,
  - correlación,
  - mutual information.
- Modelos baseline prioritarios:
  - Linear Regression,
  - Decision Tree Regressor,
  - Random Forest Regressor.
- Split de entrenamiento/test por **vuelta completa (`LapUID`)**.
- Persistencia de resultados intermedios a disco.

## Estructura del proyecto

```text
f1-timeseries-tfg/
├── main.py
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── data_pipeline.py
│   ├── extract_data.py
│   ├── build_dataset.py
│   ├── build_base_dataset.py
│   ├── build_final_dataset.py
│   ├── feature_selection_tsfel.py
│   ├── train_baseline.py
│   ├── training.py
│   ├── evaluate_models.py
│   ├── detect_anomalies.py
│   └── inspect_anomalies.py
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── artifacts/
│       ├── feature_selection/
│       ├── models/
│       ├── evaluation/
│       └── anomaly/
└── cache/
```

## Flujo completo del pipeline

```mermaid
flowchart TD
    A[Phase 1: extract_data.py] --> B[Phase 2: build_base_dataset]
    B --> C[Phase 3: feature_selection_tsfel.py]
    C --> D[Phase 4: build_final_dataset]
    D --> E[Phase 5: train_baseline.py]
    E --> F[Phase 6: evaluate_models.py]
    F --> G[Phase 7: detect_anomalies.py]
    G --> H[Phase 8: inspect_anomalies.py]
```

## Scripts y qué hace cada uno

- `src/extract_data.py`
  - Carga sesiones FastF1.
  - Filtra vueltas limpias.
  - Extrae telemetría a 1 Hz.
  - Guarda parquet en `data/raw/`.

- `src/build_base_dataset.py`
  - Fase 2 explícita.
  - Construye dataset base (`data/interim/base_dataset.parquet`) con:
    - target `y_delta_d_1s`,
    - features físicas,
    - rolling features.

- `src/build_final_dataset.py`
  - Fase 4 explícita.
  - Construye dataset final (`data/processed/final_dataset.parquet`) añadiendo TSFEL por vuelta.
  - Lee `base_dataset.parquet` por bloques y escribe el resultado final de forma incremental.

- `src/build_dataset.py`
  - Módulo compartido con la lógica de `build_base_dataset` y `build_final_dataset`.
  - Incluye lectura incremental de parquet, escritura por lotes y control explícito de memoria para datasets grandes.

- `src/feature_selection_tsfel.py`
  - Toma muestra controlada de vueltas.
  - Extrae TSFEL estadístico.
  - Limpia columnas constantes/NaN.
  - Filtra correlación alta.
  - Calcula mutual information.
  - Guarda ranking y lista final de features TSFEL.

- `src/train_baseline.py`
  - Lee dataset final sin materializarlo completo en memoria cuando el volumen es grande.
  - Permite entrenar directamente desde el `final_dataset.parquet` ya creado, filtrando años sin rehacer el pipeline.
  - Permite limitar cuántas features TSFEL se usan en entrenamiento a partir del ranking ya guardado.
  - Split por `LapUID`.
  - Reduce tipos numéricos para bajar consumo de RAM.
  - Aplica muestreo opcional en train/test para evitar cierres del entorno en datasets grandes.
  - Entrena baseline models.
  - Guarda métricas, predicciones y modelos.

- `src/evaluate_models.py`
  - Crea tablas y gráficos offline de comparación.

- `src/detect_anomalies.py`
  - Reutiliza un modelo supervisado ya entrenado.
  - Calcula `anomaly_score = abs(y_true - y_hat)`.
  - Define umbral con cuantíl de residuos en train.
  - Marca anomalías puntuales en test.
  - Usa ADWIN para detectar drift/cambios de régimen sobre la serie de scores.
  - Guarda scores, umbrales, eventos de drift y tablas de resumen.

- `src/inspect_anomalies.py`
  - Carga `final_dataset.parquet`, `anomaly_scores.parquet` y `anomaly_by_lap.parquet`.
  - Selecciona las vueltas más anómalas.
  - Busca una vuelta de referencia simple:
    - mismo `Driver` y mismo `GP`,
    - si no existe, mismo `Driver` y mismo `Year`.
  - Alinea ambas por `Distance`.
  - Guarda figuras comparativas offline y un CSV resumen de referencias usadas.

- `main.py`
  - Orquestador simple sin CLI (activa/desactiva fases por flags en `src/config.py`).

## Problemas encontrados y cómo se resolvieron

Durante la construcción de datasets grandes aparecieron varios problemas prácticos de memoria, tiempo de ejecución y robustez de escritura. Estos son los más relevantes y lo que se hizo para mitigarlos.

- **Problema 1: pico de RAM al final de la fase 2**
  - La implementación inicial de `build_base_dataset()` acumulaba todas las vueltas procesadas en memoria y hacía un `pd.concat(...)` global al final.
  - En datasets grandes esto provocaba picos de memoria innecesarios y cierres del entorno.
  - **Solución aplicada**:
    - la fase 2 ahora escribe `base_dataset.parquet` de forma incremental;
    - se usa un escritor de parquet por lotes en `src/build_dataset.py`;
    - el dataset ya no se materializa completo en RAM antes de persistirse.

- **Problema 2: la fase 4 cargaba `base_dataset.parquet` completo**
  - La primera versión de `build_final_dataset()` hacía `pd.read_parquet(...)` completo sobre el dataset base y luego procesaba todo el contenido.
  - Con millones de filas esto añadía una carga de memoria muy alta antes incluso de calcular TSFEL.
  - **Solución aplicada**:
    - la fase 4 ahora lee `base_dataset.parquet` por bloques;
    - se reconstruyen las vueltas una a una desde parquet usando lectura incremental;
    - el cálculo de TSFEL se aplica por vuelta, sin cargar el dataset base entero en memoria.

- **Problema 3: `final_dataset.tmp.parquet` corrupto tras OOM**
  - En una ejecución real, el proceso fue terminado por el kernel por falta de memoria (`Out Of Memory`) antes de cerrar correctamente el fichero temporal de salida.
  - El resultado fue un `final_dataset.tmp.parquet` grande pero inválido, sin footer de parquet.
  - **Solución aplicada**:
    - la escritura se hace mediante fichero temporal + reemplazo atómico al finalizar;
    - si el proceso falla antes del cierre, el fichero temporal no se promociona a `final_dataset.parquet`;
    - se añadió lógica de descarte de temporales incompletos dentro del escritor incremental.

- **Problema 4: demasiados row groups en la salida final**
  - Una versión intermedia escribía el parquet final vuelta a vuelta.
  - Eso generaba decenas de miles de row groups y acababa aumentando mucho el coste interno de `pyarrow`, hasta provocar de nuevo un OOM.
  - **Solución aplicada**:
    - la salida final ahora se acumula en lotes de filas antes de escribir;
    - se redujo drásticamente el número de row groups;
    - se mantuvo el enfoque incremental sin volver al `concat` global en memoria.

- **Problema 5: degradación fuerte de tiempo por estrategia demasiado conservadora**
  - Para blindar memoria se llegó a usar una configuración muy agresiva de `gc.collect()` y batches demasiado pequeños.
  - Eso reducía riesgo, pero penalizaba mucho el tiempo por vuelta en fase 4.
  - **Solución aplicada**:
    - se reequilibraron los tamaños de lectura/escritura de parquet;
    - la liberación forzada de memoria se dejó solo cada cierto número de vueltas;
    - el objetivo actual es mantener un compromiso razonable entre robustez y rendimiento.

- **Problema 6: TSFEL calculaba más de lo necesario**
  - Aunque después se filtraban las columnas seleccionadas, TSFEL seguía calculando inicialmente todas las features estadísticas configuradas.
  - Ese coste era innecesario cuando ya existía `selected_tsfel_features.json`.
  - **Solución aplicada**:
    - antes de extraer TSFEL se filtra la configuración a solo las definiciones realmente necesarias para las features seleccionadas;
    - esto reduce tiempo de cálculo sin cambiar el significado del `final_dataset` cuando ya se trabaja con selección de features.

### Estado actual de la mitigación

- La fase 2 persiste el dataset base sin `concat` global final.
- La fase 4 procesa el base dataset vuelta a vuelta desde parquet.
- La escritura final usa buffering por lotes y fichero temporal seguro.
- Se han reducido los row groups para evitar nuevos OOM por metadata interna de parquet.
- El cálculo de TSFEL usa solo las definiciones seleccionadas cuando existe `selected_tsfel_features.json`.

Estas medidas no convierten el pipeline en "barato" computacionalmente, pero sí lo hacen mucho más estable y defendible para trabajar con volúmenes grandes dentro del TFG.

## Artefactos generados por fase

- Phase 1 (`extract_data.py`)
  - `data/raw/*.parquet`

- Phase 2 (`build_base_dataset`)
  - `data/interim/base_dataset.parquet`

- Phase 3 (`feature_selection_tsfel.py`)
  - `data/artifacts/feature_selection/tsfel_feature_ranking.csv`
  - `data/artifacts/feature_selection/selected_tsfel_features.json`
  - `data/artifacts/feature_selection/feature_selection_summary.json`

- Phase 4 (`build_final_dataset`)
  - `data/processed/final_dataset.parquet`

- Phase 5 (`train_baseline.py`)
  - `data/artifacts/model_results.csv`
  - `data/artifacts/model_results.json`
  - `data/artifacts/test_predictions.parquet`
  - `data/artifacts/train_test_laps.json`
  - `data/artifacts/models/*.joblib`

- Phase 6 (`evaluate_models.py`)
  - `data/artifacts/evaluation/model_comparison.csv`
  - `data/artifacts/evaluation/metrics_barplot.png`
  - `data/artifacts/evaluation/real_vs_predicted.png`
  - `data/artifacts/evaluation/residuals_histogram.png`

- Phase 7 (`detect_anomalies.py`)
  - `data/artifacts/anomaly/anomaly_scores.parquet`
  - `data/artifacts/anomaly/drift_events.json`
  - `data/artifacts/anomaly/thresholds.json`
  - `data/artifacts/anomaly/anomaly_summary.json`
  - `data/artifacts/anomaly/top_anomalous_samples.parquet`
  - `data/artifacts/anomaly/anomaly_by_lap.parquet`
  - `data/artifacts/anomaly/anomaly_by_driver.parquet`
  - `data/artifacts/anomaly/anomaly_by_gp.parquet`

- Phase 8 (`inspect_anomalies.py`)
  - `data/artifacts/anomaly/plots/*_comparison.png`
  - `data/artifacts/anomaly/plots/*_delta.png`
  - `data/artifacts/anomaly/plots/*_track.png` (si existen `X` e `Y`)
  - `data/artifacts/anomaly/inspected_anomalies_summary.csv`

## Definición de anomalía en esta versión

- **Anomalía puntual**: muestra con residual alto del modelo supervisado.
  - `anomaly_score = abs(y_true - y_hat)`
  - `is_anomaly = anomaly_score > threshold`
- **Threshold**: se calcula en **train** con un cuantíl de residuos (por defecto `0.99`).
  - Se calcula en train para evitar leakage y para fijar el criterio de anomalía usando solo el comportamiento que el modelo ha visto como normal durante ajuste.
- Al aplicar ese threshold en **test**, la tasa de anomalías observada puede no coincidir exactamente con el cuantíl configurado.
  - Esto es esperable: train y test no tienen por qué seguir exactamente la misma distribución de residuos, así que un percentil 99 en train no implica exactamente un 1% de anomalías en test.
- **ADWIN**: se usa solo para **drift/cambio de régimen** en la serie de `anomaly_score`.
  - ADWIN **no** se usa como detector puntual de anomalías.
  - Se separan ambos papeles porque el residual responde bien a eventos puntuales muestra a muestra, mientras que ADWIN está pensado para detectar cambios sostenidos en la distribución de la serie.
  - El paquete **River** solo es necesario para detectores de drift (ADWIN/KSWIN/PageHinkley). La detección puntual por residual funciona sin River.
  - Esto permite mantener la fase principal de anomalías simple y ejecutable incluso si no se quiere instalar dependencia extra para drift.

## Configuración simple

Toda la configuración está en **`src/config.py`**.

Parámetros importantes:

- Datos FastF1:
  - `YEARS`, `GPS_BY_YEAR`, `DRIVERS_BY_YEAR`, `SESSION_TYPE`, `RUN_MODE`
- Modo de ejecución manual:
  - `RUN_MODE = "PRUEBA"` o `RUN_MODE = "COMPLETO"`
  - En `PRUEBA`: pocos GPs por año, `USE_SMALL_SAMPLE=True`, `MAX_LAPS_PER_DRIVER` pequeño
  - En `COMPLETO`: todos los GPs/pilotos, `USE_SMALL_SAMPLE=False`, `MAX_LAPS_PER_DRIVER=None`
- Serie temporal:
  - `SAMPLE_RATE_HZ`, `TARGET_SECONDS`, `ROLLING_WINDOW_SECONDS`
- TSFEL:
  - `TSFEL_WINDOW_SECONDS`, `TSFEL_INPUT_COLUMNS`, umbrales de selección
- Entrenamiento:
  - `TEST_LAP_RATIO`, hiperparámetros de árbol y bosque
  - `TRAIN_YEARS`
  - `TRAIN_TSFEL_MAX_FEATURES`
  - `TRAIN_MAX_ROWS`, `TEST_MAX_ROWS`
  - `LINEAR_SCALING_MAX_ROWS`
  - `RANDOM_FOREST_MAX_SAMPLES`, `RANDOM_FOREST_N_JOBS`

Nota:

- Los parámetros nuevos de control de memoria en entrenamiento son opcionales.
- Si no están definidos todavía en `src/config.py`, `src/train_baseline.py` usa valores por defecto internos mediante `getattr(...)`.
- `TRAIN_YEARS` y `TRAIN_TSFEL_MAX_FEATURES` actúan solo en fase de entrenamiento.
- Estos filtros no reconstruyen `raw`, `base_dataset.parquet` ni `final_dataset.parquet`; simplemente limitan qué filas y columnas se leen desde el dataset final ya existente.
- Anomalías:
  - `RUN_ANOMALY_PHASE`
  - `RUN_INSPECT_ANOMALY_PHASE`
  - `ANOMALY_MODEL_NAME`, `ANOMALY_THRESHOLD_QUANTILE`
  - `ANOMALY_USE_ADWIN`, `ADWIN_DELTA`, `ADWIN_CLOCK`
  - `ANOMALY_PLOTS_TOP_LAPS`, `ANOMALY_PLOTS_OUTPUT_DIR`, `ANOMALY_REFERENCE_MODE`
  - `ANOMALY_USE_KSWIN`, `ANOMALY_USE_PAGEHINKLEY`, `ANOMALY_USE_HALFSPACETREES` (opcionales, desactivados)
- Fases del pipeline:
  - `RUN_EXTRACT_PHASE`, `RUN_BUILD_BASE_PHASE`, ...

Ejemplo de configuración manual en `src/config.py`:

```python
YEARS = [2021, 2022, 2023, 2024, 2025]
RUN_MODE = "PRUEBA"  # cambia a "COMPLETO" para dataset completo

FULL_GPS_BY_YEAR = {
    2021: [...],
    2022: [...],
    2023: [...],
    2024: [...],
    2025: [...],
}

TEST_GPS_BY_YEAR = {
    2021: ["Bahrain", "Monaco", "Abu Dhabi"],
    2022: ["Bahrain", "Monaco", "Abu Dhabi"],
    2023: ["Bahrain", "Monaco", "Abu Dhabi"],
    2024: ["Bahrain", "Monaco", "Abu Dhabi"],
    2025: ["Australia", "Monaco", "Abu Dhabi"],
}

FULL_DRIVERS_BY_YEAR = {
    2021: [...],
    2022: [...],
    2023: [...],
    2024: [...],
    2025: [...],
}

if RUN_MODE == "PRUEBA":
    GPS_BY_YEAR = TEST_GPS_BY_YEAR
    DRIVERS_BY_YEAR = FULL_DRIVERS_BY_YEAR
    USE_SMALL_SAMPLE = True
    MAX_LAPS_PER_DRIVER = 6
elif RUN_MODE == "COMPLETO":
    GPS_BY_YEAR = FULL_GPS_BY_YEAR
    DRIVERS_BY_YEAR = FULL_DRIVERS_BY_YEAR
    USE_SMALL_SAMPLE = False
    MAX_LAPS_PER_DRIVER = None
```

`extract_data.py` recorre de forma directa:

1. `for year in YEARS`
2. `gp_list = GPS_BY_YEAR[year]`
3. `driver_list = DRIVERS_BY_YEAR[year]`

## Ejecución paso a paso (recomendado)

Usa el Python del entorno local:

```bash
./.venv/bin/python src/extract_data.py
./.venv/bin/python src/build_base_dataset.py
./.venv/bin/python src/feature_selection_tsfel.py
./.venv/bin/python src/build_final_dataset.py
./.venv/bin/python src/train_baseline.py
./.venv/bin/python src/evaluate_models.py
./.venv/bin/python src/detect_anomalies.py
./.venv/bin/python src/inspect_anomalies.py
```

## Ejecución orquestada (sin CLI)

1. Activa fases en `src/config.py` poniendo `True/False`.
2. Ejecuta:

```bash
./.venv/bin/python main.py
```

## Modo PRUEBA vs modo COMPLETO

En `src/config.py`, cambia solo:

- `RUN_MODE = "PRUEBA"` para validar rápido.
- `RUN_MODE = "COMPLETO"` para ejecutar todo.

Con eso se ajustan automáticamente:

- `GPS_BY_YEAR` (subset de prueba o lista completa)
- `USE_SMALL_SAMPLE`
- `MAX_LAPS_PER_DRIVER`

## Fase 7: ejecución y salida

Flujo simple de `detect_anomalies.py`:

1. Carga `data/processed/final_dataset.parquet`.
2. Carga modelo desde `data/artifacts/models/` (`best` por métricas o nombre fijo).
3. Reutiliza `data/artifacts/train_test_laps.json` (si no existe, crea split por `LapUID`).
4. Predice en train/test y calcula residual absoluto.
5. Obtiene umbral con cuantíl en train.
6. Marca anomalías en test.
7. Ordena temporalmente (`Year`, `GP`, `Driver`, `LapUID`, `SampleInLap`).
8. Ejecuta ADWIN sobre `anomaly_score` para detectar drift.
9. Guarda artefactos y resumen final.

Resumen que imprime al finalizar:

- `total_samples`
- `total_anomalies`
- `anomaly_rate`
- `total_drift_events`

## Cambios recientes en entrenamiento y por qué se hicieron

Se modificó `src/train_baseline.py` para que el entrenamiento sea viable con el dataset completo. El problema detectado era de memoria: al cargar `final_dataset.parquet` entero en pandas, hacer copias para `train/test`, expandir categóricas con `get_dummies` y entrenar `RandomForest` en paralelo, el consumo de RAM podía crecer lo suficiente como para cerrar VS Code o tumbar la sesión.

Cambios aplicados:

- Lectura del split directamente desde parquet en vez de cargar primero todo el dataset.
  - Antes se hacía `pd.read_parquet(FINAL_DATASET_FILE)` sobre todo el archivo y luego se filtraba.
  - Ahora primero se obtiene el split por `LapUID` y después se cargan solo las filas de train o test.
  - Motivo: evita materializar en memoria millones de filas que no hacen falta a la vez.

- Selección de columnas necesarias antes de cargar datos.
  - Se excluyen columnas que entrenamiento no usa (`Time`, `SessionTime`, `Date`) antes de leer el parquet.
  - Motivo: reducir memoria e I/O desde el principio es mejor que cargar y borrar después.

- Reducción explícita de tipos numéricos.
  - Los `float64` se convierten a `float32`, los enteros se downcastean y los booleanos pasan a `int8`.
  - Motivo: en datasets grandes esta reducción baja mucho la RAM sin cambiar la lógica del pipeline.

- Muestreo controlado de `train` y `test`.
  - Se añadieron `TRAIN_MAX_ROWS` y `TEST_MAX_ROWS` para limitar cuántas filas se usan al entrenar cuando el dataset completo es demasiado grande para la máquina local.
  - Motivo: es preferible entrenar con una muestra estable y reproducible a que el proceso muera por memoria.
  - Consecuencia metodológica: el split sigue siendo por `LapUID`, pero el ajuste final del modelo puede hacerse sobre una muestra de ese split si el volumen total no cabe bien en RAM.

- Escalado condicionado por tamaño.
  - `StandardScaler` solo se aplica si el tamaño de train no supera `LINEAR_SCALING_MAX_ROWS`.
  - Motivo: escalar matrices muy grandes añade otra copia importante en memoria y perjudica estabilidad más de lo que aporta en este escenario.

- `get_dummies` con tipos compactos y categorías alineadas.
  - Las columnas categóricas se convierten primero a `Categorical` y después se expanden con `dtype=np.int8`.
  - Motivo: reduce memoria frente al comportamiento por defecto y mantiene la misma estructura de columnas entre train y test.

- `RandomForest` más conservador en recursos.
  - Se añadieron `RANDOM_FOREST_MAX_SAMPLES` y `RANDOM_FOREST_N_JOBS`.
  - Motivo: `n_jobs=-1` y entrenar cada árbol sobre todo el dataset puede disparar uso de CPU y RAM. Limitar paralelismo y muestras hace el entrenamiento más estable en un equipo de desarrollo normal.

- Persistencia más informativa del split.
  - `train_test_laps.json` ahora puede reflejar tanto filas totales del split como filas realmente muestreadas para entrenar.
  - Motivo: deja trazabilidad sobre si el entrenamiento se hizo con todo el split o con una versión reducida.

- Filtro de años directamente sobre el dataset final ya creado.
  - Se añadió `TRAIN_YEARS` para leer solo ciertos años desde `final_dataset.parquet` durante el entrenamiento.
  - Motivo: permite probar configuraciones más viables en una máquina local sin relanzar extracción, construcción del dataset base ni construcción del dataset final.
  - Consecuencia práctica: puedes, por ejemplo, entrenar con `[2021, 2022, 2023]` aunque el parquet final contenga 5 años.

- Recorte de TSFEL solo en entrenamiento usando el ranking guardado.
  - Se añadió `TRAIN_TSFEL_MAX_FEATURES` para conservar solo las top features TSFEL del ranking ya persistido en `data/artifacts/feature_selection/tsfel_feature_ranking.csv`.
  - Motivo: reducir columnas y RAM sin reconstruir el dataset final.
  - Consecuencia práctica: el parquet sigue intacto, pero el modelo entrena con una versión más ligera de sus columnas TSFEL.

Recomendación práctica:

- Si quieres priorizar estabilidad, deja activos los límites de filas.
- Si quieres priorizar usar más datos y tu máquina lo soporta, sube `TRAIN_MAX_ROWS` y `TEST_MAX_ROWS`.
- Si quieres intentar entrenamiento completo, puedes poner ambos a `None`, pero eso vuelve a acercar el proceso al problema original de RAM.
- Si no quieres rehacer el pipeline, la combinación más práctica es ajustar `TRAIN_YEARS` y `TRAIN_TSFEL_MAX_FEATURES`.

Ejemplo de configuración útil para un equipo con 16 GB de RAM:

```python
TRAIN_YEARS = [2021, 2022, 2023]
TRAIN_TSFEL_MAX_FEATURES = 30
TRAIN_MAX_ROWS = 750_000
TEST_MAX_ROWS = 250_000
LINEAR_SCALING_MAX_ROWS = 250_000
RANDOM_FOREST_MAX_SAMPLES = 200_000
RANDOM_FOREST_N_JOBS = 1
```

Este ajuste no modifica el dataset en disco. Solo hace que `src/train_baseline.py` lea un subconjunto más viable del parquet ya existente para poder probar todos los modelos configurados en una máquina local sin rehacer fases previas.

## Fase 8: inspección visual de anomalías

`inspect_anomalies.py` añade una fase offline y simple para interpretar vueltas anómalas sin web, sin CLI y sin tocar el pipeline principal.

Entradas:

- `data/processed/final_dataset.parquet`
- `data/artifacts/anomaly/anomaly_scores.parquet`
- `data/artifacts/anomaly/anomaly_by_lap.parquet`

Lógica de referencia:

- busca primero una vuelta del mismo `Driver` y mismo `GP`,
- excluye la propia vuelta,
- ordena por `mean_anomaly_score` ascendente,
- si no existe, hace fallback a mismo `Driver` y mismo `Year`.

Salidas:

- figura principal por vuelta con `Speed`, `Throttle`, `Brake`, `RPM` y `anomaly_score`,
- figura de diferencias con `speed_delta`, `throttle_delta` y `brake_delta`,
- mapa del circuito coloreado por `anomaly_score` si existen `X` e `Y`,
- tabla `data/artifacts/anomaly/inspected_anomalies_summary.csv` con la referencia usada.

Cómo interpretar una vuelta anómala frente a su referencia:

- si `anomaly_score` sube en una zona concreta del trazado, el residual del modelo crece ahí;
- si además aparece un `speed_delta`, `throttle_delta` o `brake_delta` marcado en la misma distancia, esa zona es defendible como explicación visual de la anomalía;
- la comparación contra una vuelta del mismo piloto y GP reduce el ruido por estilo de conducción y por características del circuito.

## Variables principales del dataset

- Identificación:
  - `Year`, `GP`, `Driver`, `LapNumber`, `LapUID`, `SampleInLap`
- Telemetría base:
  - `Speed`, `Throttle`, `RPM`, `Brake`, `DRS`, `nGear`, `X`, `Y`, `Distance`
- Contexto:
  - `Compound`, `TyreLife`, `FreshTyre`, `Team`, clima
- Features derivadas:
  - `Acceleration`, `AngleChange`, rolling stats, TSFEL seleccionadas
- Target:
  - `y_delta_d_1s`

## Justificación de decisiones técnicas

- Split por `LapUID` evita leakage entre muestras de la misma vuelta.
- Baselines simples permiten comparación defendible antes de modelos avanzados.
- TSFEL se usa en dos fases para controlar coste computacional:
  - discovery en muestra,
  - aplicación final con subset seleccionado.
- Parquet reduce I/O y tamaño frente a CSV.
- Configuración única en `config.py` evita sobreingeniería.

## Limitaciones actuales

- Se asume definición estricta de vuelta limpia (`TrackStatus == "1"`).
- No hay validación temporal avanzada por stint/carrera completa.
- TSFEL puede tardar en datasets grandes.
- No hay tuning extenso de hiperparámetros (fase baseline).
- En esta versión no hay reentrenamiento automático tras drift.
- No hay etiquetas reales de anomalía; el análisis es descriptivo (top muestras/vueltas/piloto/GP).
- La inspección visual depende de que exista una vuelta de referencia razonable para ese piloto.

## Siguientes pasos

1. Añadir validación cruzada por bloques de vueltas.
2. Comparar rendimiento por circuito y piloto.
3. Incorporar features de contexto de tráfico/safety car.
4. Añadir recalibración opcional de threshold en ventana reciente.
5. Activar y comparar detectores opcionales: KSWIN y PageHinkley.
6. Añadir baseline no supervisado opcional con HalfSpaceTrees.
7. Evaluar benchmarks con etiquetas débiles de anomalía.
