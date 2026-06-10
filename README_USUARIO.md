# Manual de usuario del proyecto F1 Time Series TFG

Este manual está escrito para una persona que abre el repositorio por primera vez y necesita saber qué hace el proyecto, cómo ejecutarlo, qué artefactos genera y cómo interpretar los resultados.

El proyecto predice la distancia que recorrerá un coche de Fórmula 1 durante el siguiente segundo. Después usa el error de predicción para localizar muestras de telemetría que se separan del comportamiento aprendido por el modelo.

El target del proyecto es:

```text
y_delta_d_1s = Distance(t + 1s) - Distance(t)
```

Si el modelo predice mal esa distancia, el sistema calcula un residual alto. Ese residual no prueba un fallo mecánico ni un incidente. Indica que el modelo encontró una muestra difícil de explicar con lo aprendido en train.

## Índice

1. [Qué necesitas saber antes de tocar el proyecto](#1-qué-necesitas-saber-antes-de-tocar-el-proyecto)
2. [Mapa rápido del repositorio](#2-mapa-rápido-del-repositorio)
3. [Idea general del pipeline](#3-idea-general-del-pipeline)
4. [Instalación y primera comprobación](#4-instalación-y-primera-comprobación)
5. [Configuración del pipeline](#5-configuración-del-pipeline)
6. [Ejecución por escenarios](#6-ejecución-por-escenarios)
7. [Artefactos generados](#7-artefactos-generados)
8. [Cómo leer los resultados](#8-cómo-leer-los-resultados)
9. [Dashboard React](#9-dashboard-react)
10. [Imágenes recomendadas para el documento final](#10-imágenes-recomendadas-para-el-documento-final)
11. [Problemas frecuentes](#11-problemas-frecuentes)
12. [Glosario mínimo](#12-glosario-mínimo)
13. [Guía de revisión para un usuario nuevo](#13-guía-de-revisión-para-un-usuario-nuevo)

## 1. Qué necesitas saber antes de tocar el proyecto

Este repositorio contiene un pipeline offline de machine learning aplicado a telemetría F1. No funciona como una aplicación web con backend vivo. Python genera datasets, modelos, métricas, anomalías y JSONs. El frontend React consume esos JSONs estáticos.

El flujo base es:

```text
FastF1 -> datasets parquet -> features -> modelos -> residuos -> anomalías -> JSONs -> dashboard
```

El proyecto trabaja con estas decisiones fijas:

| Decisión | Valor |
|---|---|
| Frecuencia temporal | 1 Hz |
| Unidad de análisis | muestra temporal dentro de una vuelta |
| Target | `y_delta_d_1s` |
| Alcance actual | vueltas limpias |
| Features obligatorias | TSFEL |
| Split | por vuelta completa, usando `LapUID` |
| Validación | temporal y agrupada por vuelta |
| Artefactos | persistidos en disco |

La regla más importante: no dividas train y test por filas sueltas. Una misma vuelta tiene muestras muy parecidas entre sí. Si repartes muestras de una vuelta entre train y test, el modelo ve durante entrenamiento parte del patrón que luego evalúas.

## 2. Mapa rápido del repositorio

```text
f1-timeseries-tfg/
├── main.py
├── README.md
├── README_USUARIO.md
├── src/
│   ├── config/
│   │   ├── config.py
│   │   └── rosters.py
│   ├── data/
│   │   ├── extraction.py
│   │   ├── build_base_dataset.py
│   │   ├── feature_selection.py
│   │   ├── build_final_dataset.py
│   │   ├── features.py
│   │   ├── cleaning.py
│   │   └── parquet_io.py
│   ├── train/
│   │   ├── train_baseline.py
│   │   ├── data_loading.py
│   │   ├── preprocessing.py
│   │   ├── models.py
│   │   ├── hyperparameter_search.py
│   │   ├── detect_anomalies.py
│   │   ├── explain_model.py
│   │   ├── evaluate_models.py
│   │   └── inspect_anomalies.py
│   └── export/
│       ├── export_react.py
│       └── data.py
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── artifacts/
├── frontend/
│   ├── public/data/
│   └── src/
└── tests/
```

Usa estas rutas como referencia:

| Ruta | Para qué sirve |
|---|---|
| `main.py` | Punto de entrada. Ejecuta las fases activadas en configuración. |
| `src/config/config.py` | Controla fases, rutas, años, modelos, Optuna, anomalías y SHAP. |
| `src/data/` | Extrae datos, limpia vueltas, crea features y construye datasets. |
| `src/train/` | Entrena modelos, evalúa, calcula anomalías, genera SHAP e inspecciona vueltas. |
| `src/export/` | Convierte artefactos Python en JSONs para React. |
| `data/` | Guarda datasets, modelos, métricas, plots y resultados. |
| `frontend/` | Dashboard React y Vite. |
| `tests/` | Tests unitarios del pipeline. |

## 3. Idea general del pipeline

El pipeline tiene fases encadenadas. Cada fase lee artefactos de la fase anterior y escribe su salida en disco.

```mermaid
flowchart TD
    A[1. Extracción FastF1] --> B[2. Dataset base]
    B --> C[3. Selección TSFEL]
    C --> D[4. Dataset final]
    D --> E[5. Entrenamiento]
    E --> F[6. Evaluación]
    E --> G[7. Detección de anomalías]
    G --> H[8. SHAP]
    G --> I[9. Inspección visual]
    H --> J[10. Exportación React]
    I --> J
```

### 3.1 Extracción

`src/data/extraction.py` descarga sesiones con FastF1, filtra vueltas limpias y guarda telemetría a 1 Hz en `data/raw/`.

La limpieza actual conserva vueltas con:

- `IsAccurate == True`
- sin entrada ni salida de pit
- sin vuelta eliminada
- `TrackStatus == "1"`

### 3.2 Dataset base

`src/data/build_base_dataset.py` crea `data/interim/base_dataset.parquet`.

Cada fila representa una muestra temporal dentro de una vuelta. El dataset base incluye:

- identificadores: `Year`, `GP`, `Driver`, `LapNumber`, `LapUID`, `SampleInLap`
- telemetría: `Speed`, `Throttle`, `RPM`, `Brake`, `DRS`, `nGear`, `X`, `Y`, `Distance`
- contexto: compuesto, vida de neumático, stint, equipo, clima
- features físicas: `Acceleration`, `AngleChange`
- rolling features
- target `y_delta_d_1s`

### 3.3 Selección TSFEL

`src/data/feature_selection.py` selecciona features TSFEL. TSFEL extrae características de series temporales, por ejemplo estadísticas de forma, energía o variación de señales.

El proyecto no usa TSFEL como caja negra sin control. La fase aplica:

1. limpieza de columnas problemáticas;
2. mutual information frente a `y_delta_d_1s`;
3. filtro de correlación para reducir redundancia;
4. límite final de features.

La selección queda guardada en:

```text
data/artifacts/feature_selection/selected_tsfel_features.json
data/artifacts/feature_selection/tsfel_feature_ranking.csv
data/artifacts/feature_selection/feature_selection_summary.json
```

### 3.4 Dataset final

`src/data/build_final_dataset.py` añade las TSFEL seleccionadas al dataset base y guarda:

```text
data/processed/final_dataset.parquet
data/artifacts/final_dataset_summary.json
```

Este parquet alimenta entrenamiento, scoring de anomalías, inspección y exportación React.

### 3.5 Entrenamiento

`src/train/train_baseline.py` orquesta el entrenamiento. Sus pasos principales son:

1. lee `data/processed/final_dataset.parquet`;
2. calcula split train/test por `LapUID`;
3. limita filas por vueltas completas si hay límites activos;
4. ejecuta validación cruzada temporal si `config.train.run_cv=True`;
5. ejecuta Optuna si `config.train.run_optuna=True`;
6. entrena modelos finales;
7. guarda métricas, predicciones, modelos y contrato de features.

Modelos incluidos:

- `LinearRegression`
- `DecisionTree`
- `RandomForest`
- `HistGradientBoostingRegressor`
- `XGBoost`
- `LightGBM`

Los modelos baseline mínimos y fáciles de defender son `LinearRegression`, `DecisionTree` y `RandomForest`. Los demás modelos mejoran comparación y rendimiento, pero exigen más explicación.

### 3.6 Anomalías

La anomalía se calcula con el error de predicción:

```text
prediction_error = y_hat - y_true
absolute_error = abs(prediction_error)
anomaly_score = absolute_error
is_anomaly = anomaly_score > threshold
```

El threshold sale del percentil configurado sobre residuos de train:

```python
config.anomaly.threshold_quantile = 0.99
config.anomaly.warning_quantile = 0.95
```

Esto significa:

- `warning` marca muestras llamativas para visualización.
- `high` marca muestras por encima del umbral de anomalía.
- `severity` no es una etiqueta real de incidente.

Una forma defendible de explicarlo:

> El sistema aprende la dinámica esperada de la distancia recorrida en el siguiente segundo. Cuando el error absoluto supera un umbral aprendido en train, marco esa muestra como anómala desde el punto de vista del modelo.

Una forma que no conviene decir:

> El sistema detecta fallos reales del coche.

No hay etiquetas reales de fallos. El proyecto detecta discrepancias estadísticas respecto al modelo.

### 3.7 SHAP

`src/train/explain_model.py` calcula explicabilidad offline. SHAP ayuda a responder qué variables han empujado la predicción del modelo en una muestra o en el conjunto global.

SHAP explica el output del modelo. No demuestra causalidad física.

Artefactos:

```text
data/artifacts/explainability/shap_local.parquet
data/artifacts/explainability/shap_global.parquet
data/artifacts/explainability/shap_summary.json
```

### 3.8 Inspección visual

`src/train/inspect_anomalies.py` selecciona vueltas anómalas, busca vueltas de referencia y genera plots.

La referencia intenta encontrar una vuelta parecida en contexto:

1. mismo piloto, año, GP, stint, compuesto y neumático fresco;
2. misma carrera;
3. mismo circuito en otro año.

La fase guarda imágenes y CSVs en:

```text
data/artifacts/anomaly/plots/
data/artifacts/anomaly/inspected_anomalies_summary.csv
```

## 4. Instalación y primera comprobación

### 4.1 Requisitos

Necesitas:

- Python 3.11 o superior.
- `uv` para gestionar dependencias Python.
- Node.js y npm para el dashboard.
- Espacio en disco para `data/`.

### 4.2 Instalar dependencias Python

Desde la raíz del proyecto:

```bash
uv sync
```

### 4.3 Ejecutar tests

Antes de tocar configuración o fases:

```bash
uv run python -m unittest
```

Si falla un test, revisa el error antes de ejecutar el pipeline. El pipeline puede tardar bastante y no conviene usarlo como primera comprobación.

### 4.4 Formatear Python modificado

Cuando edites Python:

```bash
uv run black <paths>
```

Ejemplo:

```bash
uv run black src/train/preprocessing.py tests/test_preprocessing.py
```

## 5. Configuración del pipeline

La configuración vive en:

```text
src/config/config.py
```

Importante: si ves una referencia antigua a `src/config.py`, trátala como documentación desactualizada. El código actual usa el paquete `src/config/`.

`main.py` no recibe argumentos por CLI. Ejecuta lo que esté activado en `config.pipeline`.

### 5.1 Flags globales actuales

En la configuración actual del repositorio:

```python
pipeline.run_extract_phase = False
pipeline.run_build_base_phase = False
pipeline.run_tsfel_selection_phase = False
pipeline.run_build_final_phase = False
pipeline.run_train_phase = False
pipeline.run_evaluation_phase = False
pipeline.run_anomaly_detection_phase = True
pipeline.run_inspect_anomaly_phase = True
pipeline.run_explainability = True
pipeline.run_react_export = True
pipeline.parallel_workers = 4
```

Con esos flags, `main.py` intenta reutilizar artefactos existentes para:

1. recalcular anomalías desde modelo guardado;
2. recalcular SHAP;
3. inspeccionar anomalías;
4. exportar JSONs para React.

No extrae datos, no reconstruye datasets y no reentrena modelos.

### 5.2 Configuración de extracción

`config.extract` controla años, GPs, pilotos y modo de ejecución.

```python
extract.run_mode = "COMPLETO"
extract.session_type = "R"
extract.clean_track_status = "1"
extract.years = [2021, 2022, 2023, 2024, 2025]
```

Usa `"PRUEBA"` cuando quieras validar una fase con pocos datos:

```python
extract.run_mode = "PRUEBA"
```

Usa `"COMPLETO"` solo cuando quieras regenerar artefactos grandes. Puede consumir bastante tiempo y memoria.

### 5.3 Configuración temporal

`config.signal` fija la granularidad:

```python
signal.sample_rate_hz = 1
signal.target_seconds = 1
signal.rolling_window_seconds = 5
```

No cambies estos valores sin justificarlo en la memoria o en un documento de decisión. Afectan al significado del dataset y del target.

### 5.4 Configuración TSFEL

```python
tsfel.window_seconds = 5
tsfel.step = 1
tsfel.input_columns = ["Speed", "Throttle", "RPM", "Acceleration", "AngleChange"]
tsfel.max_features = 30
tsfel.min_mutual_info = 0.005
tsfel.correlation_threshold = 0.80
```

`step = 1` alinea la extracción TSFEL con la unidad por muestra. A cambio, aumenta coste.

### 5.5 Configuración de entrenamiento

```python
train.target_column = "y_delta_d_1s"
train.test_lap_ratio = 0.20
train.train_max_rows = 500_000
train.test_max_rows = 125_000
train.cv_max_rows = 100_000
train.cv_n_splits = 5
train.run_cv = True
train.run_optuna = True
train.run_anomaly_detection = True
```

Los límites de filas no cortan vueltas por la mitad. El código selecciona vueltas completas hasta acercarse al límite.

### 5.6 Configuración de anomalías

```python
anomaly.score_type = "absolute_prediction_error"
anomaly.threshold_method = "quantile"
anomaly.threshold_quantile = 0.99
anomaly.warning_quantile = 0.95
anomaly.top_n = 100
anomaly.report_min_sample_in_lap = 10
```

`report_min_sample_in_lap = 10` evita que el ranking visual quede dominado por el inicio de vuelta. El primer tramo puede ser menos estable por el borde temporal del target.

## 6. Ejecución por escenarios

### 6.1 Ver el estado básico del proyecto

Ejecuta tests:

```bash
uv run python -m unittest
```

Revisa artefactos existentes:

```bash
find data/artifacts -maxdepth 2 -type f | sort
```

### 6.2 Ejecutar el pipeline con los flags activos

```bash
uv run python main.py
```

Antes de ejecutar, abre `src/config/config.py` y revisa `config.pipeline`. No ejecutes `main.py` a ciegas.

### 6.3 Regenerar solo anomalías, SHAP, inspección y exportación React

Activa:

```python
pipeline.run_extract_phase = False
pipeline.run_build_base_phase = False
pipeline.run_tsfel_selection_phase = False
pipeline.run_build_final_phase = False
pipeline.run_train_phase = False
pipeline.run_evaluation_phase = False
pipeline.run_anomaly_detection_phase = True
pipeline.run_explainability = True
pipeline.run_inspect_anomaly_phase = True
pipeline.run_react_export = True
```

Ejecuta:

```bash
uv run python main.py
```

Usa este escenario cuando ya existan:

```text
data/processed/final_dataset.parquet
data/artifacts/models/*.joblib
data/artifacts/models/feature_columns.json
data/artifacts/train_test_laps.json
```

### 6.4 Entrenar con dataset final existente

Activa:

```python
pipeline.run_extract_phase = False
pipeline.run_build_base_phase = False
pipeline.run_tsfel_selection_phase = False
pipeline.run_build_final_phase = False
pipeline.run_train_phase = True
pipeline.run_evaluation_phase = True
pipeline.run_anomaly_detection_phase = True
pipeline.run_explainability = True
pipeline.run_inspect_anomaly_phase = True
pipeline.run_react_export = True
```

Si necesitas una iteración más barata:

```python
train.run_cv = False
train.run_optuna = False
train.run_anomaly_detection = False
```

Así compruebas entrenamiento básico sin pagar el coste de CV, Optuna y anomalías.

### 6.5 Reconstruir dataset final desde base existente

Activa:

```python
pipeline.run_extract_phase = False
pipeline.run_build_base_phase = False
pipeline.run_tsfel_selection_phase = False
pipeline.run_build_final_phase = True
pipeline.run_train_phase = False
```

Necesitas:

```text
data/interim/base_dataset.parquet
data/artifacts/feature_selection/selected_tsfel_features.json
```

### 6.6 Ejecutar desde cero en modo prueba

Para validar el flujo completo con poco volumen:

```python
extract.run_mode = "PRUEBA"

pipeline.run_extract_phase = True
pipeline.run_build_base_phase = True
pipeline.run_tsfel_selection_phase = True
pipeline.run_build_final_phase = True
pipeline.run_train_phase = True
pipeline.run_evaluation_phase = True
pipeline.run_anomaly_detection_phase = True
pipeline.run_explainability = True
pipeline.run_inspect_anomaly_phase = True
pipeline.run_react_export = True
```

Ejecuta:

```bash
uv run python main.py
```

Haz esto solo cuando quieras comprobar el flujo de extremo a extremo. Aunque sea modo prueba, TSFEL y modelos pueden tardar.

## 7. Artefactos generados

### 7.1 Datos

| Fase | Salida |
|---|---|
| Extracción | `data/raw/*.parquet` |
| Dataset base | `data/interim/base_dataset.parquet` |
| Dataset final | `data/processed/final_dataset.parquet` |

### 7.2 Selección TSFEL

```text
data/artifacts/feature_selection/tsfel_feature_ranking.csv
data/artifacts/feature_selection/selected_tsfel_features.json
data/artifacts/feature_selection/feature_selection_summary.json
```

### 7.3 Entrenamiento

```text
data/artifacts/train_test_laps.json
data/artifacts/cv_results.csv
data/artifacts/optuna_best_params.json
data/artifacts/optuna_trials.csv
data/artifacts/model_results.csv
data/artifacts/model_results.json
data/artifacts/test_predictions.parquet
data/artifacts/models/*.joblib
data/artifacts/models/feature_columns.json
data/artifacts/models/model_metadata.json
```

### 7.4 Evaluación

```text
data/artifacts/evaluation/model_comparison.csv
data/artifacts/evaluation/metrics_barplot.png
data/artifacts/evaluation/real_vs_predicted.png
data/artifacts/evaluation/residuals_histogram.png
```

Imagen existente:

![Comparación de métricas](data/artifacts/evaluation/metrics_barplot.png)

### 7.5 Anomalías

```text
data/artifacts/anomaly/anomaly_scores.parquet
data/artifacts/anomaly/thresholds.json
data/artifacts/anomaly/top_anomalous_samples.parquet
data/artifacts/anomaly/anomaly_by_lap.parquet
data/artifacts/anomaly/anomaly_by_driver.parquet
data/artifacts/anomaly/anomaly_by_gp.parquet
```

### 7.6 Inspección visual

```text
data/artifacts/anomaly/plots/*_comparison.png
data/artifacts/anomaly/plots/*_delta.png
data/artifacts/anomaly/plots/*_track.png
data/artifacts/anomaly/inspected_anomalies_summary.csv
```

Ejemplo de plot existente:

![Comparación de señales de una vuelta anómala](data/artifacts/anomaly/plots/2023_Miami_LEC_lap_40_comparison.png)

![Diferencias frente a vuelta de referencia](data/artifacts/anomaly/plots/2023_Miami_LEC_lap_40_delta.png)

![Mapa de trazado con anomalía](data/artifacts/anomaly/plots/2023_Miami_LEC_lap_40_track.png)

### 7.7 Exportación React

```text
frontend/public/data/global_state.json
frontend/public/data/laps_index.json
frontend/public/data/laps/*.json
```

React no lee parquets. Solo lee estos JSONs.

## 8. Cómo leer los resultados

### 8.1 Métricas de modelos

Empieza por:

```text
data/artifacts/model_results.csv
data/artifacts/model_results.json
data/artifacts/evaluation/model_comparison.csv
```

Métricas habituales:

| Métrica | Lectura |
|---|---|
| MAE | error absoluto medio en metros |
| RMSE | penaliza más errores grandes |
| R2 | proporción de variabilidad explicada por el modelo |

Para seleccionar modelo, el proyecto prioriza RMSE de validación temporal si existe. Si no existe CV, usa RMSE de test como fallback.

### 8.2 Predicciones

`data/artifacts/test_predictions.parquet` guarda predicciones sobre test.

Columnas relevantes:

```text
y_true
y_hat
residual
LapUID
SampleInLap
```

Interpreta `y_hat` como la distancia estimada para el siguiente segundo. Interpreta `residual` como la diferencia entre la realidad y la estimación.

### 8.3 Anomaly scores

`data/artifacts/anomaly/anomaly_scores.parquet` tiene una fila por muestra puntuada.

Columnas útiles:

```text
LapUID
SampleInLap
y_true
y_hat
prediction_error
absolute_error
anomaly_score
threshold
visual_warning_threshold
severity
is_anomaly
```

Lectura práctica:

- `severity = normal`: muestra bajo umbral visual.
- `severity = warning`: muestra alta, pero no necesariamente anomalía final.
- `severity = high`: muestra por encima del threshold de anomalía.

### 8.4 Ranking por vuelta

`data/artifacts/anomaly/anomaly_by_lap.parquet` resume cada vuelta.

Columnas útiles:

```text
LapUID
Year
GP
Driver
LapNumber
max_anomaly_score
mean_anomaly_score
anomaly_count
sample_count
max_severity
top_sample_in_lap
```

Usa esta tabla para responder:

- qué vuelta tiene el pico más alto;
- qué piloto y GP aparecen más;
- si una vuelta tiene un pico aislado o muchos puntos altos;
- en qué segundo aproximado aparece la muestra más anómala.

### 8.5 SHAP local

`shap_local.parquet` explica muestras concretas. Te dice qué features empujaron la predicción del modelo en una muestra top.

No uses SHAP para afirmar causa física. Puedes decir:

> En esta muestra, el modelo apoyó su predicción sobre variables como velocidad, aceleración o una feature TSFEL concreta.

No digas:

> Esta variable causó la anomalía.

## 9. Dashboard React

El dashboard muestra las anomalías exportadas como JSON. No ejecuta Python.

### 9.1 Preparar datos

Ejecuta la fase de exportación desde `main.py`:

```python
pipeline.run_react_export = True
```

Necesitas estos artefactos antes de exportar:

```text
data/processed/final_dataset.parquet
data/artifacts/anomaly/anomaly_scores.parquet
data/artifacts/anomaly/anomaly_by_lap.parquet
```

### 9.2 Instalar dependencias frontend

```bash
cd frontend
npm install
```

### 9.3 Levantar dashboard

```bash
npm run dev
```

Vite imprimirá una URL local, normalmente:

```text
http://localhost:5173/
```

### 9.4 Construir versión estática

```bash
npm run build
```

### 9.5 Qué ver en el dashboard

| Zona | Qué muestra |
|---|---|
| Sidebar | ranking de vueltas anómalas |
| Mapa de circuito | posición de la muestra y color por score |
| TelemetryChart | señales de telemetría, score y referencia |
| DistanceTimelineBar | avance de la vuelta y zonas llamativas |
| SelectedAnomalyPanel | valores de la muestra seleccionada |
| ModelMetricsPanel | comparación de modelos |
| ExplainabilityPanel | SHAP local |
| GlobalExplainabilityPanel | SHAP global |

El dashboard sincroniza hover y click entre mapa, gráficos y barra de distancia.

## 10. Imágenes recomendadas para el documento final

Guarda capturas propias en:

```text
docs/manual_usuario/imagenes/
```

Nombres sugeridos:

```text
docs/manual_usuario/imagenes/01_dashboard_vista_general.png
docs/manual_usuario/imagenes/02_sidebar_ranking_anomalias.png
docs/manual_usuario/imagenes/03_mapa_circuito_anomalia.png
docs/manual_usuario/imagenes/04_graficas_telemetria.png
docs/manual_usuario/imagenes/05_shap_local.png
docs/manual_usuario/imagenes/06_model_metrics.png
docs/manual_usuario/imagenes/07_estructura_data_artifacts.png
docs/manual_usuario/imagenes/08_config_flags_pipeline.png
```

Inserta las imágenes así:

```markdown
![Vista general del dashboard](docs/manual_usuario/imagenes/01_dashboard_vista_general.png)
```

### 10.1 Capturas mínimas para Google Docs

Incluye estas imágenes en la versión final:

| Imagen | Objetivo |
|---|---|
| Vista general del dashboard | Enseñar el resultado final del proyecto. |
| Ranking de vueltas anómalas | Mostrar cómo se selecciona una vuelta. |
| Mapa del circuito | Explicar ubicación espacial de la anomalía. |
| Gráficas de telemetría | Comparar vuelta objetivo contra referencia. |
| SHAP local | Explicar qué variables influyeron en una muestra. |
| Métricas de modelos | Defender comparación de modelos. |
| Árbol de `data/artifacts/` | Enseñar trazabilidad. |
| Captura de `src/config/config.py` | Enseñar control por fases. |

### 10.2 Imágenes ya generadas

Puedes reutilizar estas imágenes:

```text
data/artifacts/evaluation/metrics_barplot.png
data/artifacts/evaluation/real_vs_predicted.png
data/artifacts/evaluation/residuals_histogram.png
data/artifacts/anomaly/plots/2023_Miami_LEC_lap_40_comparison.png
data/artifacts/anomaly/plots/2023_Miami_LEC_lap_40_delta.png
data/artifacts/anomaly/plots/2023_Miami_LEC_lap_40_track.png
```

Si una imagen no aparece en Google Docs al importar Markdown, arrástrala desde el explorador de archivos. Mantén el nombre de archivo debajo de la imagen para conservar trazabilidad.

## 11. Problemas frecuentes

### 11.1 `main.py` ejecuta fases que no esperabas

Causa probable: flags activos en `src/config/config.py`.

Solución:

1. abre `src/config/config.py`;
2. revisa `config.pipeline`;
3. activa solo la fase que quieres;
4. ejecuta `uv run python main.py`.

### 11.2 Falta `final_dataset.parquet`

Error típico:

```text
data/processed/final_dataset.parquet not found
```

Necesitas construir dataset final:

```python
pipeline.run_build_final_phase = True
```

También necesitas dataset base y selección TSFEL ya creados.

### 11.3 La exportación React no genera vueltas

Comprueba que existan:

```text
data/artifacts/anomaly/anomaly_scores.parquet
data/artifacts/anomaly/anomaly_by_lap.parquet
data/processed/final_dataset.parquet
```

Si faltan anomalías, ejecuta:

```python
pipeline.run_anomaly_detection_phase = True
```

### 11.4 El dashboard muestra estados vacíos

El frontend no inventa datos. Si falta SHAP, métricas o JSONs de vuelta, muestra estados vacíos.

Revisa:

```text
frontend/public/data/global_state.json
frontend/public/data/laps_index.json
frontend/public/data/laps/
```

### 11.5 El pipeline consume mucha memoria

Primero baja alcance:

```python
extract.run_mode = "PRUEBA"
pipeline.parallel_workers = 0
train.train_max_rows = 100_000
train.test_max_rows = 25_000
train.cv_max_rows = 50_000
```

Después ejecuta solo una fase. No actives extracción, build final, entrenamiento, SHAP e inspección a la vez si estás depurando.

### 11.6 FastF1 tarda o falla descargando datos

FastF1 depende de datos externos y caché local. Si la extracción falla, revisa:

- conexión a internet;
- años y GPs configurados;
- si el GP existe para esa temporada;
- caché local en `cache/`.

### 11.7 Un resultado parece demasiado bueno

Revisa leakage:

- split por `LapUID`;
- selección de features;
- columnas que miren al futuro;
- escaladores o codificadores ajustados solo con train;
- duplicados por vuelta.

En este proyecto, el split por vuelta es una defensa metodológica central.

## 12. Glosario mínimo

| Término | Significado en este proyecto |
|---|---|
| `LapUID` | Identificador único de una vuelta. Agrupa todas sus muestras. |
| `SampleInLap` | Índice temporal dentro de la vuelta a 1 Hz. |
| `Distance` | Distancia recorrida dentro de la vuelta. |
| `y_delta_d_1s` | Distancia que el coche recorrerá en el siguiente segundo. |
| TSFEL | Librería que extrae features de series temporales. |
| Rolling feature | Estadística calculada sobre una ventana temporal reciente. |
| Residual | Diferencia entre valor real y predicho. |
| Anomaly score | Error absoluto usado como score de anomalía. |
| Threshold | Umbral que separa muestras normales y anómalas. |
| SHAP | Método para explicar contribuciones de features al output del modelo. |
| Optuna | Librería para búsqueda de hiperparámetros. |
| Parquet | Formato eficiente para datasets tabulares grandes. |

## 13. Guía de revisión para un usuario nuevo

### Primeros 30 minutos

1. Lee el objetivo del proyecto en `README.md`.
2. Abre `src/config/config.py`.
3. Localiza los flags de `config.pipeline`.
4. Abre `main.py` y sigue el orden de ejecución.
5. Mira `data/artifacts/` para comprobar qué resultados ya existen.

### Primera ejecución segura

Ejecuta solo tests:

```bash
uv run python -m unittest
```

Después levanta el dashboard si existen JSONs:

```bash
cd frontend
npm install
npm run dev
```

### Primera modificación razonable

No empieces cambiando modelos o TSFEL. Empieza por una tarea pequeña:

- ajustar un texto del dashboard;
- añadir una comprobación en tests;
- revisar una métrica;
- regenerar solo exportación React;
- documentar un artefacto.

### Preguntas que debes poder responder

1. ¿Por qué el target es `y_delta_d_1s`?
2. ¿Por qué el split se hace por `LapUID`?
3. ¿Qué significa una anomalía en este proyecto?
4. ¿Qué no puede demostrar SHAP?
5. ¿Qué artefactos necesita el dashboard?
6. ¿Qué flags activas para entrenar sin extraer datos?
7. ¿Por qué TSFEL se selecciona antes de construir el dataset final?

Respuestas cortas:

1. El target mide dinámica física a un segundo, alineada con la frecuencia 1 Hz.
2. El split por vuelta evita que muestras vecinas de la misma vuelta contaminen train y test.
3. Una anomalía es una muestra con error absoluto alto respecto al modelo.
4. SHAP explica contribuciones al output del modelo, no causalidad física.
5. El dashboard necesita `global_state.json`, `laps_index.json` y JSONs por vuelta.
6. Activas `run_train_phase=True` y dejas extracción/build en `False`.
7. TSFEL puede generar muchas features; la selección controla coste, redundancia y trazabilidad.

## Cierre operativo

Si solo recuerdas una regla, usa esta: revisa `src/config/config.py` antes de ejecutar `main.py`.

El proyecto se entiende mejor siguiendo los artefactos. Empieza por `final_dataset.parquet`, sigue con `model_results.csv`, después `anomaly_by_lap.parquet` y termina en `frontend/public/data/`.
