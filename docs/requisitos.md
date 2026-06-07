# Requisitos del sistema

Sistema de deteccion de anomalias en telemetria de Formula 1 basado en series temporales a 1 Hz. El sistema predice `y_delta_d_1s`, mide el residual de la prediccion y muestra las desviaciones en un dashboard React que consume artefactos JSON pregenerados.

Este documento usa el formato de la memoria tomada como referencia: requisitos de informacion, requisitos funcionales, requisitos no funcionales, reglas de negocio y matrices de trazabilidad.

## Objetivos del proyecto

### Objetivo general

| ID | Objetivo |
|---|---|
| OG-01 | Desarrollar un sistema capaz de analizar datos publicos de Formula 1 y detectar comportamientos anomalos en vueltas de carrera mediante tecnicas de aprendizaje automatico. |

### Objetivos especificos

| ID | Objetivo |
|---|---|
| OE-01 | Obtener datos publicos de Formula 1 mediante FastF1, especialmente telemetria del monoplaza, condiciones climaticas, contexto de carrera e informacion de pilotos. |
| OE-02 | Diseñar un proceso de extraccion, limpieza y transformacion de datos que permita construir un dataset para analisis posterior. |
| OE-03 | Tratar la informacion como series temporales, considerando la evolucion temporal y espacial de las variables seleccionadas. |
| OE-04 | Aplicar ingenieria de caracteristicas para obtener variables que representen mejor el comportamiento de las vueltas. |
| OE-05 | Entrenar y evaluar modelos de aprendizaje automatico capaces de predecir el comportamiento esperado del monoplaza durante el proximo segundo. |
| OE-06 | Detectar comportamientos anomalos a partir de la diferencia entre valores reales y valores predichos por los modelos entrenados. |
| OE-07 | Evitar fugas de informacion durante entrenamiento y evaluacion, manteniendo las vueltas como unidad minima de separacion y respetando la dimension temporal. |
| OE-08 | Comparar vueltas predichas por los modelos y vueltas reales observadas para contextualizar las anomalias detectadas. |
| OE-09 | Incorporar explicabilidad para analizar las variables que influyen en las predicciones del modelo y en las vueltas con anomalias. |
| OE-10 | Desarrollar un dashboard web interactivo para visualizar telemetria, anomalias, metricas, explicabilidad global/local y la posicion de las anomalias en el circuito. |
| OE-11 | Evaluar el sistema mediante metricas de rendimiento, analisis de residuos e inspeccion visual de los resultados. |

## Requisitos de informacion

Los requisitos de informacion recogen los datos que el sistema debe recopilar, generar y conservar para ejecutar el pipeline y defender sus resultados.

### IRQ-001. Telemetria historica de Formula 1

| Campo | Valor |
|---|---|
| **IRQ-001** | **Telemetria historica de Formula 1** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Muy alta. |
| Datos especificos | `Speed`, `RPM`, `Throttle`, `Brake`, `DRS`, `nGear`, `X`, `Y`, `Distance`, `SampleInLap`. |
| Descripcion | El sistema debe recopilar telemetria historica desde FastF1 y remuestrearla a 1 Hz para que cada fila represente una muestra temporal dentro de una vuelta. |

Cuadro RQ.1: IRQ-001. Telemetria historica de Formula 1.

### IRQ-002. Metadatos de vuelta y contexto deportivo

| Campo | Valor |
|---|---|
| **IRQ-002** | **Metadatos de vuelta y contexto deportivo** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Muy alta. |
| Datos especificos | `Year`, `GP`, `Driver`, `Team`, `LapNumber`, `LapUID`, `Stint`, `Compound`, `TyreLife`, `FreshTyre`, `IsAccurate`, `TrackStatus`. |
| Descripcion | El sistema debe conservar los metadatos necesarios para identificar cada vuelta, filtrar vueltas limpias y separar train/test por `LapUID`. |

Cuadro RQ.2: IRQ-002. Metadatos de vuelta y contexto deportivo.

### IRQ-003. Condiciones meteorologicas

| Campo | Valor |
|---|---|
| **IRQ-003** | **Condiciones meteorologicas** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Media. |
| Datos especificos | `AirTemp`, `TrackTemp`, `Humidity`, `Pressure`, `Rainfall`, `WindDirection`, `WindSpeed`. |
| Descripcion | El sistema debe asociar condiciones meteorologicas a las vueltas para contextualizar variaciones legitimas de rendimiento. |

Cuadro RQ.3: IRQ-003. Condiciones meteorologicas.

### IRQ-004. Dataset de entrenamiento

| Campo | Valor |
|---|---|
| **IRQ-004** | **Dataset de entrenamiento** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Muy alta. |
| Datos especificos | Target `y_delta_d_1s`, variables fisicas (`Acceleration`, `AngleChange`), rolling features, features TSFEL seleccionadas y variables categoricas codificables. |
| Descripcion | El sistema debe generar un dataset final persistido que permita entrenar modelos sin repetir la extraccion de datos. |

Cuadro RQ.4: IRQ-004. Dataset de entrenamiento.

### IRQ-005. Resultados de entrenamiento y evaluacion

| Campo | Valor |
|---|---|
| **IRQ-005** | **Resultados de entrenamiento y evaluacion** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Alta. |
| Datos especificos | `model_results.csv`, `cv_results.csv`, `optuna_best_params.json`, `optuna_trials.csv`, `test_predictions.parquet`, `model_metadata.json`. |
| Descripcion | El sistema debe conservar metricas, predicciones, seleccion de modelo e hiperparametros para auditar la decision del modelo activo. |

Cuadro RQ.5: IRQ-005. Resultados de entrenamiento y evaluacion.

### IRQ-006. Resultados de anomalias

| Campo | Valor |
|---|---|
| **IRQ-006** | **Resultados de anomalias** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Muy alta. |
| Datos especificos | `prediction_error`, `anomaly_score`, umbrales q95/q99, severidad, resumen por vuelta, top muestras anomalas y vuelta de referencia. |
| Descripcion | El sistema debe persistir los scores de anomalia y sus resumenes para analizarlos sin recalcular predicciones. |

Cuadro RQ.6: IRQ-006. Resultados de anomalias.

### IRQ-007. Artefactos de explicabilidad y dashboard

| Campo | Valor |
|---|---|
| **IRQ-007** | **Artefactos de explicabilidad y dashboard** |
| Version | v1.0. |
| Rol | Usuario evaluador. |
| Importancia | Alta. |
| Datos especificos | `shap_global.parquet`, `shap_local.parquet`, `shap_summary.json`, `global_state.json`, `laps_index.json`, `laps/lap_<LapUID>.json`. |
| Descripcion | El sistema debe guardar explicaciones SHAP y datos visuales en artefactos que el dashboard React pueda leer. |

Cuadro RQ.7: IRQ-007. Artefactos de explicabilidad y dashboard.

## Requisitos funcionales

Los requisitos funcionales describen las acciones que el sistema debe ejecutar para cumplir los objetivos del TFG.

### RF-001. Extraer telemetria limpia desde FastF1

| Campo | Valor |
|---|---|
| **RF-001** | **Extraer telemetria limpia desde FastF1** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Muy alta. |
| Descripcion | El sistema debe descargar sesiones de carrera, remuestrear la telemetria a 1 Hz, filtrar vueltas limpias y persistir los datos por vuelta en parquet. |

Cuadro RQ.8: RF-001. Extraer telemetria limpia desde FastF1.

### RF-002. Construir el dataset base y final

| Campo | Valor |
|---|---|
| **RF-002** | **Construir el dataset base y final** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Muy alta. |
| Descripcion | El sistema debe calcular `y_delta_d_1s`, variables fisicas, rolling features y el dataset final con las columnas seleccionadas para modelado. |

Cuadro RQ.9: RF-002. Construir el dataset base y final.

### RF-003. Seleccionar caracteristicas TSFEL

| Campo | Valor |
|---|---|
| **RF-003** | **Seleccionar caracteristicas TSFEL** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Alta. |
| Descripcion | El sistema debe extraer features TSFEL del dominio estadistico y seleccionar un subconjunto mediante mutual information y filtro de correlacion calculados solo sobre train. |

Cuadro RQ.10: RF-003. Seleccionar caracteristicas TSFEL.

### RF-004. Dividir y validar por vueltas completas

| Campo | Valor |
|---|---|
| **RF-004** | **Dividir y validar por vueltas completas** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Muy alta. |
| Descripcion | El sistema debe separar train/test y los folds de validacion usando vueltas completas identificadas por `LapUID`, sin mezclar muestras de una misma vuelta entre conjuntos. |

Cuadro RQ.11: RF-004. Dividir y validar por vueltas completas.

### RF-005. Entrenar y comparar modelos de regresion

| Campo | Valor |
|---|---|
| **RF-005** | **Entrenar y comparar modelos de regresion** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Muy alta. |
| Descripcion | El sistema debe entrenar modelos baseline, como Linear Regression, Decision Tree Regressor y Random Forest Regressor, y comparar sus metricas de regresion. |

Cuadro RQ.12: RF-005. Entrenar y comparar modelos de regresion.

### RF-006. Optimizar hiperparametros dentro de train

| Campo | Valor |
|---|---|
| **RF-006** | **Optimizar hiperparametros dentro de train** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Media. |
| Descripcion | El sistema debe ejecutar Optuna sobre modelos configurados para busqueda y evaluar cada trial con folds temporales por `LapUID`, sin usar test para decidir hiperparametros. |

Cuadro RQ.13: RF-006. Optimizar hiperparametros dentro de train.

### RF-007. Detectar anomalias por residual de prediccion

| Campo | Valor |
|---|---|
| **RF-007** | **Detectar anomalias por residual de prediccion** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Muy alta. |
| Descripcion | El sistema debe calcular `prediction_error = y_hat - y_true`, obtener `anomaly_score = abs(prediction_error)`, calibrar umbrales con train y asignar severidad visual. |

Cuadro RQ.14: RF-007. Detectar anomalias por residual de prediccion.

### RF-008. Generar explicabilidad SHAP offline

| Campo | Valor |
|---|---|
| **RF-008** | **Generar explicabilidad SHAP offline** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Alta. |
| Descripcion | El sistema debe calcular importancia SHAP global sobre una muestra de train y SHAP local para las principales muestras anomalas, guardando el resultado como artefactos. |

Cuadro RQ.15: RF-008. Generar explicabilidad SHAP offline.

### RF-009. Exportar datos para el dashboard React

| Campo | Valor |
|---|---|
| **RF-009** | **Exportar datos para el dashboard React** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Alta. |
| Descripcion | El sistema debe generar `global_state.json`, `laps_index.json` y un JSON por vuelta anomala con telemetria, referencia, predicciones, scores y SHAP local. |

Cuadro RQ.16: RF-009. Exportar datos para el dashboard React.

### RF-010. Visualizar y comparar anomalias

| Campo | Valor |
|---|---|
| **RF-010** | **Visualizar y comparar anomalias** |
| Version | v1.0. |
| Rol | Usuario evaluador. |
| Importancia | Alta. |
| Descripcion | El dashboard debe permitir explorar vueltas anomalas, circuito, telemetria, comparacion con referencia, metricas del modelo y explicaciones SHAP sin ejecutar Python en tiempo de visualizacion. |

Cuadro RQ.17: RF-010. Visualizar y comparar anomalias.

## Requisitos no funcionales

Los requisitos no funcionales definen restricciones de calidad, rendimiento y mantenimiento.

### RNF-001. Reproducibilidad

| Campo | Valor |
|---|---|
| **RNF-001** | **Reproducibilidad** |
| Version | v1.0. |
| Rol | Gestor del proyecto. |
| Importancia | Muy alta. |
| Descripcion | El sistema debe usar configuracion centralizada, semilla fija cuando aplique y artefactos persistidos para poder repetir una ejecucion y auditar sus resultados. |

Cuadro RQ.18: RNF-001. Reproducibilidad.

### RNF-002. Rendimiento y uso de memoria

| Campo | Valor |
|---|---|
| **RNF-002** | **Rendimiento y uso de memoria** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Alta. |
| Descripcion | El sistema debe evitar cargas completas innecesarias, escribir por bloques y cargar solo columnas o vueltas necesarias cuando ejecute entrenamiento, scoring, inspeccion o exportacion. |

Cuadro RQ.19: RNF-002. Rendimiento y uso de memoria.

### RNF-003. Mantenibilidad del codigo

| Campo | Valor |
|---|---|
| **RNF-003** | **Mantenibilidad del codigo** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Alta. |
| Descripcion | El codigo debe separar responsabilidades por fase, mantener tests unitarios para logica critica y usar `black` en los ficheros Python modificados. |

Cuadro RQ.20: RNF-003. Mantenibilidad del codigo.

### RNF-004. Trazabilidad de artefactos

| Campo | Valor |
|---|---|
| **RNF-004** | **Trazabilidad de artefactos** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Alta. |
| Descripcion | El sistema debe registrar, para cada artefacto relevante, la fase que lo genero, la configuracion usada y el modelo activo cuando corresponda. |

Cuadro RQ.21: RNF-004. Trazabilidad de artefactos.

### RNF-005. Usabilidad del dashboard

| Campo | Valor |
|---|---|
| **RNF-005** | **Usabilidad del dashboard** |
| Version | v1.0. |
| Rol | Usuario evaluador. |
| Importancia | Media. |
| Descripcion | El dashboard debe mostrar estados vacios cuando falten artefactos y permitir navegar por vueltas, muestras y paneles sin bloquear la exploracion. |

Cuadro RQ.22: RNF-005. Usabilidad del dashboard.

## Reglas de negocio

Las reglas de negocio fijan decisiones metodologicas que no deben cambiar sin justificacion explicita en la memoria.

### RN-001. Frecuencia fija de telemetria

| Campo | Valor |
|---|---|
| **RN-001** | **Frecuencia fija de telemetria** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Muy alta. |
| Descripcion | El pipeline debe remuestrear a 1 Hz toda la telemetria que use. |

Cuadro RQ.23: RN-001. Frecuencia fija de telemetria.

### RN-002. Unidad indivisible de split

| Campo | Valor |
|---|---|
| **RN-002** | **Unidad indivisible de split** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Muy alta. |
| Descripcion | Una vuelta completa, identificada por `LapUID`, no puede aparecer a la vez en train y test ni en train y validacion dentro de un fold. |

Cuadro RQ.24: RN-002. Unidad indivisible de split.

### RN-003. Target principal

| Campo | Valor |
|---|---|
| **RN-003** | **Target principal** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Muy alta. |
| Descripcion | El proyecto usa `y_delta_d_1s` como target; esta variable mide la distancia recorrida en el siguiente segundo. |

Cuadro RQ.25: RN-003. Target principal.

### RN-004. Alcance de vueltas limpias

| Campo | Valor |
|---|---|
| **RN-004** | **Alcance de vueltas limpias** |
| Version | v1.0. |
| Rol | Analista del sistema. |
| Importancia | Alta. |
| Descripcion | El modelo aprende sobre vueltas limpias: `IsAccurate=True`, sin pit y con `TrackStatus` compatible con green flag. |

Cuadro RQ.26: RN-004. Alcance de vueltas limpias.

### RN-005. TSFEL obligatorio

| Campo | Valor |
|---|---|
| **RN-005** | **TSFEL obligatorio** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Alta. |
| Descripcion | El feature engineering debe incluir TSFEL; la configuracion actual usa el dominio estadistico. |

Cuadro RQ.27: RN-005. TSFEL obligatorio.

### RN-006. Separacion entre pipeline y dashboard

| Campo | Valor |
|---|---|
| **RN-006** | **Separacion entre pipeline y dashboard** |
| Version | v1.0. |
| Rol | Desarrollador. |
| Importancia | Media. |
| Descripcion | El dashboard no debe entrenar modelos, recalcular anomalias ni ejecutar SHAP; solo lee artefactos exportados. |

Cuadro RQ.28: RN-006. Separacion entre pipeline y dashboard.

### RN-007. Interpretacion de SHAP

| Campo | Valor |
|---|---|
| **RN-007** | **Interpretacion de SHAP** |
| Version | v1.0. |
| Rol | Usuario evaluador. |
| Importancia | Alta. |
| Descripcion | SHAP explica contribuciones al output del modelo, no causalidad fisica directa ni fallos mecanicos reales. |

Cuadro RQ.29: RN-007. Interpretacion de SHAP.

## Matrices de trazabilidad

### Matriz de requisitos de informacion

| Requisito | OE-01 | OE-02 | OE-03 | OE-04 | OE-05 | OE-06 | OE-07 | OE-08 | OE-09 | OE-10 | OE-11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IRQ-001 | X |  | X |  |  |  |  |  |  |  |  |
| IRQ-002 | X | X |  |  |  |  | X |  |  |  |  |
| IRQ-003 | X |  |  |  |  |  |  |  |  |  |  |
| IRQ-004 |  | X | X | X | X |  |  |  |  |  |  |
| IRQ-005 |  |  |  |  | X |  |  |  |  |  | X |
| IRQ-006 |  |  |  |  |  | X |  | X |  | X | X |
| IRQ-007 |  |  |  |  |  |  |  |  | X | X |  |

Matriz RQ.1: Trazabilidad entre requisitos de informacion y objetivos.

### Matriz de requisitos funcionales

| Requisito | OE-01 | OE-02 | OE-03 | OE-04 | OE-05 | OE-06 | OE-07 | OE-08 | OE-09 | OE-10 | OE-11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-001 | X | X |  |  |  |  |  |  |  |  |  |
| RF-002 |  | X | X | X |  |  |  |  |  |  |  |
| RF-003 |  |  |  | X |  |  |  |  |  |  |  |
| RF-004 |  |  |  |  |  |  | X |  |  |  |  |
| RF-005 |  |  |  |  | X |  |  |  |  |  | X |
| RF-006 |  |  |  |  | X |  | X |  |  |  | X |
| RF-007 |  |  |  |  |  | X |  |  |  |  | X |
| RF-008 |  |  |  |  |  |  |  |  | X |  |  |
| RF-009 |  |  |  |  |  |  |  | X | X | X |  |
| RF-010 |  |  |  |  |  |  |  | X | X | X | X |

Matriz RQ.2: Trazabilidad entre requisitos funcionales y objetivos.

### Matriz de requisitos no funcionales y reglas de negocio

| Requisito | OE-01 | OE-02 | OE-03 | OE-04 | OE-05 | OE-06 | OE-07 | OE-08 | OE-09 | OE-10 | OE-11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNF-001 |  | X |  |  |  |  | X |  |  |  | X |
| RNF-002 |  | X |  |  |  |  |  |  |  | X |  |
| RNF-003 |  | X |  |  | X |  |  |  |  | X | X |
| RNF-004 |  | X |  |  | X | X |  |  | X |  | X |
| RNF-005 |  |  |  |  |  |  |  | X | X | X |  |
| RN-001 |  |  | X | X | X |  |  |  |  |  |  |
| RN-002 |  |  |  |  |  |  | X |  |  |  |  |
| RN-003 |  |  |  |  | X | X |  |  |  |  |  |
| RN-004 |  | X |  |  | X | X |  |  |  |  |  |
| RN-005 |  |  |  | X |  |  |  |  |  |  |  |
| RN-006 |  |  |  |  |  |  |  |  |  | X |  |
| RN-007 |  |  |  |  |  |  |  |  | X |  | X |

Matriz RQ.3: Trazabilidad entre requisitos no funcionales, reglas de negocio y objetivos.

## Resumen

| Tipo | Cantidad |
|---|---:|
| Requisitos de informacion (`IRQ`) | 7 |
| Requisitos funcionales (`RF`) | 10 |
| Requisitos no funcionales (`RNF`) | 5 |
| Reglas de negocio (`RN`) | 7 |
| **Total** | **29** |
