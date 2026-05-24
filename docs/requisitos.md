# Requisitos del Sistema

Sistema de deteccion de anomalias en telemetria de Formula 1 basado en series temporales.
Predice la distancia recorrida en el siguiente segundo (`y_delta_d_1s`) y detecta desviaciones
significativas respecto al comportamiento esperado.

El sistema se divide en dos subsistemas independientes:
- **Pipeline ML** (Python): extraccion, feature engineering, entrenamiento, deteccion, explicabilidad.
- **Dashboard** (React): visualizacion interactiva de los resultados, sin servidor.

---

## Parte 1: Requisitos Funcionales

### 1.1 Ingesta y preprocesamiento

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RF-01 | Extraer telemetria de carreras F1 desde FastF1 a frecuencia fija de 1 Hz | 1 Hz es la frecuencia maxima fiable de la API; estandariza la serie para features temporales |
| RF-02 | Filtrar exclusivamente vueltas limpias (green flag, sin pit, `IsAccurate=True`) | Las vueltas con incidentes introducen patrones espurios que contaminarien el modelo |
| RF-03 | Incorporar datos meteorologicos (temperatura, humedad, viento, lluvia) por vuelta | Condiciones ambientales explican variaciones legitimas de velocidad |
| RF-04 | Generar identificador unico por vuelta (`LapUID = Year_GP_Driver_lap_N`) | Permite trazabilidad completa y split sin ambiguedad |
| RF-05 | Persistir telemetria extraida a parquet por vuelta, con resumen de extraccion | Facilita re-ejecucion incremental y auditoria |

### 1.2 Feature engineering

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RF-06 | Calcular target `y_delta_d_1s` como diferencia de distancia entre t+1 y t | Captura el comportamiento cinematico del coche en el segundo siguiente |
| RF-07 | Derivar aceleracion (dSpeed/dt) y cambio angular (dAngulo_XY/dt) por vuelta | Senales fisicas de primer orden que contextualizan la dinamica |
| RF-08 | Calcular rolling statistics (media, std, min, max) con ventana de 5 muestras sobre senales continuas | Captura tendencias locales sin perder la resolucion temporal |
| RF-09 | Extraer features TSFEL del dominio estadistico sobre 5 senales de entrada | TSFEL proporciona descriptores de series temporales validados academicamente |
| RF-10 | Seleccionar features TSFEL mediante mutual information + filtro de correlacion (< 0.80), maximo 30 | Evita colinealidad y reduce dimensionalidad sin perder informacion relevante |
| RF-11 | Persistir features seleccionadas como artefacto reutilizable entre ejecuciones | Permite reproducir el mismo espacio de features sin recalcular la seleccion |

### 1.3 Entrenamiento y seleccion de modelos

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RF-12 | Dividir train/test por vueltas completas (nunca partir una vuelta entre splits) | Evita data leakage temporal entre muestras de la misma serie |
| RF-13 | Validar con GroupKFold agrupado por LapUID (5 folds) | Validacion cruzada que respeta la estructura temporal de los datos |
| RF-14 | Entrenar 6 modelos: LinearRegression, DecisionTree, RandomForest, HistGradientBoosting, XGBoost, LightGBM | Cubre desde baselines lineales hasta ensembles de gradiente para comparacion justa |
| RF-15 | Optimizar hiperparametros de modelos tree-based con Optuna (TPE, GroupKFold) | Busqueda bayesiana eficiente que respeta la validacion por grupos |
| RF-16 | Seleccionar mejor modelo por RMSE CV de Optuna > RMSE CV manual > RMSE test (cascada de 3 niveles) | Prioriza estimaciones menos sesgadas; test nunca decide la seleccion |
| RF-17 | Persistir cada modelo entrenado, scaler, contrato de features y metadatos | Permite scoring y explicabilidad sin re-entrenamiento |

### 1.4 Deteccion de anomalias

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RF-18 | Calcular umbral de anomalia como cuantil 0.99 de errores absolutos en train | Calibra el detector exclusivamente con datos no contaminados por test |
| RF-19 | Calcular umbral visual (warning) como cuantil 0.95 en train | Proporciona una franja intermedia que anticipa zonas de riesgo |
| RF-20 | Asignar severidad en 3 niveles: normal, warning, high | Simplifica la interpretacion visual sin perder granularidad del score continuo |
| RF-21 | Puntuar el dataset completo (train + test) con el mejor modelo | El dashboard necesita scores de todas las vueltas para navegacion completa |
| RF-22 | Generar resumenes agregados por vuelta, piloto y GP | Permite rankings y filtros a distintos niveles de agregacion |
| RF-23 | Identificar vuelta de referencia para cada anomala (cascada: stint, GP, driver) | La comparacion con una vuelta normal del mismo contexto hace la anomalia interpretable |

### 1.5 Explicabilidad

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RF-24 | Calcular SHAP global (mean |SHAP|) sobre muestra de train con TreeExplainer | Identifica que features aportan mas al modelo a nivel global |
| RF-25 | Calcular SHAP local para las top N muestras anomalas | Explica POR QUE una muestra concreta es anomala, no solo QUE es anomala |
| RF-26 | Persistir explicaciones como artefactos consumibles por el dashboard | Desacopla el coste de SHAP de la visualizacion |

### 1.6 Exportacion para dashboard

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RF-27 | Generar `global_state.json` con metricas, umbrales, SHAP global y metadatos del pipeline | Archivo unico de contexto para que el dashboard arranque sin multiples fetches |
| RF-28 | Generar `laps_index.json` con el ranking de vueltas anomalas (top N configurable) | Indice ligero para renderizar la sidebar sin cargar telemetria |
| RF-29 | Generar un JSON por vuelta anomala con telemetria, referencia y SHAP local | Carga bajo demanda — el dashboard solo descarga la vuelta activa |
| RF-30 | Redondear floats a 4 decimales en los JSONs exportados | Reduce tamano de archivo sin impacto visual perceptible |

### 1.7 Dashboard interactivo

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RF-31 | Cargar datos desde JSONs estaticos pregenerados, sin servidor backend | Elimina la dependencia de Python en la maquina del evaluador; basta con servir archivos |
| RF-32 | Sidebar con lista de vueltas anomalas, filtrable por GP, con indicador visual de severidad | Permite navegacion rapida al caso de interes |
| RF-33 | Mapa SVG del circuito con coordenadas reales, coloreado por intensidad de anomaly score | Muestra DONDE en el circuito ocurren las anomalias |
| RF-34 | Panel fijo (esquina superior izquierda del mapa) con metricas de la muestra en hover/seleccion: speed, throttle, brake, RPM, anomaly score | Informacion contextual inmediata sin abandonar el mapa |
| RF-35 | Graficos de telemetria multi-canal sincronizados: Speed, Anomaly Score (grandes), Throttle, Brake, RPM (secundarios) | Vision completa del comportamiento del coche en la vuelta |
| RF-36 | Superposicion de telemetria de referencia (linea discontinua) sobre la vuelta anomala | Comparacion visual directa entre comportamiento normal y anomalo |
| RF-37 | Lineas de umbral (high y warning) en el grafico de anomaly score | Contextualizan la magnitud del score respecto a los limites configurados |
| RF-38 | Regiones coloreadas de severidad como fondo en todos los graficos de telemetria | Identificacion visual inmediata de las zonas anomalas en cada senal |
| RF-39 | Barra de distancia con regiones de severidad y navegacion por click | Permite saltar a cualquier punto de la vuelta |
| RF-40 | Panel de metricas del modelo: tabla comparativa de todos los modelos, modelo activo destacado | Transparencia sobre la calidad del pipeline que genero los resultados |
| RF-41 | Panel de explicabilidad local (SHAP): top features de la muestra seleccionada | El usuario entiende QUE features causaron la prediccion anomala |
| RF-42 | Panel de explicabilidad global (SHAP): top 10 features del modelo | Vision de que aprende el modelo en general, complementando la explicacion local |
| RF-43 | Cursor sincronizado entre mapa, graficos y barra de distancia (hover + click) | Interaccion cohesiva — un solo gesto actualiza toda la interfaz |
| RF-44 | Estados vacios informativos cuando faltan artefactos de una fase del pipeline | Nunca un crash; siempre un mensaje que indica que fase ejecutar |

---

## Parte 2: Requisitos No Funcionales

### 2.1 Reproducibilidad

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RNF-01 | Semilla fija (`random_state=42`) en todas las operaciones estocasticas | Cualquier re-ejecucion produce los mismos resultados |
| RNF-02 | Split train/test por LapUID, validacion por GroupKFold | Previene leakage temporal entre muestras de la misma vuelta |
| RNF-03 | Umbral calculado exclusivamente sobre residuales de train | Previene contaminacion con datos de evaluacion |
| RNF-04 | Versionado metodologico (`flow_version`) en artefactos de resumen | Trazabilidad de que pipeline genero cada resultado |

### 2.2 Rendimiento y escalabilidad

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RNF-05 | Escritura incremental a parquet por bloques de 25k filas con promocion atomica | Evita retener datasets completos en memoria y previene ficheros parciales corruptos |
| RNF-06 | Carga lazy con filtros pyarrow por LapUID en entrenamiento, scoring y exportacion | Permite escalar a temporadas completas sin agotar memoria |
| RNF-07 | Limitacion de filas que preserva vueltas completas con representacion proporcional por ano | Permite iterar rapido sin romper la estructura temporal |
| RNF-08 | Paralelismo con spawn context en la extraccion TSFEL del dataset final | Aprovecha multiples cores sin problemas de estado compartido |
| RNF-09 | Carga bajo demanda de telemetria por vuelta en el dashboard | Solo se descarga el JSON de la vuelta activa, no todas al inicio |
| RNF-10 | Memoizacion de componentes React (React.memo) y computos derivados (useMemo) | Evita re-renders innecesarios en interacciones de alta frecuencia (hover) |
| RNF-11 | WebGL (scattergl) para graficos de telemetria con cientos de puntos | Renderizado GPU vs SVG, mejora significativa en fluidez de interaccion |

### 2.3 Mantenibilidad

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RNF-12 | Configuracion centralizada por dataclasses Python, acceso via `config.<scope>.<field>` | Un unico punto de verdad para parametros del pipeline |
| RNF-13 | Pipeline ejecutable en orden fijo de 10 fases, cada una activable por flag | Permite re-ejecutar fases individuales sin dependencias implicitas |
| RNF-14 | Formateo automatico con black; TypeScript estricto en frontend | Elimina debates de estilo y detecta errores de tipo en compilacion |
| RNF-15 | Tests con unittest en Python; build sin errores TypeScript como gate | Red de seguridad minima para regresiones |
| RNF-16 | Separacion completa ML/Frontend: el dashboard nunca ejecuta Python ni accede a parquet | Dos artefactos desplegables independientemente |

### 2.4 Restricciones de diseno

| ID | Requisito | Justificacion |
|----|-----------|---------------|
| RNF-17 | Frecuencia fija 1 Hz para toda la telemetria | Condicion central: las features temporales y TSFEL asumen frecuencia constante |
| RNF-18 | Solo sesiones de carrera ("R") | El TFG se centra en comportamiento bajo condiciones de carrera real |
| RNF-19 | Solo vueltas con green flag, sin pit, con `IsAccurate=True` | Define la poblacion de referencia limpia sobre la que el modelo aprende |
| RNF-20 | TSFEL como unica libreria de features de series temporales | Decision metodologica del TFG: libreria validada y reproducible |
| RNF-21 | Deteccion no supervisada por residuales de prediccion (sin etiquetas de anomalia) | No existen etiquetas de incidente verificadas; la severidad es derivada de cuantiles |
| RNF-22 | SHAP limitado a modelos tree-based (TreeExplainer) | Equilibrio entre fidelidad de explicacion y coste computacional |
| RNF-23 | Sin interfaz CLI; configuracion editada directamente en codigo | Simplicidad apropiada para un prototipo de investigacion |

---

## Parte 3: Requisitos de Informacion

### 3.1 Datos de entrada

| ID | Requisito | Contenido |
|----|-----------|-----------|
| RI-01 | Fuente de datos | FastF1 API con cache habilitado |
| RI-02 | Alcance temporal | Temporadas 2021-2025 (configurable) |
| RI-03 | Canales de telemetria | Speed, RPM, Throttle, Brake, DRS, nGear, X, Y, Distance |
| RI-04 | Datos meteorologicos | AirTemp, Humidity, Pressure, Rainfall, TrackTemp, WindDirection, WindSpeed |
| RI-05 | Metadatos de vuelta | Year, GP, Driver, Team, LapNumber, Stint, Compound, TyreLife, FreshTyre |

### 3.2 Espacio de features

| ID | Requisito | Contenido |
|----|-----------|-----------|
| RI-06 | Target | `y_delta_d_1s` (distancia recorrida en el proximo segundo) |
| RI-07 | Features fisicas derivadas | Acceleration, AngleChange |
| RI-08 | Rolling features | Media, std, min, max (ventana 5s) sobre senales continuas; media movil sobre discretas |
| RI-09 | Features TSFEL | Hasta 30 features del dominio estadistico, seleccionadas por MI + correlacion |
| RI-10 | Categoricas (OHE) | GP, Driver, Team, Compound, FreshTyre |

### 3.3 Artefactos del pipeline ML

| ID | Requisito | Contenido |
|----|-----------|-----------|
| RI-11 | Datasets | raw/*.parquet, interim/base_dataset.parquet, processed/final_dataset.parquet |
| RI-12 | Artefactos de seleccion | selected_tsfel_features.json, tsfel_feature_ranking.csv |
| RI-13 | Artefactos de modelos | *.joblib (modelos + scaler), feature_columns.json, model_metadata.json, train_test_laps.json |
| RI-14 | Artefactos de anomalias | anomaly_scores.parquet, thresholds.json, anomaly_by_lap.parquet, top_anomalous_samples.parquet |
| RI-15 | Artefactos de explicabilidad | shap_global.parquet, shap_local.parquet, shap_summary.json |
| RI-16 | Artefactos de evaluacion | model_results.csv, cv_results.csv, optuna_best_params.json |

### 3.4 Artefactos del dashboard (JSONs estaticos)

| ID | Requisito | Contenido |
|----|-----------|-----------|
| RI-17 | global_state.json | Modelo activo, metricas de todos los modelos, umbrales, SHAP global, KPIs de anomalias, flow_version |
| RI-18 | laps_index.json | Ranking de vueltas anomalas: LapUID, Year, GP, Driver, severidad, scores, conteos |
| RI-19 | laps/lap_<LapUID>.json | Telemetria (posicion, velocidad, scores, severidad), referencia, SHAP local de la muestra top |

### 3.5 Tipos del frontend (TypeScript)

| ID | Requisito | Contenido |
|----|-----------|-----------|
| RI-20 | TelemetrySample | SampleInLap, Distance, X, Y, Speed, Throttle, Brake, RPM, nGear, DRS, anomaly_score, severity, y_true, y_hat, threshold |
| RI-21 | GlobalState | active_model, model_metrics, thresholds, shap_global, model_selection, anomaly_kpis |
| RI-22 | LapIndex | LapUID, Year, GP, Driver, LapNumber, max_anomaly_score, max_severity, anomaly_count |
| RI-23 | LapDetail | metadata, telemetry[], reference_telemetry[], reference_metadata, selected_anomaly (SHAP local) |

---

## Resumen

| Tipo | Cantidad |
|------|----------|
| Requisitos Funcionales (RF) | 44 |
| Requisitos No Funcionales (RNF) | 23 |
| Requisitos de Informacion (RI) | 23 |
| **Total** | **90** |

Reduccion de 149 a 90 requisitos respecto a la version anterior. Se eliminaron duplicidades
(RF-06/RNF-16 del original), detalles de implementacion que no son requisitos (tipos de datos
internos, invocaciones de gc.collect), y se fusionaron entradas que describian el mismo concepto
desde distintos angulos. El documento refleja el estado actual del sistema tras la eliminacion
de prediction_error del frontend y la incorporacion del panel fijo del circuito.
