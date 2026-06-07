# Conceptos a dominar para defender el TFG

Lista de preguntas que un tribunal puede hacerte sobre el pipeline. No es un libro: cada bloque te dice **qué responder**, **por qué importa** y **dónde mirar en el código** cuando dudes.

---

## 1. Series temporales y muestreo

### 1.1 ¿Por qué muestreas a 1 Hz?
- FastF1 entrega la telemetría con tasa irregular (~3-9 Hz). Para entrenar modelos clásicos necesitas una **rejilla regular**.
- 1 Hz es un compromiso: suficiente para capturar dinámica de aceleración/frenada (que cambia en escala de 1-3 s), pero no tan denso como para arrastrar ruido de sensor.
- Subir a 5 o 10 Hz multiplica filas y RAM sin aportar señal nueva relevante para un horizonte de predicción de 1 s.
- Mira `extraction.py::extraer_telemetria_vuelta` (helper `_construir_regla_remuestreo`).

### 1.2 ¿Cómo se hace el remuestreo?
- FastF1 expone `resample_channels(rule="1000ms")`. Internamente interpola los canales continuos sobre la rejilla de tiempo regular.
- Las posiciones `X` e `Y` se interpolan numéricamente porque pueden venir con NaN tras el resample.
- Los canales discretos (`Brake`, `DRS`, `nGear`) se rellenan sin mirar al futuro: primero se propaga el último valor conocido cuando aplica y después los huecos restantes se llevan a `0`.
- `bfill` no debe usarse en canales discretos de telemetría porque trae información futura dentro de la vuelta.

### 1.3 ¿Qué problema mitiga `merge_asof(direction="backward")` para el clima?
- El clima se reporta a frecuencia distinta de la telemetría. `merge_asof backward` asocia a cada fila la **última muestra meteorológica anterior**.
- Con `direction="forward"` mirarías al futuro (leakage temporal: estás usando información que aún no había llegado al punto de la vuelta).
- Mira `cleaning.py::unir_meteorologia_en_vuelta`.

---

## 2. Definición del problema

### 2.1 ¿Qué predice el modelo? Define `y_delta_d_1s`.
- Distancia (en metros) que recorrerá el coche en el **siguiente segundo**, a partir del estado actual.
- Implementación: `Distance.shift(-rows_ahead) - Distance`, donde `rows_ahead = sample_rate_hz * target_seconds = 1`.
- En la última fila de cada vuelta el target es NaN (no hay "+1s") y se descarta.
- Ver `features.py::anadir_columna_objetivo`.

### 2.2 ¿Por qué un horizonte de 1 segundo y no 0.5 o 5?
- 1 s es **estable**: en F1, en 1 s pasan eventos físicos completos (frenada, apoyo de curva, cambio de marcha). Más corto y predices casi "la velocidad actual"; más largo y entras en una zona donde el contexto tiene que ser mucho mayor.
- Si lo cambias, hay que recalcular ventanas TSFEL y rolling para que sigan siendo coherentes con el horizonte de predicción.

### 2.3 ¿Qué es una "vuelta limpia" y por qué solo usas esas?
- Definición operativa: `IsAccurate=True` + sin `PitInTime`/`PitOutTime` + `Deleted=False` + `TrackStatus="1"` (bandera verde).
- Las vueltas con safety car, bandera roja o pit alteran la dinámica de forma que no es lo que queremos modelar (el modelo aprendería a predecir frenadas anómalas como si fueran parte del ritmo de carrera).
- Ver `laps.py::es_vuelta_limpia`.

---

## 3. Features derivadas

### 3.1 ¿Qué son los rolling features y qué capturan?
- Para cada señal continua (Speed, Throttle, RPM, Acceleration, AngleChange) calculas estadísticos sobre una **ventana móvil** de los últimos N segundos (`window_seconds=5`):
  - `mean` → tendencia reciente.
  - `std` → estabilidad / agitación de la señal.
  - `min`, `max` → extremos del contexto reciente.
- Para canales discretos (`Brake`, `DRS`, `nGear`) solo `mean` (proporción de tiempo accionado).
- Ver `features.py::anadir_variables_ventana_movil`.

### 3.2 ¿Por qué ventana de 5 s y no 3 o 10?
- 5 s cubre típicamente una frenada + entrada en curva en un trazado medio.
- Más corto pierde el contexto de la maniobra; más largo arrastra información de la curva anterior.
- Es un hiperparámetro defendible empíricamente (puedes mostrar sensibilidad si te lo piden).

### 3.3 ¿Qué riesgo de leakage existe con rolling features?
- **Ninguno** si usas `rolling(min_periods=window_size)`: la ventana solo mira al pasado, no al futuro.
- Si invirtieras `shift` o usaras `center=True`, sí habría fuga. **No lo hacemos**.
- Las primeras `window_size - 1` filas de cada vuelta tienen rolling NaN; se rellenan con `ffill` + `0` después.

### 3.4 ¿Qué son `Acceleration` y `AngleChange`?
- `Acceleration = diff(Speed_m_s) * sample_rate_hz` — derivada discreta de la velocidad. Aproxima la aceleración en m/s².
- `AngleChange = |diff(arctan2(dy, dx))|` — variación angular del vector velocidad. Aproxima curvatura local en radianes.
- Son **features físicas baratas** que no necesitan TSFEL y dan al modelo información de aceleración/giro sin cargar ventanas.
- Ver `features.py::anadir_variables_fisicas`.

---

## 4. TSFEL

### 4.1 ¿Qué es TSFEL y qué aporta sobre rolling features?
- TSFEL (*Time Series Feature Extraction Library*) calcula un **catálogo predefinido de features** sobre ventanas de una serie: estadísticos clásicos, de espectro, temporales, energía, autocorrelación, etc.
- En el proyecto usamos solo el dominio `"statistical"` (sin FFT) porque a 1 Hz y ventanas de 5 muestras, el dominio espectral aporta poco y dispara la dimensionalidad.
- Donde rolling te da 4 estadísticos por señal, TSFEL te da decenas (skew, kurtosis, percentiles, ...).

### 4.2 ¿Cómo se aplica TSFEL en este pipeline?
- Para cada vuelta, sobre las columnas `TSFEL_INPUT_COLUMNS = [Speed, Throttle, RPM, Acceleration, AngleChange]`.
- `window_size = sample_rate_hz * window_seconds = 5`. `step = 1`. `overlap = 1 - step/window_size = 0.8`.
- TSFEL emite una fila por cada ventana; **se realinea** con el `lap_data.index` original para que cada muestra temporal lleve sus features TSFEL asociadas.
- Ver `features.py::extraer_variables_tsfel_por_vuelta`.

### 4.3 ¿Por qué no usas TSFEL "en bruto" sino con selección?
- El catálogo statistical de TSFEL produce ~300 columnas. La mayoría son **redundantes** (mean ≈ median ≈ trimmed_mean en señales suaves) o casi constantes en este dataset.
- Pasarle 300 features a un Random Forest no rompe el modelo, pero infla tiempo, memoria y dificulta la interpretabilidad.
- La fase 3 selecciona ~30 features TSFEL útiles antes de la fase 4.

### 4.4 ¿En qué consiste la selección que hago en la fase 3?
1. Calculas TSFEL para una muestra de vueltas (`selection_max_laps=40`) — limita coste computacional.
2. **Filtro por NaN ratio** (`max_nan_ratio=0.20`): descarta features con >20% de NaN.
3. **Filtro de constantes** (`nunique > 1`): descarta features sin varianza informativa.
4. **Mutual Information (MI)** con el target: ranking por capacidad de predecir `y_delta_d_1s` (no asume linealidad).
5. **Recorte de candidatas** (`top MI * 5 = 150`) antes de calcular correlación, para no explotar RAM.
6. **Selección greedy con filtro de correlación** (`correlation_threshold=0.90`): añades features por orden de MI, descartando las que correlacionan >0.90 con alguna ya seleccionada.
7. Resultado: lista persistida en `selected_tsfel_features.json`.
- Ver `feature_selection.py::seleccionar_por_mi_y_correlacion`.

### 4.5 ¿Por qué MI **y** correlación juntas?
- **MI** mide cuánto reduce una feature la incertidumbre sobre el target (no lineal, no paramétrica). Un buen MI implica utilidad predictiva.
- **Correlación** mide redundancia entre features. Dos features con MI alto pero correlacionadas entre sí aportan **lo mismo** al modelo: añadir la segunda no sube performance pero sí ruido.
- Usar solo MI deja entrar redundancia. Usar solo correlación no garantiza utilidad. Combinar es la práctica habitual.

### 4.6 ¿Por qué se calcula la correlación sobre las **top MI*5**, no sobre todas?
- Una matriz de correlación es `O(n²)` en columnas. Con 300 features se calcula bien, pero si crece (otros dominios TSFEL) se hace lento y caro en RAM.
- Limitar a las 150 mejores por MI no cambia el resultado en la práctica (las descartadas tienen MI bajo, no van a entrar en el top 30 final) y baja drásticamente el coste.

---

## 5. Split y validación

### 5.1 ¿Por qué partes train/test por `LapUID` y no por filas?
- Las filas dentro de una vuelta están **fuertemente autocorrelacionadas** (1 s de diferencia entre vecinas). Si haces split aleatorio por filas, el modelo "ve" en train muestras casi idénticas a las de test → métrica artificialmente buena, **leakage**.
- Partiendo por `LapUID` garantizas que ninguna vuelta está partida entre train y test. La unidad estadística natural del problema es la vuelta.
- Ver `train/train_baseline.py` y `train/evaluate_models.py`.

### 5.2 ¿Qué es `LapUID`?
- Identificador único de vuelta: `f"{year}_{gp}_{driver}_lap_{lap_number}"`. Se construye en `utils.construir_identificador_vuelta`.
- Es la "clave primaria" de tu dataset a nivel de vuelta: agrupa todas las muestras 1 Hz de esa vuelta y permite split, agrupación TSFEL, etc.

### 5.3 ¿Qué cross-validation usas?
- Validación cruzada por grupos (`GroupKFold`-style), donde el grupo es `LapUID`. Mismo principio que el split: ningún `LapUID` aparece en train y validation a la vez.
- `cv_n_splits=5` es estándar; bajo coste y resultados estables para este tamaño de dataset.

---

## 6. Modelos

### 6.1 ¿Qué baselines usas y por qué?
- **Linear Regression**: cota inferior, asume relaciones lineales. Si un modelo no lineal no la supera por margen claro, hay un problema (features pobres, dataset trivial, leakage).
- **Decision Tree**: captura no linealidades simples. Útil para entender qué features son las "importantes" en una primera pasada.
- **Random Forest**: ensemble de árboles bagging. Robusto frente a ruido, no requiere escalado, da un buen primer punto de comparación.
- Ver `train/train_baseline.py`.

### 6.2 ¿Qué modelos avanzados pruebas?
- `HistGradientBoostingRegressor` (sklearn), `XGBoost`, `LightGBM`. Boosting basado en árboles, suele ganar a RF en datos tabulares con muchas features.
- Se afinan con Optuna en `train/optimize_hyperparams.py`.

### 6.3 ¿Qué hace Optuna?
- Búsqueda bayesiana de hiperparámetros (TPE = Tree-structured Parzen Estimator por defecto).
- Cada `trial` es un conjunto de hiperparámetros que se evalúa por CV. Optuna decide los próximos `trial` para maximizar (o minimizar) la métrica objetivo, equilibrando explotación y exploración.
- `n_trials=5` por modelo es bajo — útil en local; en producción típicamente subirías a 50-200.
- `timeout_per_model` evita que un modelo lento bloquee el estudio.

### 6.4 ¿Por qué Random Forest no necesita escalado y la regresión lineal sí?
- RF particiona por umbrales sobre cada feature; el orden relativo dentro de la columna es lo único que cuenta. Multiplicar una columna por 1000 no cambia los splits.
- Regresión lineal optimiza coeficientes ponderando la magnitud de cada feature. Si una columna está en miles y otra en décimas, la primera dominará el ajuste si no se escala. En este pipeline las features físicas están en escalas distintas, por eso típicamente **escalarías** para LR.

---

## 7. Detección de anomalías y deriva

### 7.1 ¿Cómo detectas anomalías?
- **Residual absoluto** del modelo: `|y_real - y_pred|`. Filas con error grande son candidatas a anomalía.
- **Umbral por cuantil sobre train** (`threshold_quantile=0.99`): el umbral es el cuantil 0.99 de los residuales en train. Las filas en test con residual > umbral son flagged.
- Ver `train/detect_anomalies.py`.

### 7.2 ¿Por qué calculas el umbral sobre **train** y no sobre todo el dataset?
- Si lo calculas sobre todo el dataset (incluyendo test) introduces **información del futuro** en la regla de decisión: el cuantil dependería de los puntos que estás intentando flagear.
- Sobre train, el umbral es un parámetro fijado **antes** de ver test. Las anomalías detectadas en test son comparables vuelta a vuelta y temporada a temporada.

### 7.3 ¿Qué son ADWIN, KSWIN y PageHinkley?
- Detectores de **concept drift** (cambio en la distribución del flujo de datos):
  - **ADWIN** (*ADaptive WINdowing*): mantiene una ventana adaptativa; corta la ventana cuando detecta cambio significativo en la media.
  - **KSWIN**: usa el test estadístico de Kolmogorov-Smirnov entre dos sub-ventanas para detectar cambios.
  - **PageHinkley**: acumula desviaciones respecto a la media; dispara si la suma cumulativa supera un umbral.
- En el proyecto, ADWIN está activo por defecto. Sirve para detectar **cuándo** las anomalías empiezan a concentrarse (drift de comportamiento), no solo dónde.
- Ver `config.AnomalyConfig` y `train/detect_anomalies.py`.

---

## 8. Reproducibilidad y artefactos

### 8.1 ¿Por qué `random_state=42` en todos lados?
- Reproducibilidad: la misma ejecución produce el mismo split, la misma muestra TSFEL, los mismos hiperparámetros iniciales.
- 42 es convención. Lo importante no es el número, es **fijarlo en una sola constante** (`config.train.random_state`) y reusarla.

### 8.2 ¿Qué es `flow_version` y para qué sirve?
- Una constante en `config.py` (`FLOW_VERSION = "1.0.0"`) que se incrementa cuando cambia algo metodológico (frecuencia, target, ventanas, criterios de limpieza, política de selección).
- Se incluye en cada JSON de resumen. Te permite, mirando un artefacto guardado, saber con qué metodología se generó — incluso si el código ha avanzado desde entonces.

### 8.3 ¿Por qué guardas parquet por bloques en lugar de CSV o un solo `to_parquet`?
- **Parquet** vs CSV: columnar, comprimido, tipado. Lectura selectiva por columnas, ~10× más rápido y ~5× más pequeño en disco.
- **Por bloques** (`pq.ParquetWriter` + `iter_batches`): permite procesar dataset > RAM. Escribes a un fichero **temporal** (`.tmp.parquet`) y al final lo promueves al nombre real con `replace`. Si el proceso falla a mitad, el fichero final no se corrompe.
- Ver `parquet_io.py::_EscritorParquetPorBloques`.

---

## 9. Cuestiones que pueden caer en el tribunal

Lista corta de preguntas frecuentes con respuesta de bolsillo:

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué no una RNN/LSTM? | Modelos clásicos son baseline obligatorio; el target a 1 s es muy local y RF/Boosting con rolling+TSFEL ya captura la dinámica relevante. RNN sería un siguiente paso, no el primero. |
| ¿Por qué no escalas las features? | Los modelos baseline finales (RF, Boosting) son **invariantes a escalado monótono**. Para Linear Regression sí escalarías; en este TFG el LR es solo cota inferior. |
| ¿Por qué descartas vueltas con pit? | Las vueltas con pit-in/pit-out tienen distribución de velocidades y aceleración completamente distinta — es otra tarea (predecir comportamiento en pit), no la nuestra. |
| ¿Por qué `ffill` y no `bfill` para los huecos? | `ffill` propaga **del pasado al presente**, sin leakage. `bfill` traería información del futuro. Solo se usa `bfill` en interpolaciones donde la primera fila es NaN y no hay alternativa. |
| ¿Qué métrica usas? | MAE y RMSE sobre `y_delta_d_1s`. MAE es robusto a outliers, RMSE penaliza más los errores grandes (útil dada la naturaleza de las anomalías). Ver `train/evaluate_models.py`. |
| ¿Por qué `correlation_threshold=0.90` y no 0.80? | 0.80 es muy agresivo; descarta features que en realidad aportan algo distinto. 0.90 deja entrar variantes "casi iguales" que aportan robustez al ensemble. Es defendible empíricamente. |
| ¿Por qué `min_mutual_info=0.0005`? | Umbral mínimo de información mutua para considerar una feature candidata. Por debajo, el rendimiento del filtro greedy se degrada porque entra ruido. Ajustable. |
| ¿Cómo manejas vueltas con muy pocas muestras? | TSFEL devuelve DataFrame vacío si la vuelta tiene < `window_size` muestras. La vuelta no se descarta entera, simplemente sus columnas TSFEL quedan a NaN y se rellenan con la política habitual. |
| ¿Qué pasa con `catastrophic cancellation` en TSFEL? | Es un warning de runtime cuando un cálculo de momento (varianza, skew) pierde precisión por cancelación de operandos. Filtrado activamente en `features.py` porque no afecta al resultado en nuestras escalas. |

---

## 10. Cómo navegar el código mientras estudias

Ruta sugerida si te bloqueas en una pregunta:

1. `main.py` → entra al runner de la fase relevante.
2. `src/config.py` → confirma qué constantes usa esa fase.
3. Runner de la fase (`extraction.py`, `build_base.py`, `feature_selection.py`, `build_final.py`) → orquestación.
4. Módulo de helper específico (`features.py`, `cleaning.py`, `parquet_io.py`, `laps.py`) → lógica concreta.
5. Si la duda es sobre selección/scoring, mira `feature_selection.py`. Si es sobre output guardado, mira `parquet_io.py` y los `*_summary.json` en `data/artifacts/`.

Cuando defiendas: ten claro **qué decisión**, **por qué**, **dónde está implementada** y **qué pasaría si la cambiaras**. Eso es lo que pregunta un tribunal técnico.
