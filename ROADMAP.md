# Roadmap Técnico v2 — F1 Time Series & Motorsport AI Lab

Documento de referencia con la auditoría técnica de la versión actual del proyecto (v1, TFG), la hoja de ruta para escalar su valor predictivo y de ingeniería (v2), el laboratorio multi-paradigma de Machine Learning / Deep Learning / Reinforcement Learning, el plan de ejecución por micro-sprints y el posicionamiento profesional en portfolio y roles de motorsport e IA.

---

## 1. Auditoría técnica de la v1 (estado actual y hallazgos clave)

### Fortalezas ya consolidadas en la arquitectura actual

La base de ingeniería del repositorio está muy por encima de un prototipo exploratorio típico sobre datos públicos de Fórmula 1:

- **Pipeline por fases y procesamiento incremental:** lectura y escritura en Parquet por bloques (`src/data/parquet_io.py`) sobre **9.281.477 muestras** y **104.333 vueltas limpias** (temporadas 2021–2025) sin agotar memoria en local.
- **Contrato de inferencia versionado:** `construir_contrato_features` y `reconstruir_matriz_features` ([`src/train/preprocessing.py#L88-L142`](src/train/preprocessing.py#L88-L142)) congelan las columnas y categorías *One-Hot* aprendidas en entrenamiento para garantizar paridad exacta en *scoring* por lotes.
- **Prevención explícita de fuga intra-vuelta:** partición train/test y validación cruzada `GroupKFold` agrupada por vuelta completa (`LapUID`, [`src/train/cross_validation.py`](src/train/cross_validation.py)).
- **Producto desacoplado:** dashboard SPA en React + TypeScript + Plotly WebGL ([`frontend/src/App.tsx`](frontend/src/App.tsx)) con mapa de circuito SVG y cursores sincronizados que consume artefactos JSON estáticos precalculados.
- **Auditoría física del propio TFG:** la verificación cinemática del capítulo 7 de la memoria demostró cuantitativamente que el **2,56%** de las muestras del histórico violan la consistencia física entre velocidad media y distancia recorrida en más de 5 metros.

### Cinco cuellos de botella reales detectados en código y artefactos

Al auditar el código fuente junto con [`frontend/public/data/global_state.json`](frontend/public/data/global_state.json) y los 160 ficheros exportados en `frontend/public/data/laps/`, emergen cinco limitaciones estructurales que explican el techo actual del sistema:

1. **El 95% del top de anomalías exportadas son artefactos del *feed* oficial, incluido el caso Gasly (Portugal 2021, v. 19).**
   - De las 160 vueltas exportadas en `frontend/public/data/laps/`, **136 (85%)** presentan violaciones cinemáticas severas ($|y_{\text{real}} - \bar{v}\cdot 1\,\text{s}| > 12\,\text{m}$) y **16 (10%)** contienen `Throttle = 104`, un valor centinela documentado en [FastF1 Issue #772](https://github.com/theOehrly/Fast-F1) que el *feed* emite cuando el canal cae o queda fuera de sesión activa. Solo 3 picos corresponden a frenadas limpias y 5 a otros eventos.
   - En el caso de Gasly ([`frontend/public/data/laps/lap_2021_Portugal_GAS_lap_19.json`](frontend/public/data/laps/lap_2021_Portugal_GAS_lap_19.json)), entre `SampleInLap=28` y `31` la velocidad desciende exactamente `-38,2 km/h` por segundo y el acelerador sube `+12,3%` por segundo de forma lineal, disparando la alerta simultáneamente en **8 pilotos** (`GAS, LEC, RIC, RUS, SAI, TSU, VER, VET`) en esa misma vuelta —patrón idéntico al de Zandvoort 2023 v. 33 (6 pilotos) o Abu Dhabi 2023 v. 57 (7 pilotos).
   - **Causa raíz:** en [`src/data/extraction.py#L113-L117`](src/data/extraction.py#L113-L117), `lap.get_car_data(...).add_distance()` integra la distancia antes de remuestrear y `resample_channels(rule="1000ms")` interpola linealmente sobre apagones temporales de varios segundos del *feed*.

2. **El modelo memoriza la geometría del circuito mediante `SampleInLap`.**
   - En [`frontend/public/data/global_state.json`](frontend/public/data/global_state.json) (y Tabla 7.8 de la memoria), `SampleInLap` es la **3.ª variable más influyente del modelo** (`mean_abs_shap = 1,4103`, **5,8%** del total), por delante de `Brake` (**4,1%**) y `Acceleration`.
   - Al carecer de geometría futura del circuito (*look-ahead* de la curva que se aproxima), los árboles utilizan `(GP, SampleInLap, Distance, X, Y)` para memorizar dónde frena cada trazado. Cuando entra un piloto nuevo sin historial en train (p. ej. debutantes de 2025 cuyas columnas OHE quedan a cero) o cambia el punto de frenada, el error se amplifica.

3. **Duplicidad silenciosa entre *rolling features* y TSFEL.**
   - En [`src/data/feature_selection.py#L141-L216`](src/data/feature_selection.py#L141-L216), el filtro de redundancia (`correlation_threshold = 0.80`) compara únicamente las variables TSFEL candidatas entre sí, sin contrastarlas contra las ventanas móviles generadas en [`src/data/features.py#L69-L104`](src/data/features.py#L69-L104).
   - Consecuencia directa observable en `global_state.json`: `Throttle_std` (rank 4, 4,7%) y `Throttle_Standard deviation` (rank 6, 3,0%) compiten por la misma señal, mientras que **7 variables TSFEL** (`Acceleration_Max`, `AngleChange_Min`, `Throttle_Max`, `Speed_Max`, `Speed_Min`, `Acceleration_Mean`, `RPM_Max`, ranks 154–160) terminan con `mean_abs_shap = 0.0`, consumiendo casi una cuarta parte del cupo de 30 variables TSFEL.

4. **Orden cronológico alterado dentro de cada temporada en el *split*.**
   - En [`src/data/splitting.py#L13`](src/data/splitting.py#L13), `.sort_values(["Year", "LapUID"])` ordena las carreras del mismo año **alfabéticamente por nombre de GP** (`Abu Dhabi`, `Australia`, `Austria`...) y las vueltas lexicográficamente (`lap_1`, `lap_10`, `lap_2`), en lugar de seguir el orden real del calendario ya definido en [`src/config/rosters.py`](src/config/rosters.py).
   - Como resultado, en el corte temporal 80/20 dentro de 2025, Grandes Premios de final de temporada como Abu Dhabi quedan dentro de entrenamiento mientras citas anteriores caen en evaluación.

5. **Compresión del umbral *in-sample* y heterocedasticidad del error.**
   - En [`src/train/train_baseline.py#L121-L133`](src/train/train_baseline.py#L121-L133) y [`src/train/detect_anomalies.py#L316-L345`](src/train/detect_anomalies.py#L316-L345), los cuantiles `p95` (`1,526 m`) y `p99` (`2,708 m`) se calculan sobre residuos **in-sample** (`x_train`) de un `XGBoost` con `max_depth=12`.
   - Al ser el ajuste en entrenamiento más optimista que en validación/test (CV RMSE `1,264 m` frente a Test RMSE `1,410 m`), el umbral queda artificialmente estrecho y dispara una tasa global de anomalías del **3,34%** (`309.886 / 9.281.477` muestras) marcando el **98,9%** de las vueltas con al menos una muestra anómala. Además, un umbral escalar único penaliza igual un error en recta a 320 km/h que una frenada de 5G discretizada a 1 Hz.

---

## 2. Evolución técnica ×100: señal, objetivos y *Feature Engineering*

El salto de calidad no proviene de añadir más estadísticos tabulares sobre el mismo target a 1 Hz, sino de separar la calidad del dato, redefinir el marco espacial/físico de la señal e incorporar contexto real de carrera.

### 2.1. Señal y capa de *Data Quality* determinista

- **Frecuencia nativa (~3,7–5 Hz) y malla espacial fija:** FastF1 y la [OpenF1 API](https://openf1.org) publican `car_data` y `location` a ~3,7–5 Hz (cada ~200–270 ms). A 1 Hz una frenada fuerte dura apenas 1–2 muestras y pierde su perfil de deceleración. Remuestrear cada vuelta sobre una **malla fija de distancia** (p. ej. cada 10 m, $s \in [0, L]$) alinea curva con curva entre todas las vueltas de un circuito y elimina la dependencia artificial de `SampleInLap`.
- **Validador determinista previo al ML:** separar explícitamente la detección de integridad del *feed* antes de entrenar modelos:
  - Rechazar o enmascarar valores centinela (`Throttle > 100`).
  - Marcar huecos reales en los *timestamps* originales antes de interpolar (`Δt_raw > 0.6 s`).
  - Aislar desviaciones cinemáticas severas entre velocidad integrada y canal `Distance`.
  - Con ello, los modelos de ML dejan de redescubrir apagones del *feed* y se concentran en **anomalías de conducción, degradación, tráfico o comportamiento del coche**.

### 2.2. Fuentes de datos abiertas complementarias

| Fuente | Qué aporta que falta en v1 | Uso recomendado en v2 |
|---|---|---|
| [**FastF1**](https://github.com/theOehrly/Fast-F1) (nativo + `race_control_messages`) | Telemetría ~3,7–5 Hz, mensajes de dirección de carrera (banderas por sector, *track limits*, investigaciones), tiempos por sector. | Base de telemetría de alta resolución y fuente de etiquetas débiles de incidentes. |
| [**OpenF1 API**](https://openf1.org) | `/intervals` (distancia al coche precedente cada ~4 s), `/stints`, `/pit`, `/location`, `/car_data` y `/team_radio` (audio piloto–muro). | Modelar **aire sucio / tren DRS**, estrategia en directo y señales multimodales (transcripción de radio). |
| [**Jolpica-F1**](https://github.com/jolpica/jolpica-f1) | Reemplazo open-source de Ergast (1950–presente): resultados, parrillas, paradas, clasificaciones. | Enriquecimiento histórico de contexto de campeonato, paradas y ritmo relativo. |
| [**FIA**](https://www.fia.com) / [**TracingInsights**](https://tracinginsights.com) | Documentos oficiales de comisarios, sanciones, borrado de vueltas y datasets abiertos curados. | Validación de incidentes reales y evaluación semi-supervisada sin etiquetas manuales. |
| **Telemetría de simulador (60–333 Hz)** | Assetto Corsa / ACC (memoria compartida hasta 333 Hz), EA F1 24/25 UDP (60 Hz), iRacing/rF2: ángulo de volante, recorrido de suspensión, temperaturas de neumático y *slip*. | Extensión opcional de dinámica real de chasis que nunca se publica en el *feed* de TV de la F1. |

### 2.3. Reformulación del target y *Feature Engineering* de motorsport

- **Target residual físico (*Hybrid Physics + ML*):**
  En lugar de predecir $\Delta d$ en bruto (donde $v_t \Delta t$ explica ~99% de la varianza), calcular el baseline cinemático determinista:
  $$\hat{d}_{\text{fis}} = v_t \Delta t + \frac{1}{2} a_t \Delta t^2$$
  y entrenar el modelo sobre el **residuo no explicado por la cinemática elemental**:
  $$y_{\text{res}} = \Delta d_{\text{real}} - \hat{d}_{\text{fis}}$$
  (o predecir directamente la aceleración longitudinal/lateral en el siguiente tramo espacial). Así el modelo aprende exclusivamente frenadas, tracción, trazada, agarre y aerodinámica, haciendo honestas tanto las métricas ($R^2$, RMSE) como las atribuciones SHAP.
- **Geometría *look-ahead* del trazado:** construir una línea central de referencia por circuito $(X(s), Y(s))$ para derivar curvatura local $\kappa(s)$, curvatura futura a `+50 m`, `+100 m`, `+200 m` y distancia hasta la próxima zona de frenada. Esto sustituye la memorización por `GP` + `SampleInLap` por variables físicas invariantes al circuito y habilita una validación estricta **Leave-One-GP-Out** (evaluar en circuitos nunca vistos en train).
- **Variables de estado de carrera (dominio real):**
  - *Corrección por carga de combustible*: aproximación lineal por vueltas restantes (~0,03 s/kg/vuelta, ~1,5–1,8 kg/vuelta) para separar la ganancia de ritmo por menor masa de la degradación real del neumático.
  - *Aire sucio y tráfico*: indicadores de `gap_ahead < 1.5 s`, ventana de DRS y déficit de velocidad respecto a aire limpio.
  - *Diagrama G-G estimado*: $a_{\text{long}} = dv/dt$ y $a_{\text{lat}} = v^2 \cdot \kappa(s)$ para cuantificar cuánto se acerca el monoplaza a su envolvente de adherencia en cada curva.
- **Selección y partición limpias:**
  - Aplicar el filtro de redundancia (correlación o mRMR) sobre la matriz unificada (**físicas + rolling + TSFEL temporal/espectral**), eliminando duplicados entre familias.
  - Ordenar el *split* cronológico por `(Year, RoundNumber, LapNumber)` usando el orden real del calendario.

---

## 3. Laboratorio multi-paradigma de ML / DL / RL (transferencia industrial)

Evolucionar el repositorio por capas convierte un único proyecto de F1 en un banco de pruebas completo de IA moderna, con transferencia directa a industrias de alta demanda (robótica y conducción autónoma, mantenimiento predictivo / IoT industrial, energía y finanzas cuantitativas):

| Fase | Paradigma que se incorpora | Implementación concreta sobre el proyecto | Stack / Modelos de referencia | Transferencia directa fuera de la F1 |
|---|---|---|---|---|
| **1. Incertidumbre calibrada** | Regresión probabilística y *Conformal Prediction* | Sustituir los cuantiles globales *in-sample* por intervalos heterocedásticos *out-of-fold* sensibles al régimen (recta vs frenada) y adaptativos frente a *drift* entre temporadas. | LightGBM Quantile, NGBoost, **MAPIE** (`MapieTimeSeriesRegressor` con EnbPI / ACI) | Previsión energética (solar/eólica), VaR y riesgo en quant/fintech, márgenes de trayectoria en conducción autónoma. |
| **2. Deep Learning secuencial** | Redes 1D, RNNs, Transformers y *Foundation Models* de series temporales | Pasar de filas tabulares independientes a tensores de secuencia $(B, T, C)$ por curva o vuelta. Comparar **1D-CNN/TCN** vs **BiGRU** vs **PatchTST / iTransformer** vs *zero-shot* con **Chronos-2** ([arXiv:2510.15821](https://arxiv.org/abs/2510.15821)) y **MOMENT** ([arXiv:2402.03885](https://arxiv.org/abs/2402.03885)), incorporando *Physics-Guided Loss*. | PyTorch, NeuralForecast, Chronos-2, MOMENT | Robótica, telemetría industrial / IoT, mantenimiento predictivo, biosensores y *wearables*. |
| **3. No supervisado y auto-supervisado** | *Representation learning*, *clustering* temporal y detección sin etiquetas | Entrenar embeddings por curva (**VAE temporal / TS2Vec**) y proyectar con **UMAP + HDBSCAN** (o similitud **DTW**) para descubrir estilos de frenada y cambios de régimen de agarre. Detectar *discords* sin entrenamiento con **Matrix Profile** y anomalías multivariantes con atribución por canal (**USAD / TranAD**). | PyTorch (VAE/TS2Vec/USAD), **STUMPY**, `umap-learn`, `hdbscan`, `tslearn` | Detección de fallos sin etiquetas en fábricas, sensores aeroespaciales, detección de regímenes de mercado. |
| **4. Débilmente y semi-supervisado** | *Weak Supervision* y *Label Propagation* causal | Resolver la ausencia de etiquetas del TFG combinando *labeling functions* sobre `race_control_messages`, vueltas `Deleted`, caídas de sector, paradas anómalas y `/team_radio` (transcrito con Whisper) para generar etiquetas probabilísticas propagadas en ventanas temporales sin fuga al futuro. | **Snorkel** (`LabelModel`), `LabelPropagation` restringido causalmente | Cualquier entorno empresarial real donde no existen datasets etiquetados manualmente. |
| **5. Clasificación supervisada** | Clasificación desbalanceada y calibración de probabilidades | Clasificadores sobre las etiquetas de la Fase 4: (a) **taxonomía de anomalía** (glitch vs tráfico vs error de pilotaje vs degradación), (b) **predicción de *tyre cliff*** en las próximas 3 vueltas, (c) **probabilidad de adelantamiento / undercut**, medidos con PR-AUC y *Brier score*. | XGBoost / LightGBM + calibración isotónica, clasificador PyTorch 1D-CNN | Diagnóstico de fallos, riesgo de crédito, predicción de *churn*, alertas clínicas. |
| **6. Decisión secuencial (Monte Carlo + RL)** | MDPs, simulación estocástica y *Reinforcement Learning* | Simulador `Gymnasium` de carrera alimentado por el modelo de degradación (corregido por combustible) y riesgo estocástico de Safety Car; comparativa entre optimizador **Monte Carlo** (5.000 carreras) y agente **PPO** (+ búsqueda **MCTS**) para decidir ventana de *pit stop* y compuesto. | `gymnasium`, **Stable-Baselines3** (PPO), NumPy / Numba | Trading algorítmico, gestión de baterías y red eléctrica, logística y control óptimo. |

---

## 4. Plan de ejecución incremental (micro-sprints de 2–4 horas)

Pensado para avanzar en bloques cortos, independientes y verificables: cada sprint deja un entregable visible en el repositorio sin requerir semanas dedicadas a tiempo completo.

### Secuencia recomendada de sprints

- **Sprint 0 (1 tarde — mayor retorno inmediato): Despliegue y presentación pública**
  - Desplegar `frontend/` como web estática gratuita (Vercel, Cloudflare Pages o GitHub Pages), aprovechando que ya consume JSONs estáticos de [`frontend/public/data/`](frontend/public/data/).
  - Añadir enlace **Live Demo** y resumen ejecutivo en inglés al principio de [`README.md`](README.md).
- **Sprint 1 (2–3 h): Higiene de datos y corrección de los 4 fallos base de la v1**
  - Ordenar el *split* por calendario real en [`src/data/splitting.py`](src/data/splitting.py).
  - Unificar el filtro de redundancia de [`src/data/feature_selection.py`](src/data/feature_selection.py) incluyendo las columnas *rolling* de [`src/data/features.py`](src/data/features.py).
  - Añadir filtro determinista de calidad (`Throttle > 100`, detección de huecos `Δt_raw`, flag cinemático) antes del entrenamiento.
  - Calibrar los umbrales de anomalía sobre predicciones *out-of-fold* de CV en lugar de residuos *in-sample* en [`src/train/train_baseline.py`](src/train/train_baseline.py).
  - Cubrir cada invariante con tests unitarios automatizados (incorporando una suite en `tests/` con `pytest` / `unittest`).
- **Sprint 2 (3–4 h): Re-muestreo espacial (~4 Hz → 10 m) y target residual físico**
  - Cambiar la extracción a frecuencia nativa + interpolación sobre malla espacial de 10 m.
  - Calcular curvatura $\kappa(s)$ y *look-ahead* de trazado.
  - Sustituir `y_delta_d_1s` por el residuo físico $y_{\text{res}}$ y añadir benchmark **Leave-One-GP-Out**.
- **Sprint 3 (2–3 h): Incertidumbre calibrada (`MAPIE` / Quantile)**
  - Entrenar bandas de predicción conformal/cuantílica por muestra y visualizar el intervalo esperado en `TelemetryChart.tsx`.
- **Sprint 4 (4 h): Deep Learning secuencial vs Boosting vs Foundation Model**
  - Añadir módulo PyTorch (`1D-CNN/TCN` o `BiGRU`) sobre ventanas espaciales por vuelta y comparar frente a `XGBoost` y un benchmark *zero-shot* (`Chronos-2` o `MOMENT`) bajo el mismo contrato de evaluación y *split*.
- **Sprint 5 (3 h): Descubrimiento no supervisado**
  - Incorporar un módulo de *clustering* de curvas/estilos de frenada (`UMAP + HDBSCAN` o embeddings de Autoencoder) o detección sin entrenamiento con `STUMPY` (Matrix Profile).
- **Sprint 6 (4 h): Etiquetado débil (`Snorkel`) + clasificación de causa**
  - Cruzar `race_control_messages`, vueltas borradas y caídas de sector para clasificar automáticamente si una anomalía es *glitch*, *tráfico*, *error de pilotaje* o *degradación*.
- **Sprint 7+ (nuevo repositorio complementario): *F1 Race Strategy Simulator (Monte Carlo + RL)***
  - Separar la optimización de estrategia de carrera en un segundo proyecto limpio, ligero y muy fácil de demostrar visualmente tras cada Gran Premio.

### Metodología de ingeniería asistida por IA (*Spec-First* y verificación)

Cuando el desarrollo se apoya intensamente en agentes de IA para implementar código rápido en sprints cortos, el valor diferencial del ingeniero pasa a ser la **arquitectura, la especificación de invariantes y la auditoría técnica**:

1. **Especificar invariantes antes de generar código:** definir en pocas líneas el esquema de entrada/salida, la unidad de partición (`LapUID` / `RoundNumber`), la prohibición de fuga temporal y el criterio cuantitativo de éxito antes de delegar la implementación.
2. **Exigir tests de contrato y consistencia física en cada cambio:** toda transformación nueva debe pasar tests sintéticos que verifiquen ausencia de *leakage*, conservación física básica y reproducibilidad determinista.
3. **Auditar los resultados contra la realidad del dominio:** no aceptar métricas altas sin inspección crítica de residuos y casos extremos (como demostró la detección del 2,56% de inconsistencias cinemáticas en v1).
4. **Mantener un registro breve de decisiones:** documentar *por qué* se eligió cada target, modelo, partición y métrica permite defender cualquier parte del sistema desde primeros principios en entrevistas técnicas o revisiones de código.

---

## 5. Posicionamiento en CV, roles en Fórmula 1 y proyectos de portfolio

### 5.1. Cómo presentar este proyecto en el currículum

El TFG es plenamente utilizable desde ya en la sección de **Proyectos Destacados** (y bajo Educación indicando la calificación de 10/10), siempre evitando dos errores frecuentes:

- **No destacar el "$R^2 = 0{,}995$" como logro principal:** en un target casi equivalente a integrar la velocidad instantánea, un perfil técnico senior identifica de inmediato la trivialidad de esa varianza explicada. En cambio, **explicar abiertamente por qué $R^2$ no era informativo y cómo la auditoría cinemática expuso un 2,56% de fallos del *feed* oficial** transmite madurez analítica real.
- **Plantilla recomendada de 3 puntos para el CV (adaptable a español o inglés):**
  - *Ingeniería de datos y reproducibilidad:* Pipeline modular en Python/Parquet sobre **9,28M muestras (104k vueltas, 2021–2025)** con procesamiento por lotes fuera de memoria, contrato de *features* OHE versionado y validación `GroupKFold` por vuelta sin fuga temporal.
  - *Modelado, XAI y auditoría de datos:* Comparativa de 6 modelos y optimización bayesiana (Optuna; XGBoost MAE 0,85 m), explicabilidad SHAP global/local y verificación cinemática que aisló inconsistencias de origen en el 95% de las anomalías extremas.
  - *Producto analítico:* Dashboard interactivo en React/TypeScript/Plotly WebGL con mapa SVG sincronizado y exportación estática desacoplada (*incluir enlace Live Demo en cuanto se complete el Sprint 0*).

### 5.2. Roles reales en Fórmula 1 y rutas de acceso desde España / UE

Las escuderías estructuran su talento de software, datos e IA principalmente en **Vehicle Science**, **Simulation & Modelling**, **Technology & Analysis Tools** y **Race Strategy**:

- **Perfiles más compatibles con Ingeniería del Software + IA:**
  - *Software Engineer (Telemetry / Analysis Tools / DiL Simulation)*: la entrada más directa desde un grado en Ingeniería del Software. Piden Python sólido, **C++ o C#** (tiempo real y simuladores *Driver-in-the-Loop*), bases de datos temporales (`TimescaleDB`, `InfluxDB`), SQL, testing y CI/CD.
  - *Graduate Data Scientist / ML Engineer* (programas *Graduate* de Williams, Aston Martin, Audi/Sauber, Mercedes, Red Bull): modelado de estrategia y degradación, **modelos subrogados de CFD/aerodinámica (CNNs, GNNs, PINNs)** bajo límite presupuestario, correlación túnel–simulador–pista y detección de anomalías sobre plataformas de datos como OCI, Palantir Foundry, Google Cloud o AWS.
  - *Race Strategy Engineer / Performance Engineer*: combinan probabilidad, simulación Monte Carlo, teoría de juegos y dinámica de neumáticos/vehículo (habitualmente requieren Máster o experiencia previa en categorías puente).
- **Realidad de visados y vías prácticas desde España:**
  - **Equipos en la UE / espacio Schengen (sin barrera de visado post-Brexit):** **Scuderia Ferrari** (Maranello, Italia; vía *Scuderia Ferrari F1 Engineering Academy*, valoran C++/Python, Máster y disposición con el italiano), **Racing Bulls** (Faenza, Italia) y **Audi F1 / Sauber** (Neuburg en Alemania y Hinwil en Suiza).
  - **Ruta Reino Unido (*Motorsport Valley*):** aunque las escuderías británicas cuentan con licencia *Skilled Worker*, el patrocinio directo de visado en perfiles *junior* es muy selectivo. Cursar un **MSc de 1 año en Reino Unido** (Cranfield, Oxford Brookes o Southampton en Motorsport, AI o Autonomous Vehicles) desbloquea la *Graduate Route visa* (2 años de permiso de trabajo sin patrocinio previo) y acceso directo a *Formula Student*.
  - **Puentes profesionales de alto valor:** **Motion Applied / McLaren Applied** (proveedor único de ECU y telemetría en F1), **Dallara**, equipos de **Fórmula E / WEC** (intensivos en software de gestión energética y simulación) o **F2/F3**, y empresas europeas de conducción autónoma y simulación automotriz.

### 5.3. Cartera recomendada de proyectos públicos para atraer ofertas

Para destacar tanto ante equipos de motorsport como ante empresas de IA general (robótica, vehículo autónomo, energía, IoT o quant), los proyectos más efectivos comparten tres rasgos: **resuelven una decisión concreta, controlan las variables de confusión del dominio y se pueden probar en el navegador en 10 segundos**.

1. **Proyecto 1 — *F1 Telemetry Intelligence Lab* (evolución v2 de este repo):**
   Sistema completo de **detección y diagnóstico de anomalías en sensores multivariantes** con limpieza cinemática, malla espacial a ~4 Hz, incertidumbre conformal (`MAPIE`), comparativa Tabular vs PyTorch (`TCN`) vs *Foundation Models* (`Chronos-2`/`MOMENT`), clustering no supervisado (`UMAP + HDBSCAN`) y clasificación débilmente supervisada (`Snorkel`).
2. **Proyecto 2 — *F1 Tyre Degradation & Monte Carlo + RL Race Strategist* (mayor tracción viral):**
   Inspirado en trabajos abiertos de referencia como [`kylekapoor/f1-tyre-strategy`](https://github.com/kylekapoor/f1-tyre-strategy): modelo de ritmo y desgaste que desacopla **carga de combustible, evolución de pista y aire sucio** con validación estricta por ronda ($1\dots N-1 \rightarrow N$), conectado a un simulador **Monte Carlo** (5.000 carreras con Safety Car y pérdida en boxes) y comparado contra un agente **PPO (`Stable-Baselines3`) + MCTS**. Empaquetado como app web *"what-if"* donde mover la vuelta de parada o simular un Safety Car recalcula en vivo las probabilidades de victoria y podio.
3. **Proyecto 3 (opcional según especialización):**
   - *Enfoque motorsport / robótica / conducción autónoma*: pipeline de inferencia de baja latencia (<5 ms) en **C++ + ONNX Runtime** sobre telemetría de simulador (Assetto Corsa o F1 24/25 UDP a 60–100 Hz) con canales reales de suspensión, ángulo de volante y deslizamiento.
   - *Enfoque IA aplicada / sistemas multimodales*: cruzar `/team_radio` de OpenF1 (transcripción con **Whisper** + clasificación de eventos) con la telemetría de los $\pm 30\,\text{s}$ alrededor del mensaje para etiquetar automáticamente problemas mecánicos, *lift-and-coast* o gestión de neumáticos.

**Guía breve de publicación y visibilidad:**
- Redactar el `README.md` de presentación en **inglés**, abriendo con el enlace a la **Live Demo**, un diagrama de arquitectura y una tabla de mejora cuantitativa frente a un baseline simple.
- Publicar artículos técnicos cortos (*case studies*) en LinkedIn y `r/F1Technical` tras Grandes Premios clave explicando hallazgos reales (p. ej., cómo el control físico expuso el 95% de artefactos de FastF1, o análisis contrafactuales de estrategia con barras de incertidumbre).

---

## 6. Lagunas y notas de verificación

- Los umbrales salariales exactos vigentes en 2026 para la categoría *New Entrant* del visado *Skilled Worker* británico deben consultarse directamente en el portal oficial del gobierno del Reino Unido (`gov.uk`) antes de planificar una solicitud.
- La aplicación de *weak supervision* (`Snorkel` + propagación temporal causal) sobre `race_control_messages` y `/team_radio` adapta patrones validados en telemetría industrial, al no existir todavía un *benchmark* público estandarizado en literatura abierta de F1 para esa combinación concreta.
