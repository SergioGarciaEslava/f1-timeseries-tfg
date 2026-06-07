# README de fases del proyecto

Este documento reconstruye la evolucion del TFG a partir del repositorio, el
historial de Git y las conversaciones locales de Codex guardadas en
`/home/sergio/.codex/sessions/`. No sustituye al `README.md` tecnico actual:
explica como ha evolucionado el proyecto y que decisiones se fueron tomando.

## 1. Punto de partida

El proyecto nace como un TFG en Python sobre telemetria de Formula 1. La idea
base era usar datos de FastF1 para construir un sistema capaz de modelar el
comportamiento normal de un coche y detectar desviaciones.

El primer commit del repositorio es de enero de 2026. En esa etapa el trabajo
estaba centrado en notebooks, limpieza de datos y dependencias. Todavia no
existia el pipeline modular actual ni una documentacion metodologica cerrada.

Objetivo inicial:

- cargar telemetria de FastF1;
- limpiar datos de vueltas;
- construir un dataset de entrenamiento;
- entrenar modelos de regresion;
- evaluar si el error del modelo podia servir para localizar comportamientos
  raros.

La decision importante desde el principio fue plantear el problema como
regresion, no como clasificacion supervisada de anomalias. No habia etiquetas
reales de "anomalia", asi que el proyecto necesitaba aprender una dinamica
esperada y medir desviaciones.

## 2. Fase inicial en notebooks

La primera version funcional vivia en `notebooks/cleaning.ipynb` y
`notebooks/training.ipynb`. Esos notebooks ya no estan en la rama actual, pero
aparecen en commits antiguos como `bee6528` y `452938b`.

En esa version habia una funcion central:

```text
make_dataset_from_laps(laps_driver, weather, hz=5, k_sec=5, h_sec=1, n_mini=10)
```

La funcion recorria vueltas con `laps_driver.iterlaps()`, extraia telemetria,
anadia contexto y devolvia filas de dataset. El dataset no era una fila por
vuelta completa. La vuelta era la unidad de recorrido del bucle, pero la salida
era por muestra temporal dentro de la vuelta.

Parametros visibles en los notebooks antiguos:

```text
HZ = 5
K_SEC = 5
H_SEC = 1
N_MINI = 10
```

La primera version combinaba:

- identificadores de vuelta: `LapUID`, `Driver`, `LapNumber`;
- tiempo relativo: `t_s`;
- telemetria: `Speed`, `Throttle`, `RPM`, `Brake`, `DRS`, `nGear`, `Distance`;
- contexto de vuelta y clima;
- minisectores (`N_MINI = 10`);
- features rolling;
- features TSFEL;
- target `y_delta_d_1s`.

El target ya aparece en esa fase:

```text
y_delta_d_1s = Distance.shift(-h_steps) - Distance
```

Por tanto, con la evidencia disponible, `y_delta_d_1s` no aparece tarde. Ya
estaba en la primera version de dataset que queda registrada en Git y en las
conversaciones Codex de febrero.

## 3. Problemas de la primera version del dataset

Las conversaciones de Codex de febrero muestran varios problemas tecnicos.

El primer problema fue de alineacion y granularidad. TSFEL devolvia menos filas
que la telemetria si se usaban ventanas sin desplazamiento muestra a muestra.
Para mantener una fila por muestra, se empezo a usar ventana deslizante con
`step = 1`, pero eso genero otro problema: coste enorme.

Problemas detectados:

- TSFEL con `step = 1` generaba muchas ventanas casi iguales.
- El calculo de correlaciones sobre muchas columnas consumia mucha memoria.
- `tsfel.correlated_features` recibia columnas no numericas como `Driver`,
  `LapUID` o `Compound`, provocando errores.
- Algunas columnas esperadas no existian, por ejemplo `Brake_mean_5s` o
  `DRS_mean_5s`, porque TSFEL solo recibia ciertas senales.
- En `training.ipynb` aparecen duplicados como `y_delta_d_1s.1` y errores
  `KeyError: 'y_delta_d_1s'`, senal de que el dataset aun no tenia contrato de
  columnas estable.
- El trabajo en notebook mezclaba extraccion, limpieza, features, seleccion y
  entrenamiento en un flujo dificil de reproducir.

La consecuencia fue clara: habia que sacar el flujo de los notebooks, dividirlo
en fases y persistir artefactos intermedios.

## 4. Decision de trabajar a 1 Hz

La primera evidencia antigua muestra `HZ = 5` en notebooks. La decision de usar
1 Hz aparece cerrada despues.

Evidencia:

- En marzo, `docs/01_definicion_dataset.md` documenta que cada fila representa
  una muestra temporal de telemetria dentro de una vuelta a 1 Hz.
- En el commit `a0efa1c` ya existe `SAMPLE_RATE_HZ = 1` en `src/config.py`.
- El `README.md` de esa etapa ya declara frecuencia de trabajo `1 Hz`, unidad
  de analisis por muestra temporal y target `y_delta_d_1s`.

La razon metodologica fue que FastF1 entrega telemetria irregular y el proyecto
necesitaba una rejilla temporal estable. 1 Hz reducia coste, ruido y volumen de
datos, y encajaba de forma directa con el horizonte del target: distancia
recorrida en el siguiente segundo.

Respuesta defendible:

> Al principio probe el flujo con frecuencia configurable, incluso con `HZ = 5`
> en notebooks. Despues fije 1 Hz porque necesitaba una serie regular,
> reproducible y barata de procesar. Ademas, mi target mira exactamente un
> segundo hacia delante, asi que 1 Hz encaja con la interpretacion fisica del
> problema.

## 5. Paso de notebooks a pipeline

En febrero se crean scripts en `src/` para no depender solo de notebooks. En
marzo el proyecto pasa a una estructura por fases:

```text
extract_data -> build_dataset -> feature_selection_tsfel
-> build_dataset final -> train_baseline -> evaluate_models
```

El pipeline separa responsabilidades:

- `extract_data.py`: extrae telemetria con FastF1 y guarda parquet raw.
- `build_dataset.py`: crea dataset base y dataset final.
- `feature_selection_tsfel.py`: selecciona features TSFEL.
- `train_baseline.py`: entrena modelos.
- `evaluate_models.py`: genera metricas y graficos.

Este cambio no fue solo organizativo. Tambien soluciono problemas reales:

- reproducibilidad;
- trazabilidad de artefactos;
- menor dependencia de estado de notebook;
- posibilidad de ejecutar fases individuales;
- control de memoria mediante parquet y escritura incremental.

## 6. Dataset base y dataset final

El proyecto acabo distinguiendo dos datasets.

Dataset base:

- telemetria limpia;
- identificadores (`Year`, `GP`, `Driver`, `LapNumber`, `LapUID`,
  `SampleInLap`);
- target `y_delta_d_1s`;
- features fisicas (`Acceleration`, `AngleChange`);
- rolling features;
- contexto de vuelta, neumatico y clima.

Dataset final:

- todo lo anterior;
- features TSFEL seleccionadas.

La razon de separar ambos niveles fue reducir coste. TSFEL es caro. Primero se
construye una base estable y luego se anaden features TSFEL con un subconjunto
seleccionado.

La unidad de analisis actual quedo fijada asi:

```text
una fila = una muestra temporal dentro de una vuelta
```

El split de entrenamiento/test se hace por `LapUID`, no por filas. Esto evita
que muestras vecinas de la misma vuelta queden a la vez en train y test.

## 7. Seleccion de features TSFEL

TSFEL se mantiene como requisito metodologico del TFG. La primera aproximacion
generaba demasiadas columnas y demasiada redundancia.

La solucion fue convertir TSFEL en una fase controlada:

- extraer features por vuelta;
- limpiar columnas constantes o con demasiados nulos;
- filtrar correlacion alta;
- ordenar candidatas con mutual information frente a `y_delta_d_1s`;
- limitar el numero final de features.

La decision clave no fue "usar todas las features posibles", sino usar TSFEL de
forma defendible y trazable.

Limitacion importante:

- La auditoria de mayo detecta que la seleccion TSFEL/MI se calcula antes del
  split final y puede introducir fuga metodologica si se interpreta de forma
  estricta. Para defensa conviene reconocerlo como deuda tecnica o mejora
  futura: seleccionar features solo con train.

## 8. Primeros modelos

En notebooks antiguos aparecen imports de:

- `RandomForestRegressor`;
- `GradientBoostingRegressor`;
- `LinearRegression`;
- `Ridge`;
- `Lasso`.

La primera evidencia de entrenamiento ejecutado muestra Random Forest y MAE.
Despues, cuando el proyecto se formaliza en pipeline, se fija una base mas
defendible con tres modelos:

- `LinearRegression`;
- `DecisionTreeRegressor`;
- `RandomForestRegressor`.

Esta progresion tiene sentido para la memoria:

1. Se empezo explorando en notebook con modelos de sklearn.
2. Se estabilizo el pipeline con baselines simples.
3. Se ampliaron modelos avanzados cuando la base ya funcionaba.

En la version actual se comparan:

- `LinearRegression`;
- `DecisionTree`;
- `RandomForest`;
- `HistGradientBoostingRegressor`;
- `XGBoost`;
- `LightGBM`.

Respuesta defendible:

> Si, probe modelos simples antes de cerrar la comparacion con modelos mas
> avanzados. Linear Regression y Decision Tree sirven como baselines
> interpretables. Random Forest y los boosting entran despues para capturar
> relaciones no lineales.

## 9. Criterios de evaluacion

En la fase notebook aparece MAE como metrica visible. En el pipeline formal se
usan:

- MAE;
- RMSE;
- R2;
- graficos de real vs predicho;
- histograma de residuos.

La seleccion del mejor modelo se fue refinando. En versiones intermedias se
ordenaba por RMSE de test. En la version actual, `train_baseline.py` prioriza:

```text
RMSE CV de Optuna -> RMSE CV clasico -> RMSE test
```

El motivo es metodologico: el test no debe convertirse en el criterio principal
de seleccion si existe una estimacion por validacion cruzada.

El error residual se usa para anomalias, no como unica metrica de calidad del
modelo.

## 10. Optuna

Optuna no estuvo desde el principio. El pipeline inicial de marzo hablaba de
baselines. La optimizacion aparece despues, en abril, con el commit:

```text
32ba8dd 2026-04-29 Add hyperparameter optimization with Optuna
```

Al principio Optuna se anadio como mejora de entrenamiento. Luego se integro en
el pipeline unificado:

```text
split -> CV -> Optuna -> entrenamiento final -> test -> anomalias
```

Optuna optimiza hiperparametros de modelos tree-based usando GroupKFold por
`LapUID`. No busca "el mejor grupo de vueltas"; busca parametros que minimizan
RMSE medio de validacion.

## 11. Deteccion de anomalias

La deteccion de anomalias aparece como fase propia en marzo:

```text
c12b5da 2026-03-23 feat: Anadir fase de deteccion de anomalias con ADWIN y residual en el pipeline
```

La primera version combinaba dos ideas:

- residuales de prediccion;
- drift con ADWIN.

Despues el proyecto se simplifico. El plan de mayo elimina drift detection
como parte central y deja la deteccion basada en residuos de prediccion.

Definicion actual:

```text
prediction_error = y_true - y_hat
anomaly_score = abs(y_true - y_hat)
is_anomaly = anomaly_score > threshold
```

El umbral se calcula como cuantil sobre residuos de train:

```text
threshold_quantile = 0.99
warning_quantile = 0.95
```

Esto evita usar test para decidir que residual cuenta como anomalo.

La anomalia principal es por muestra, no por vuelta completa. Luego el sistema
agrega scores por vuelta, piloto y GP:

- una muestra puede ser anomala;
- una vuelta puede tener una tasa o severidad alta;
- el dashboard ordena vueltas para inspeccion visual.

Respuesta defendible:

> En mi sistema una anomalia no significa automaticamente fallo mecanico o error
> de piloto. Significa una muestra donde el modelo esperaba recorrer una
> distancia y la distancia real se alejo mucho de esa prediccion.

## 12. Comparacion con vuelta de referencia

La inspeccion visual de anomalias se anade despues de la deteccion. Su objetivo
es que una anomalia no sea solo una fila con score alto, sino algo que puedas
ver en telemetria.

Primera idea:

- buscar una vuelta de referencia del mismo piloto y mismo GP;
- fallback al mismo piloto y mismo ano.

Problema detectado:

- ese fallback podia escoger otro circuito, por ejemplo comparar Japon con
  Canada solo porque coincidian piloto y ano. Para el mapa de circuito eso no
  es defendible.

La spec de abril propone una seleccion contextual:

1. mismo `Driver`, `Year`, `GP`;
2. mismo `Driver`, `Year`;
3. mismo `Driver`, `GP`;
4. ranking por `Compound`, `FreshTyre`, `Stint`, diferencia de `TyreLife`,
   diferencia de `LapNumber` y menor score medio de anomalia.

Mas adelante se ajusta el criterio de normalidad de la referencia en ambito 0 a
`anomaly_rate <= 0.02`, porque con un threshold global q=0.99 casi todas las
vueltas largas pueden tener alguna muestra por encima del umbral.

Respuesta defendible:

> Comparo la vuelta anomala con una vuelta de referencia lo mas parecida
> posible. Primero busco mismo piloto, mismo ano, mismo GP y contexto de stint
> o neumatico. Si no existe, uso un fallback, pero reconozco que comparar
> circuitos distintos solo sirve como ultimo recurso y no como comparacion
> visual fuerte.

## 13. Explicabilidad con SHAP

SHAP aparece como mejora posterior. La conversacion de Codex del 1 de mayo
plantea tres trabajos separados:

1. mejorar anomalias;
2. calcular SHAP como artefacto del pipeline;
3. crear dashboard.

La decision importante fue no calcular SHAP en runtime del dashboard. SHAP se
calcula offline para:

- importancia global del modelo;
- explicaciones locales de las top anomalias.

Esto reduce coste y mantiene el dashboard como consumidor de artefactos.

Limitacion:

- SHAP explica el modelo, no prueba causalidad fisica. Si SHAP dice que
  `Speed` o `Throttle` pesan mucho, significa que influyen en la prediccion del
  modelo, no que causen por si solos una anomalia real.

## 14. Dashboard

El dashboard no estaba cerrado desde el inicio. Aparece como mejora posterior
cuando ya habia:

- modelos entrenados;
- scores de anomalias;
- tablas agregadas;
- necesidad de inspeccion visual.

Primera version:

- Streamlit;
- interfaz rapida para inspeccionar artefactos, metricas, anomalias y SHAP.

Despues se migra a React + Vite:

```text
d048763 2026-05-05 Se ha anadido un frontend con react + vite
be5efeb 2026-05-10 Refactor: migrar dashboard de Streamlit a React
```

La razon de React fue desacoplar la demo del entorno Python. El frontend actual
consume JSONs estaticos pregenerados por la fase de exportacion.

El usuario tenia que poder ver:

- lista de vueltas anomalas;
- circuito con puntos coloreados por score;
- telemetria sincronizada;
- comparacion con vuelta de referencia;
- metricas del modelo;
- umbrales de anomalia;
- explicabilidad global y local con SHAP.

Partes mas importantes del dashboard:

1. Circuito: ubicar donde ocurre la anomalia.
2. Telemetria: entender que cambia en velocidad, acelerador, freno y RPM.
3. Anomaly score: ver magnitud y umbrales.
4. Vuelta de referencia: comparar contra comportamiento normal parecido.
5. Metricas y SHAP: justificar calidad del modelo y explicar predicciones.

La estetica tambien evoluciono. La primera idea de mayo pedia evitar estetica
"IA", neon o gaming. Luego se probaron colores F1 y se eligio una direccion mas
clara, tecnica y legible para telemetria.

## 15. Rendimiento y memoria

El crecimiento del dataset obligo a refactorizar varias partes.

Problemas:

- leer parquets completos para tareas pequenas;
- cargar demasiadas vueltas;
- calcular TSFEL sobre muchas filas;
- Optuna multiplicaba entrenamientos;
- anomalias necesitaba puntuar millones de muestras.

Soluciones:

- parquet como formato principal;
- lectura por columnas y por vueltas cuando era posible;
- escritura incremental;
- seleccion de vueltas completas al limitar filas;
- separacion `base_dataset` / `final_dataset`;
- exportacion estatica para frontend;
- reduccion temporal de filas, arboles y trials para iteraciones rapidas.

Ejemplo de ajuste de mayo:

```text
train_max_rows: 1_000_000 -> 500_000
test_max_rows: 250_000 -> 125_000
cv_max_rows: 250_000 -> 100_000
Optuna trials: 30 -> 8
RandomForest n_estimators: 500 -> 150
```

Estos ajustes eran iteraciones operativas, no necesariamente la configuracion
final ideal para memoria.

## 16. Seguimiento del proyecto

### GitHub

Si se puede defender que Git/GitHub ha estado presente durante el proyecto. El
repositorio tiene historial desde enero y remoto GitHub:

```text
git@github.com:SergioGarciaEslava/f1-timeseries-tfg.git
```

Tambien hay commits frecuentes que documentan fases: dataset, anomalias,
refactors, dashboard, React y auditorias.

Lo que no puedo afirmar con la evidencia local es que GitHub Issues se haya
usado durante todo el TFG de F1. Hay uso claro de Git y GitHub como repositorio,
pero no he visto una traza suficiente de issues/boards del TFG F1 equivalente a
otros proyectos.

### Clockify

No he encontrado evidencia suficiente en el repositorio ni en las conversaciones
Codex revisadas para decir que Clockify se haya usado desde el principio.
Hay menciones a "Clockify tag sugerida" en otros contextos, pero no una tabla
de horas del TFG F1.

Respuesta segura:

> No puedo defender que Clockify estuviera desde el inicio si no aporto capturas
> o exportaciones. Si se uso, conviene decir desde que fase se empezo y llevar
> una evidencia externa.

### Reuniones con tutores

No he encontrado actas o notas de reuniones periodicas con tutores en los docs
del TFG. Puede que existan fuera del repositorio, pero no aparecen en la
evidencia revisada.

Respuesta segura:

> Si hubo reuniones, debo documentarlas aparte con fechas y temas. En el repo no
> hay suficiente traza para afirmar periodicidad.

### Cambios de plan

La planificacion cambio bastante respecto a la idea inicial. La evolucion real
fue:

```text
notebooks exploratorios
-> scripts simples
-> pipeline por fases
-> seleccion TSFEL
-> entrenamiento con CV
-> Optuna
-> anomalias por residual
-> inspeccion visual
-> SHAP
-> dashboard Streamlit
-> dashboard React estatico
-> auditorias y refactors de memoria/metodologia
```

Este cambio es defendible porque responde a problemas encontrados: memoria,
reproducibilidad, trazabilidad, falta de etiquetas de anomalia y necesidad de
explicar resultados.

## 17. Respuestas directas a las preguntas

### Sobre la primera version del dataset

**Que tenia la primera version del dataset?**

Tenia telemetria de FastF1 por vuelta, identificadores (`LapUID`, `Driver`,
`LapNumber`), tiempo relativo, target `y_delta_d_1s`, clima/contexto,
minisectores, rolling features y TSFEL.

**Era por vuelta completa, por segundo, por muestra de telemetria o de otra forma?**

La funcion recorria vueltas completas, pero el dataset resultante era por
muestra temporal dentro de vuelta. En la primera version registrada se trabajaba
con `HZ = 5`; despues se fijo 1 Hz.

**Que problemas detectaste en esa primera version?**

Coste excesivo de TSFEL, errores por columnas no numericas, columnas esperadas
que no existian, duplicados de target, `KeyError` en entrenamiento, problemas de
memoria y falta de reproducibilidad por trabajar en notebooks.

**Cuando decidiste trabajar a 1 Hz?**

No fue desde la primera prueba: en febrero aparece `HZ = 5`. La decision queda
fijada como tarde en marzo, cuando `SAMPLE_RATE_HZ = 1` entra en config y
`docs/01_definicion_dataset.md` declara 1 Hz.

**Desde el principio sabias que la variable objetivo seria `y_delta_d_1s` o aparecio despues?**

En la primera version de dataset que queda registrada ya aparece
`y_delta_d_1s`. No puedo afirmar que estuviera en la idea inicial de enero, pero
si estaba desde la primera version tecnica documentada en notebooks de febrero.

### Sobre los modelos

**Que modelos probaste primero?**

En notebooks aparecen Random Forest, Gradient Boosting, Linear Regression, Ridge
y Lasso. En el pipeline formal se fijaron primero Linear Regression, Decision
Tree y Random Forest como baselines.

**Probaste modelos simples antes de modelos mas avanzados?**

Si. La version defendible del pipeline empieza con baselines simples y luego
amplia a HistGradientBoosting, XGBoost y LightGBM.

**Que criterio usaste para evaluar los modelos?**

MAE aparece en notebooks. El pipeline formal usa MAE, RMSE y R2. La seleccion
actual prioriza RMSE de CV/Optuna, con fallback a RMSE de CV clasico o test.

**Cuando decidiste que las anomalias se detectarian usando residuos de prediccion?**

La fase aparece en marzo de 2026 con el commit de deteccion de anomalias por
residual y ADWIN. Despues se elimina drift como eje central y queda residual de
prediccion como criterio principal.

**Usaste Optuna desde el principio o lo anadiste despues?**

Optuna se anadio despues, en abril de 2026. No formaba parte de la primera
version notebook ni del primer pipeline baseline.

### Sobre anomalias

**Como definiste una anomalia en tu sistema?**

Una anomalia es una muestra cuyo error absoluto de prediccion supera un umbral
calculado con residuos de train.

**Las anomalias son por muestra, por tramo de vuelta o por vuelta completa?**

La deteccion base es por muestra. Luego el sistema agrega por vuelta, piloto y
GP para ranking e inspeccion.

**Comparas la vuelta anomala con una vuelta de referencia?**

Si. La inspeccion visual compara la vuelta anomala con una vuelta de referencia
para ver diferencias de telemetria y trazado.

**La vuelta de referencia se elige del mismo circuito, mismo piloto, mismo ano o como?**

Primero se intenta mismo piloto, mismo ano y mismo GP. Luego se consideran
contextos de stint/neumatico y fallbacks. El criterio ha cambiado porque se
detecto que comparar circuitos distintos podia romper la interpretacion visual.

### Sobre dashboard

**El dashboard estaba previsto desde el principio o aparecio como una mejora posterior?**

Aparecio como mejora posterior. Primero hubo notebooks, pipeline, anomalias e
inspeccion offline. Despues se creo Streamlit y mas tarde React + Vite.

**Que querias que pudiera ver el usuario en el dashboard?**

Vueltas anomalas, posicion en circuito, telemetria, comparacion con referencia,
metricas del modelo, umbrales, anomaly score y explicabilidad SHAP.

**Que partes fueron mas importantes?**

Circuito, telemetria, anomalias y referencia visual son las partes centrales.
Metricas y SHAP ayudan a defender el modelo, pero la comprension principal sale
de ver donde y como se desvia la vuelta.

### Sobre seguimiento

**Has usado GitHub durante todo el proyecto?**

Git si aparece desde enero. GitHub tambien aparece como remoto del repositorio.
No puedo afirmar con evidencia local que GitHub Issues se usara durante todo el
TFG F1.

**Has registrado horas en Clockify desde el principio o solo desde una parte?**

No hay evidencia suficiente en el repo o las conversaciones Codex revisadas.
Si existe registro, deberia aportarse desde Clockify.

**Has tenido reuniones periodicas con los tutores?**

No hay evidencia suficiente en el repo. Si hubo reuniones, conviene crear una
tabla aparte con fechas, temas y decisiones.

**La planificacion ha cambiado mucho respecto a la idea inicial?**

Si. Paso de notebooks exploratorios a un pipeline modular con anomalias,
explicabilidad, dashboard React y auditorias metodologicas. El cambio fue
incremental y motivado por problemas reales del proyecto.

## 18. Frase corta para defensa

El proyecto empezo como una exploracion en notebooks para construir un dataset
de telemetria F1 y entrenar regresores. Al detectar problemas de memoria,
alineacion de features y reproducibilidad, lo converti en un pipeline por
fases. La deteccion de anomalias se apoyo en residuos porque no habia etiquetas
reales. Despues anadi comparacion visual, SHAP y un dashboard para que los
resultados fueran interpretables y defendibles.
