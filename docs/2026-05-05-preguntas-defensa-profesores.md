# Preguntas posibles de defensa

Guía rápida para responder mañana. La idea no es memorizar texto, sino tener clara la decisión técnica, su límite y dónde está en el proyecto.

## Cómo responder

Responde en este orden:

1. Decisión tomada.
2. Motivo técnico.
3. Limitación reconocida.
4. Mejora futura si encaja.

Ejemplo:

> Uso split por `LapUID` porque las filas de una misma vuelta están autocorreladas. Si dividiera por filas, el modelo vería en train muestras casi iguales a las de test. La limitación es que no simula una predicción temporal estricta entre temporadas; para eso haría un split por año o por carrera futura.

## Preguntas normales

### 1. ¿Qué predice exactamente el modelo?

Predice `y_delta_d_1s`: la distancia que recorrerá el coche en el siguiente segundo.

Si te aprietan:

> No predice si una vuelta es anómala directamente. Primero predice dinámica esperada; después uso el error de predicción como score de anomalía.

### 2. ¿Por qué 1 Hz?

Porque FastF1 trae telemetría irregular y necesito una rejilla temporal estable. 1 Hz reduce ruido y coste, y encaja con un target a 1 segundo.

Si te aprietan:

> A más frecuencia tendría más filas y más coste, pero no necesariamente más señal útil para un horizonte de 1 segundo. A menos frecuencia perdería frenadas y cambios de ritmo.

### 3. ¿Por qué el target es distancia recorrida y no velocidad?

La distancia recorrida en el siguiente segundo resume la dinámica longitudinal real: velocidad, aceleración, frenada y salida de curva. Es una magnitud física interpretable en metros.

Si te aprietan:

> Velocidad sería más directa, pero también más trivial. `y_delta_d_1s` obliga al modelo a aprender el efecto conjunto del estado actual sobre el desplazamiento inmediato.

### 4. ¿Por qué solo vueltas limpias?

Porque el objetivo actual es modelar ritmo normal de carrera. Pit stops, banderas o vueltas eliminadas introducen regímenes distintos.

Si te aprietan:

> No digo que esas vueltas no sean interesantes. Digo que son otro problema: habría que modelarlas como casos especiales o entrenar un sistema con etiquetas de contexto.

### 5. ¿Por qué split por `LapUID`?

Porque la unidad natural es la vuelta. Las muestras dentro de una vuelta son muy parecidas entre sí; dividir por filas generaría leakage.

Si te aprietan:

> `LapUID` evita que una misma vuelta aparezca a la vez en train y test. El modelo se evalúa sobre vueltas no vistas, no sobre puntos vecinos de una vuelta ya vista.

### 6. ¿Qué es `GroupKFold`?

Es validación cruzada donde el grupo es `LapUID`. Cada fold deja vueltas completas fuera para validación.

Si te aprietan:

> No elijo el mejor fold. Uso los folds para estimar el rendimiento medio del modelo. El entrenamiento final usa el train completo recortado, no el "mejor grupo".

### 7. ¿Por qué entrenas varias veces?

Porque CV y Optuna no crean el modelo final: sirven para medir y ajustar. Después entreno el modelo final con el train disponible.

Si te aprietan:

> CV estima generalización. Optuna busca hiperparámetros. El entrenamiento final crea los `.joblib` que usa el resto del pipeline.

### 8. ¿Qué aporta TSFEL?

TSFEL extrae estadísticos de ventanas temporales. Aporta información de forma, dispersión y distribución que no siempre capturan las features físicas simples.

Si te aprietan:

> Uso el dominio estadístico porque con 1 Hz y ventanas de 5 muestras el dominio espectral tiene poco sentido y aumenta mucho la dimensionalidad.

### 9. ¿Por qué seleccionas features TSFEL?

Porque TSFEL genera muchas columnas redundantes. Primero filtro por utilidad con mutual information y luego reduzco redundancia con correlación.

Si te aprietan:

> MI mide relación con el target, correlación mide redundancia entre features. Uso ambas porque resuelven problemas distintos.

### 10. ¿Qué modelos comparas?

Comparo regresión lineal, árbol de decisión, Random Forest, HistGradientBoosting, XGBoost y LightGBM.

Si te aprietan:

> Linear Regression y Decision Tree son baselines simples. Random Forest y boosting son modelos tabulares más fuertes para relaciones no lineales.

### 11. ¿Qué hace Optuna?

Prueba combinaciones de hiperparámetros y las evalúa con GroupKFold. Minimiza el RMSE medio de validación.

Si te aprietan:

> Optuna no busca el mejor conjunto de vueltas. Las vueltas de CV están fijadas por el muestreo y la seed. Optuna busca parámetros.

### 12. ¿Cómo defines anomalía?

Una anomalía es una muestra con residual alto: `abs(y_true - y_pred)`.

Si te aprietan:

> No afirmo que sea fallo mecánico ni error de piloto. Afirmo que el comportamiento se aleja de lo que el modelo esperaba según la telemetría aprendida.

### 13. ¿Por qué el umbral sale de train?

Para no contaminar la decisión con test. El percentil se calcula sobre residuos de train y después se aplica al resto.

Si te aprietan:

> Si calculo el umbral con todo el dataset, el criterio ya ha visto los datos que quiero evaluar. Eso debilita la validación.

### 14. ¿Qué aporta SHAP?

SHAP explica qué features empujan la predicción del modelo para muestras concretas y para una muestra global.

Si te aprietan:

> SHAP explica el output del modelo, no prueba causalidad física. Si SHAP señala `Speed` o `Throttle`, digo que influyen en la predicción, no que causen una anomalía real por sí solas.

### 15. ¿Por qué Streamlit?

Porque necesito una interfaz rápida para inspeccionar artefactos, métricas, anomalías y explicabilidad sin montar una aplicación web compleja.

Si te aprietan:

> El dashboard no entrena ni recalcula. Consume parquet y JSON ya generados, así que mantiene separada la parte experimental de la parte visual.

## Preguntas trampa

### 16. Si el split usa `shuffle=True`, ¿puedes decir que predices temporadas futuras?

No. Con el split actual puedo decir que predigo vueltas no vistas, no carreras futuras.

Respuesta buena:

> La validación evita leakage por vuelta, pero no es temporal estricta. Una mejora futura sería entrenar con años anteriores y testear en un año posterior.

### 17. Si no tienes etiquetas reales de anomalía, ¿cómo sabes que las anomalías son correctas?

No puedo validarlas como clasificación supervisada. Valido el modelo de predicción con MAE/RMSE/R2 y uso el residual como criterio operativo de rareza.

Respuesta buena:

> La anomalía significa "alto error respecto al modelo", no "evento real etiquetado". Por eso inspecciono telemetría y SHAP, y lo presento como detección no supervisada basada en residual.

### 18. ¿El percentil 99 garantiza que el 1% de muestras serán anómalas?

No. Garantiza que el umbral es el percentil 99 de los residuos de train. Al aplicarlo sobre test o sobre todo el histórico, la tasa puede cambiar.

Respuesta buena:

> Si el dataset evaluado tiene distribución distinta, puede salir más o menos del 1%. Eso precisamente puede indicar zonas o contextos donde el modelo se equivoca más.

### 19. ¿Por qué escalas todos los modelos si los árboles no lo necesitan?

Por consistencia del pipeline actual. Los árboles no lo necesitan, pero el escalado no cambia el orden de una feature y no rompe sus splits.

Respuesta buena:

> Es una simplificación de implementación. Una mejora sería aplicar scaler solo a modelos sensibles a escala, como Linear Regression.

### 20. ¿Por qué no usas LSTM o Transformer si son series temporales?

Porque el objetivo del TFG prioriza un pipeline reproducible y defendible con modelos tabulares clásicos. Además, el target a 1 segundo y las ventanas rolling/TSFEL convierten el problema en regresión tabular con contexto temporal.

Respuesta buena:

> Una LSTM sería una línea futura. Antes necesito un baseline sólido, trazable y fácil de auditar.

### 21. ¿TSFEL puede estar usando información futura?

La intención del pipeline es alinear TSFEL por ventana temporal dentro de vuelta y mantener coherencia con `SampleInLap`. Si me preguntan por leakage, debo distinguir entre target futuro y features de contexto.

Respuesta buena:

> El target sí mira un segundo al futuro porque eso es lo que se predice. Las features deben representar información disponible en el instante o en una ventana pasada. Si una configuración TSFEL usara ventanas centradas o futuras, sería leakage y habría que corregirlo.

### 22. ¿Elegís el mejor modelo por CV antes o después de Optuna?

En el pipeline actual, el mejor modelo se selecciona por RMSE medio de GroupKFold si `run_cv=True`. Optuna aporta mejores parámetros para los modelos optimizables que luego se entrenan al final.

Respuesta buena:

> Es defendible como primera versión, pero tiene una mejora clara: seleccionar el mejor modelo usando resultados tuneados de Optuna o una validación final homogénea. Lo tengo identificado como deuda metodológica.

### 23. ¿Si bajas filas y trials para iterar, el resultado final es definitivo?

No. La configuración reducida sirve para tener una iteración reproducible a tiempo. No la vendería como el experimento final cerrado.

Respuesta buena:

> Es una pasada de validación operativa. Mantiene split por vuelta, CV y Optuna, pero reduce coste. Para la memoria final conviene repetir con más filas y más trials si el tiempo lo permite.

### 24. ¿Por qué el umbral de anomalía es global y no por curva, GP o velocidad?

Porque es una primera regla simple y trazable. La limitación es que el error esperado puede variar según contexto.

Respuesta buena:

> Un umbral contextual por velocidad, sector o tipo de curva podría ser mejor. Empecé con un umbral global porque se explica bien y evita añadir reglas difíciles de justificar sin etiquetas.

### 25. ¿Por qué Random Forest tarda tanto si solo es un baseline?

Porque un Random Forest entrena muchos árboles y cada fold/trial repite ese coste. En CV y Optuna el coste se multiplica.

Respuesta buena:

> Por eso reduje `n_estimators` en la iteración rápida. Para defensa me interesa comparar RF, pero no necesito sobredimensionarlo si LightGBM o XGBoost dan mejor coste-rendimiento.

### 26. ¿Qué pasa si LightGBM gana por poco a RandomForest?

Elegiría por RMSE medio y coste de inferencia, no solo por tradición. Si gana por poco y es mucho más rápido, LightGBM es una buena elección.

Respuesta buena:

> Miraría también MAE, RMSE, estabilidad por folds y tiempo. No basta con una diferencia mínima en una sola métrica.

### 27. ¿Puedes afirmar que una anomalía detectada corresponde a un fallo de conducción?

No. Puedo afirmar que el modelo encontró una discrepancia alta entre predicción y realidad.

Respuesta buena:

> Para hablar de fallo de conducción necesitaría etiquetas, vídeo, contexto de carrera o reglas expertas. Mi sistema detecta candidatos para inspección.

### 28. ¿Por qué no entrenas con todas las filas si tienes 9.28M?

Porque el coste local sube mucho y el TFG necesita iteraciones reproducibles. El pipeline permite recortar por vueltas completas sin romper la metodología.

Respuesta buena:

> No corto filas sueltas. Muestreo vueltas completas y mantengo representación por año. Así reduzco coste sin introducir leakage por mitad de vuelta.

### 29. ¿Qué significa que el parquet esté ordenado si entrenas modelos tabulares?

Para el modelo tabular el orden físico importa poco, pero para construir features temporales sí importa. Necesito preservar `SampleInLap` dentro de cada vuelta.

Respuesta buena:

> Verifiqué que cada `LapUID` queda contiguo y que `SampleInLap` no retrocede dentro de vuelta. Eso protege TSFEL, inspección y carga por vueltas.

### 30. ¿Por qué usar Parquet y no CSV?

Parquet conserva tipos, comprime mejor y permite leer columnas concretas. Para 9M de filas, CSV penaliza lectura, disco y memoria.

Respuesta buena:

> Además escribo por bloques y con fichero temporal para no corromper el artefacto final si el proceso falla.

## Preguntas que te pueden hacer si miran el código

### 31. ¿Dónde se define el target?

En `src/data/features.py`, función `anadir_columna_objetivo`.

Respuesta oral:

> Se calcula como diferencia futura de `Distance`: distancia dentro de 1 segundo menos distancia actual.

### 32. ¿Dónde se evita partir vueltas entre train y test?

En `src/train/data_loading.py`, función `dividir_por_vuelta`.

Respuesta oral:

> Primero extraigo `LapUID` únicos y hago split sobre vueltas, no sobre filas.

### 33. ¿Dónde está GroupKFold?

En `src/train/cross_validation.py`, función `validar_con_group_kfold`.

Respuesta oral:

> La variable `groups` es `cv_data["LapUID"]`.

### 34. ¿Dónde está Optuna?

En `src/train/hyperparameter_search.py`, función `ejecutar_optuna`.

Respuesta oral:

> Cada objective crea un `GroupKFold` y devuelve el RMSE medio.

### 35. ¿Dónde se calcula el score de anomalía?

En `src/train/detect_anomalies.py`, función `construir_resultados_puntuacion`.

Respuesta oral:

> El score principal es el error absoluto entre `y_true` y `y_hat`.

### 36. ¿Dónde se calcula SHAP?

En `src/train/explain_model.py`, función `ejecutar_explicabilidad`.

Respuesta oral:

> SHAP se calcula offline para una muestra global y top anomalías, no en Streamlit.

### 37. ¿Dónde se guardan artefactos?

En `data/artifacts/`.

Respuesta oral:

> Modelos en `data/artifacts/models/`, métricas en `model_results.*`, CV en `cv_results.csv`, anomalías en `data/artifacts/anomaly/` y SHAP en `data/artifacts/explainability/`.

## Respuestas cortas para momentos de presión

### Si te dicen: "Esto no detecta anomalías reales"

> Correcto: no tengo etiquetas reales. Detecto desviaciones respecto al modelo predictivo. Por eso lo llamo detección de candidatos a anomalía basada en residual.

### Si te dicen: "Esto puede tener leakage"

> El riesgo principal sería partir una vuelta entre train y test o usar features futuras. El split por `LapUID` evita lo primero. Para lo segundo, las features temporales deben construirse con contexto disponible; si una ventana usara futuro, sería una corrección metodológica prioritaria.

### Si te dicen: "Has bajado la configuración"

> Sí. Bajé filas, árboles y trials para obtener una iteración completa reproducible antes de la defensa. La metodología no cambia: siguen existiendo split por vuelta, CV, Optuna, entrenamiento final y scoring.

### Si te dicen: "¿Qué mejorarías primero?"

> Haría una validación temporal por año, guardaría folds detallados de CV y seleccionaría el mejor modelo usando resultados tuneados de Optuna. Después calibraría el umbral de anomalía por contexto.

### Si te dicen: "¿Qué parte defenderías como más sólida?"

> La trazabilidad del pipeline: fases separadas, artefactos persistidos, split por vuelta completa y dataset final verificable.

### Si te dicen: "¿Qué parte defenderías con más cautela?"

> La interpretación de anomalías. Sin etiquetas, el residual alto es una señal estadística, no una verdad física.

## Cierre oral de 30 segundos

> El proyecto construye un pipeline reproducible de telemetría F1 a 1 Hz. Predice la distancia recorrida en el siguiente segundo usando features físicas, rolling y TSFEL. Valido por vueltas completas con `LapUID` para evitar leakage entre muestras de una misma vuelta. Después comparo modelos, optimizo hiperparámetros con Optuna y uso el residual como score de anomalía. Las anomalías no son fallos etiquetados; son desviaciones respecto al comportamiento esperado por el modelo, que después inspecciono con telemetría y SHAP.
