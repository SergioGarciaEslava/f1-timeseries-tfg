---
title: "Auditoria del proceso de seleccion de features TSFEL"
tags: [tsfel, feature-selection, auditoria, bugs, mejora]
status: draft
created: 2026-05-03
---

## Contexto

Auditoria sistematica del pipeline de seleccion de variables TSFEL (`src/data/feature_selection.py`)
y su integracion con el entrenamiento (`src/train/data_loading.py`) y la construccion del dataset final
(`src/data/build_final_dataset.py`). Se analizan bugs, problemas de diseno y oportunidades de mejora.

---

## 1. BUG: el entrenamiento ignora 21 de las 30 features TSFEL seleccionadas

### Ubicacion

`src/train/data_loading.py:142`

### Descripcion

La funcion `obtener_columnas_entrenamiento()` decide que columnas TSFEL usar durante
el entrenamiento. Para ello:

1. Carga el fichero de ranking `tsfel_feature_ranking.csv` (104 features ordenadas por MI).
2. Toma el **top 30 por MI** como conjunto `selected_tsfel` (linea 142).
3. Itera sobre las columnas del dataset final y conserva solo las TSFEL que esten en ese top-30.

**El problema**: el dataset final solo contiene las 30 features que sobrevivieron al filtro
greedy MI+correlacion (`selected_tsfel_features.json`). La interseccion entre el top-30-por-MI
y las 30-seleccionadas es de solo 9 features.

### Evidencia

```text
Top 30 by MI (ranking):           30
Selected (MI + correlation):      30
Intersection (usadas en train):    9
Features seleccionadas IGNORADAS: 21
```

Las 21 features que el proceso de seleccion considero utiles (pasaron el filtro de
correlacion) son descartadas en entrenamiento porque su MI no esta entre los 30 mas altos
del ranking completo.

### Lista de features afectadas

| Feature | Rank MI | MI |
|---------|---------|-----|
| `Acceleration_Mean` | 31 | 0.5394 |
| `Throttle_ECDF Percentile_1` | 36 | 0.4626 |
| `Throttle_Interquartile range` | 37 | 0.4586 |
| `Throttle_Entropy` | 38 | 0.4417 |
| `Throttle_Kurtosis` | 39 | 0.4344 |
| `RPM_Variance` | 40 | 0.4230 |
| `Acceleration_Average power` | 43 | 0.4201 |
| `Acceleration_Interquartile range` | 47 | 0.4125 |
| `RPM_Median` | 48 | 0.4070 |
| `Acceleration_Median absolute deviation` | 51 | 0.3777 |
| `RPM_ECDF Percentile_1` | 52 | 0.3526 |
| `Acceleration_Histogram mode` | 53 | 0.3503 |
| `Speed_Standard deviation` | 54 | 0.3366 |
| `RPM_Histogram mode` | 58 | 0.3170 |
| `Throttle_ECDF Percentile Count_0` | 59 | 0.3158 |
| `Acceleration_ECDF Percentile_1` | 61 | 0.2940 |
| `RPM_Interquartile range` | 62 | 0.2849 |
| `Throttle_Max` | 63 | 0.2794 |
| `RPM_Max` | 64 | 0.2765 |
| `AngleChange_Root mean square` | 65 | 0.2718 |
| `Throttle_Median absolute deviation` | 70 | 0.2536 |

### Causa raiz

`cargar_nombres_tsfel_clasificados()` en `data_loading.py:54-69` devuelve el ranking (104
features) en lugar de la lista seleccionada. Esto fuerza a `obtener_columnas_entrenamiento()`
a reconstruir un top-N desde cero, perdiendo la informacion del filtro de correlacion.

### Fix propuesto

`obtener_columnas_entrenamiento()` deberia usar directamente `selected_tsfel_features.json`
como fuente de verdad, no reconstruir el top-N desde el ranking. Alternativamente, modificar
`cargar_nombres_tsfel_clasificados()` para que devuelva las features seleccionadas cuando
exista el fichero JSON.

---

## 2. Dataset final desfasado respecto a la seleccion de features

### Evidencia

```text
final_dataset.parquet           -> 28 marzo 2026
selected_tsfel_features.json    -> 2 mayo 2026
```

El dataset final se construyo con una seleccion de features anterior. Contiene 55 columnas
TSFEL, de las cuales solo 19 coinciden con la seleccion actual. Las 11 restantes de las 30
seleccionadas no estan presentes.

### Features seleccionadas que FALTAN en el dataset final

- `Speed_Max`
- `Throttle_Root mean square`
- `Throttle_Min`
- `Speed_Average power`
- `Throttle_Standard deviation`
- `Acceleration_Peak to peak distance`
- `RPM_Variance`
- `Acceleration_Average power`
- `RPM_Median`
- `Speed_Standard deviation`
- `AngleChange_Root mean square`

### Causa

`run_build_final_phase = False` en `config.py`. La fase 4 no se ejecuto tras la ultima
seleccion de features.

### Accion necesaria

Activar `run_build_final_phase = True` y re-ejecutar el pipeline. Despues sera necesario
re-entrenar los modelos.

---

## 3. `min_mutual_info = 0.0005` nunca filtra nada

### Ubicacion

`src/config/config.py:345`

### Descripcion

El umbral `min_mutual_info` se usa en `seleccionar_por_mi_y_correlacion()` (linea 185) para
descartar features con MI por debajo de ese valor. Con los datos actuales, la MI minima
observada es 0.004, muy por encima de 0.0005. El parametro es inerte.

### Distribucion real de MI (ejecucion del 2-mayo-2026)

| Estadistico | Valor |
|-------------|-------|
| min | 0.004 |
| p25 | 0.221 |
| p50 | 0.353 |
| p75 | 0.585 |
| max | 0.956 |

### Recomendacion

- Subir a un valor que tenga efecto real, por ejemplo 0.01 o 0.05.
- O mejor: usar un umbral basado en percentil (ej. descartar el 5% inferior de MI).
- O usar un test de permutacion para determinar significacion estadistica del MI.

---

## 4. Alta correlacion residual entre las features seleccionadas

### Ubicacion

`src/config/config.py:343` (`correlation_threshold = 0.90`) y
`src/data/feature_selection.py:201-221` (algoritmo greedy).

### Evidencia

Del resumen de la ultima ejecucion:

```text
Pares con corr > 0.70 entre las 30 seleccionadas:  47
Pares con corr > 0.80 entre las 30 seleccionadas:  18
Pares con corr > 0.90 entre las 30 seleccionadas:   0
Correlacion maxima entre seleccionadas: 0.887  (Speed_Max vs Speed_Average power)
```

Para 30 features, el numero maximo de pares es C(30,2) = 435. Tener 47 pares por encima
de 0.70 (10.8%) y 18 por encima de 0.80 (4.1%) indica que varias features seleccionadas
aportan informacion redundante.

### Por que ocurre

El filtro greedy solo descarta una feature si su correlacion con ALGUNA de las ya
seleccionadas supera 0.90. Pero no evita que dos features seleccionadas tengan correlacion
0.85 entre si: ambas se seleccionan si cada una tiene baja correlacion con las que entraron
antes.

### Recomendacion

- Bajar `correlation_threshold` a 0.80 o 0.85 para ser mas estricto.
- O complementar con un segundo pase de filtrado sobre las seleccionadas.
- O usar VIF (Variance Inflation Factor) como criterio adicional.

---

## 5. Distribucion de features desbalanceada por senal

### Evidencia

De las 30 features seleccionadas:

| Senal | Features | % |
|-------|----------|---|
| Throttle | 12 | 40% |
| Acceleration | 7 | 23% |
| RPM | 7 | 23% |
| Speed | 3 | 10% |
| AngleChange | 1 | 3% |

### Problema

- `Speed` tiene el MI mas alto (0.96 con `Speed_Max`) pero solo 3 features seleccionadas.
  Esto es porque muchas features de Speed tienen correlacion > 0.90 entre si (ej.
  `Speed_Absolute energy` y `Speed_Average power` son identicas, corr=1.0) y son eliminadas
  por el filtro greedy.
- `Throttle` acapara el 40% de las features. Sus estadisticos tienden a estar menos
  correlacionados entre si que los de Speed, lo que favorece que mas features de Throttle
  pasen el filtro.
- `AngleChange` apenas aporta 1 feature porque su MI con el target es bajo en general.

### Implicacion

El modelo puede estar sobre-representando la dinamica del acelerador frente a la velocidad
(lineal) o las RPM. Esto no es necesariamente un error (puede reflejar la realidad fisica
de la F1), pero merece atencion consciente.

### Recomendacion

- Forzar un minimo de features por senal (ej. al menos 3 por senal) para garantizar
  representacion.
- O anadir un termino de diversidad por senal al criterio de seleccion.

---

## 6. Sin analisis de estabilidad en la seleccion de features

### Ubicacion

`src/data/feature_selection.py:232` (funcion `ejecutar_seleccion_tsfel`)

### Descripcion

La seleccion se ejecuta una unica vez sobre una muestra de 300 vueltas. No se evalua:

- Si el ranking cambiaria significativamente con otra muestra de 300 vueltas.
- Si las mismas features serian seleccionadas en ejecuciones repetidas.
- Si los valores de MI son estables (los intervalos de confianza de `mutual_info_regression`
  pueden ser amplios con pocas muestras).

### Riesgo

Features con MI marginal pueden entrar o salir de la seleccion segun la muestra aleatoria,
haciendo el proceso no determinista en la practica.

### Recomendacion

- Ejecutar la seleccion N veces con distintas semillas y contar cuantas veces cada feature
  es seleccionada (bootstrap de features).
- Guardar el "soporte" (frecuencia de seleccion) junto al ranking.
- Usar solo features con soporte > 50% o > 80%.

---

## 7. `n_neighbors` de `mutual_info_regression` no es configurable

### Ubicacion

`src/data/feature_selection.py:172-176`

### Descripcion

```python
mi_scores = mutual_info_regression(
    features,
    target,
    random_state=config.train.random_state,
)
```

No se pasa `n_neighbors`. Scikit-learn usa `n_neighbors=3` por defecto. Con 26K filas
esto puede ser aceptable, pero para muestras mas pequenas (ej. si se reduce
`selection_max_laps`) el estimador de MI se vuelve ruidoso.

### Recomendacion

Exponer `n_neighbors` como parametro en `TsfelConfig` y pasarlo explicitamente.

---

## 8. Matching de strings fragil en `_filtrar_configuracion_tsfel_a_variables_seleccionadas`

### Ubicacion

`src/data/features.py:184`

### Descripcion

```python
feature_suffix = column_name.split("_", 1)[1]
```

Esta linea asume que los nombres de senal no contienen guiones bajos. Actualmente es seguro
(`Speed`, `Throttle`, `RPM`, `Acceleration`, `AngleChange`), pero si en el futuro se anade
una senal con underscore en el nombre (ej. `Engine_Temp`), el split producira un sufijo
incorrecto.

### Recomendacion

Usar un separador mas robusto o mantener un mapa explicito de `{columna_tsfel: funcion_tsfel}`
generado dinamicamente desde la configuracion de TSFEL.

---

## Resumen de acciones recomendadas

| Prioridad | Accion | Ubicacion |
|-----------|--------|-----------|
| **P0** | Fix: usar `selected_tsfel_features.json` en entrenamiento, no el ranking | `data_loading.py:142` |
| **P0** | Reconstruir `final_dataset.parquet` con la seleccion actual | Activar `run_build_final_phase` |
| **P1** | Ajustar `min_mutual_info` a un valor efectivo (~0.01 o percentil) | `config.py:345` |
| **P1** | Anadir analisis de estabilidad (bootstrap de seleccion) | `feature_selection.py:232` |
| **P2** | Bajar `correlation_threshold` o anadir VIF | `config.py:343` |
| **P2** | Considerar cuotas minimas de features por senal | `feature_selection.py:201` |
| **P3** | Hacer `n_neighbors` configurable | `config.py:329` + `feature_selection.py:172` |
| **P3** | Robustecer el parsing de nombres TSFEL | `features.py:184` |

---

## Notas

- Los tests actuales (`tests/test_feature_selection.py`) solo cubren el muestreo de vueltas,
  no la logica de seleccion MI+correlacion ni la integracion con entrenamiento.
- Los artefacts de la ejecucion del 2-mayo-2026 (`feature_selection_summary.json`,
  `tsfel_feature_ranking.csv`, `selected_tsfel_features.json`) estan en
  `data/artifacts/feature_selection/`.
- Los valores concretos de MI y correlacion citados corresponden a esa ejecucion con
  parametros: `window_seconds=5`, `step=1`, `max_features=30`, `corr_threshold=0.90`,
  `min_mi=0.0005`, `selection_max_laps=300`.
