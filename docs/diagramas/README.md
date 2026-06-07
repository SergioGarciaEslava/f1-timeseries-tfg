# Diagramas del TFG (D2)

Diagramas estructurales y de flujo de la memoria del TFG: sistema de detección de
anomalías en telemetría de Fórmula 1 (pipeline ML offline en Python + dashboard React).

Todos los ficheros son código fuente `.d2`. No se incluyen SVG: se compilan aparte.

## Compilación

Comando común para todos los diagramas (layout ELK, recomendado para minimizar cruces):

```bash
d2 --layout elk NN_nombre.d2 NN_nombre.svg
```

La primera línea de cada `.d2` incluye su comando concreto. Todos los diagramas activos
compilan con `d2 v0.7.1` y `--layout elk`.

## Convenciones visuales

La memoria de referencia usa diagramas sobrios: colores pastel, cajas redondeadas,
bordes finos, flechas simples y diagramas de secuencia para explicar casos de uso.
Los diagramas principales siguen esa línea:

- **Actor** — azul claro.
- **Interfaz / proceso de entrada** — amarillo claro.
- **Lógica interna / módulo Python o React** — verde claro.
- **Fuente externa** — violeta claro.
- **Artefacto / fichero** — gris claro.
- **Riesgo, test o frontera metodológica** — rojo claro.

Los diagramas de secuencia `09a`, `09b` y `09c` sustituyen a una explicación larga
de casos de uso, igual que en la memoria de Javier Santos.

## Índice de diagramas activos

| Fichero | Cap. destino | Qué muestra |
|---|---|---|
| `01_vista_global.d2` | 1.3.1 | Vista global narrativa: fuentes → pipeline offline → JSONs → dashboard → usuario. |
| `02_familias_tsfel.d2` | 2.3 | Familias TSFEL consideradas (statistical / temporal / spectral); solo se usa `statistical`. |
| `03_seleccion_caracteristicas.d2` | 2.4 | Selección TSFEL **solo sobre vueltas de train**: limpieza → imputación (mediana) → MI → correlación → top 30. |
| `04_groupkfold.d2` | 2.7 | Validación por vueltas enteras agrupadas por `LapUID`. |
| `05_data_leakage.d2` | 2.7 | Data leakage: vuelta partida entre splits (mal) vs vuelta entera a un solo split (bien). |
| `06_cinco_fases.d2` | 3.2 | Bloques metodológicos del proyecto con el resultado de cada uno. |
| `09_casos_de_uso.d2` | 4.7 | Índice de casos de uso y enlace conceptual a las secuencias. |
| `09a_secuencia_pipeline_offline.d2` | 4.7 | Secuencia de ejecución del pipeline offline. |
| `09b_secuencia_exportacion_react.d2` | 4.7 | Secuencia de exportación de artefactos para React. |
| `09c_secuencia_exploracion_anomalia.d2` | 4.7 | Secuencia de exploración de una anomalía en el dashboard. |
| `10_arquitectura_general.d2` | 5.2 | Arquitectura formal: subsistema ML desacoplado del frontend vía JSONs como contrato. |
| `11_pipeline_datos.d2` | 5.3 | Pipeline de datos: remuestreo 1 Hz, limpieza, target `y_delta_d_1s`, raw → base → final. |
| `12_entrenamiento_validacion.d2` | 5.4 | Entrenamiento y validación: split por `LapUID`, folds temporales expansivos, Optuna (TPE), holdout. |
| `13_deteccion_anomalias.d2` | 5.5 | Detección de anomalías: `prediction_error = y_hat - y_true` → score absoluto → umbrales train → severidad. |
| `14_explicabilidad_shap.d2` | 5.6 | Explicabilidad SHAP offline (Tree/Linear según modelo): contribución a la predicción, global + local. |
| `15a_artefactos_pipeline.d2` | 5.7 | Artefactos del pipeline ML (datasets, selección, entrenamiento, modelos, evaluación, anomalías, SHAP). |
| `15b_artefactos_dashboard.d2` | 5.7 | Artefactos del dashboard: `global_state.json`, `laps_index.json`, `lap_<LapUID>.json` (con predicciones/scores). |
| `16a_componentes_react.d2` | 5.8 | Jerarquía de componentes React (App → DashboardLayout → componentes). |
| `16b_flujo_estado_react.d2` | 5.8 | Flujo de datos y estado React: carga HTTP estática de JSONs y cursor sincronizado. |

## Mapeo del capítulo 5 (Diseño de la solución)

Cada apartado del capítulo 5 con marca "meter diagrama" tiene asignado un diagrama existente:

| Apartado | Diagrama(s) asignado(s) |
|---|---|
| 5.2 Arquitectura general del sistema | `10_arquitectura_general.d2` (apertura narrativa opcional: `01_vista_global.d2`) |
| 5.3 Diseño del pipeline de datos | `11_pipeline_datos.d2` |
| 5.4 Diseño del entrenamiento y validación | `12_entrenamiento_validacion.d2` |
| 5.5 Diseño de la detección de anomalías | `13_deteccion_anomalias.d2` |
| 5.6 Diseño de la explicabilidad | `14_explicabilidad_shap.d2` |
| 5.7 Diseño de datos y artefactos | `15a_artefactos_pipeline.d2` + `15b_artefactos_dashboard.d2` |
| 5.8 Diseño del frontend | `16a_componentes_react.d2` + `16b_flujo_estado_react.d2` |

## Mapeo del capítulo 4 (Casos de uso)

| Apartado | Diagrama(s) asignado(s) |
|---|---|
| 4.7 Casos de uso | `09_casos_de_uso.d2` |
| 4.7.1 Ejecución del pipeline | `09a_secuencia_pipeline_offline.d2` |
| 4.7.2 Exportación para frontend | `09b_secuencia_exportacion_react.d2` |
| 4.7.3 Exploración de anomalías | `09c_secuencia_exploracion_anomalia.d2` |

## Diagramas divididos

Para evitar cajas densas y cruces de flechas, dos diagramas del enunciado se dividieron en dos ficheros cada uno:

- **15 (modelo de datos/artefactos)** → `15a_artefactos_pipeline.d2` (parquet del pipeline) y `15b_artefactos_dashboard.d2` (JSONs del dashboard).
- **16 (componentes React)** → `16a_componentes_react.d2` (jerarquía de componentes) y `16b_flujo_estado_react.d2` (flujo de datos, estado e interacción sincronizada).

## Diagramas descartados

En `descartados/` se conservan (no se borran) los diagramas redundantes con otros más completos:

- `descartados/07_actores.d2` — redundante con `09_casos_de_uso.d2` (que ya muestra los actores).
- `descartados/08_flujo_informacion.d2` — solapa con `01_vista_global.d2` y `10_arquitectura_general.d2`.
