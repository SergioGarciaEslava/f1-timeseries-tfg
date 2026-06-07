# Delta de requisitos — Dashboard con backend interactivo

## Resumen

Este spec **no rediseña el backend**: el diseño técnico ya existe en
`docs/superpowers/specs/2026-05-24-dynamic-backend-design.md` y su plan de
implementación en `docs/superpowers/plans/2026-05-29-dynamic-backend-completo.md`.

Lo que aquí se especifica es el **impacto en los requisitos del sistema** de pasar
de un dashboard estático a uno con backend FastAPI que permite ejecutar fases del
proceso (cambiar umbral, cambiar modelo activo, re-puntuar y re-entrenar) desde la UI.

Alcance decidido con el usuario (2026-06-03):

- **Capacidades a exponer:** ajustes ligeros (umbral, modelo activo, re-score) **y**
  re-entrenamiento completo. Equivale al plan `dynamic-backend-completo`.
- **NO se exponen** desde la UI: extracción FastF1, construcción del dataset base ni
  selección TSFEL. Esas fases pesadas siguen siendo offline por código.
- **Tratamiento de la memoria:** reescribir los requisitos en conflicto y declarar
  los nuevos. La memoria en Google Docs la actualiza el usuario; aquí se fija el
  contenido del delta y se actualizará `docs/requisitos.md` en consecuencia.

## Principio rector

Cambia la **capa de entrega e interacción**, no el **núcleo metodológico**. El
pipeline ML offline, la reproducibilidad, el split por `LapUID`, el umbral sobre
residuales de train y la cadena de selección de modelo permanecen idénticos. El
backend solo orquesta y sirve sobre los mismos artefactos en disco, que siguen
siendo la única fuente de verdad.

---

## Sección A — Requisitos que se reformulan

No se borran; se reescriben para reflejar la arquitectura nueva. Cada uno mantiene
el espíritu del original donde es posible.

### RF-31 (Carga de datos del dashboard)

- **Antes:** "Cargar datos desde JSONs estáticos pregenerados, sin servidor backend."
  Justificación: "Elimina la dependencia de Python en la máquina del evaluador."
- **Después:** "El dashboard consume los artefactos del pipeline mediante un backend
  local FastAPI por defecto; la exportación estática de JSONs permanece disponible
  como modo de respaldo reproducible."
- **Justificación nueva:** permite navegar las ~104k vueltas bajo demanda en lugar de
  un top-N pre-generado, y habilita los controles interactivos. El modo estático sigue
  existiendo para una demo sin Python.

### RNF-16 (Separación ML / Frontend)

- **Antes:** "Separación completa ML/Frontend: el dashboard nunca ejecuta Python ni
  accede a parquet."
- **Después:** "El pipeline ML offline y el backend interactivo comparten los
  artefactos en disco como única fuente de verdad. El frontend nunca accede a parquet
  directamente: lo hace siempre a través del API REST del backend."
- **Justificación nueva:** se conserva el límite real (el frontend no lee parquet ni
  ejecuta Python), pero se admite un backend intermedio que media el acceso.

### RNF-23 (Configuración por código / sin CLI)

- **Antes:** "Sin interfaz CLI; configuración editada directamente en código."
- **Después:** "Los parámetros operativos (umbral de anomalía, modelo activo) y la
  re-ejecución de las fases de entrenamiento y puntuación se controlan desde el
  dashboard. Los parámetros estructurales del pipeline (extracción, features, TSFEL)
  siguen definiéndose en configuración por código."
- **Justificación nueva:** distingue parámetros operativos (ahora interactivos) de
  parámetros estructurales (siguen en código), en vez de negar toda interacción.

---

## Sección B — Requisitos nuevos que introduce el backend

Para que la memoria sea honesta y completa, las capacidades nuevas deben figurar
como requisitos explícitos. Numeración orientativa (continúa la serie actual).

### Funcionales

| ID | Requisito | Justificación |
|----|-----------|---------------|
| RF-45 | Cambiar el umbral de anomalía (cuantil high y warning) en vivo desde la UI y re-asignar severidades calculando los cuantiles **exclusivamente sobre residuales de train** | Explorar la sensibilidad del detector sin re-ejecutar el pipeline |
| RF-46 | Cambiar el modelo activo entre los 6 entrenados y re-puntuar el dataset completo con ese modelo | Comparar el efecto de cada modelo sobre las anomalías detectadas |
| RF-47 | Lanzar re-entrenamiento completo (CV + Optuna + fit + scoring + SHAP) desde la UI, **deshabilitado por defecto tras un feature flag** (`F1_ENABLE_TRAINING_ENDPOINT`) | Re-entrenar sin tocar código, protegiendo la defensa de re-entrenamientos accidentales |
| RF-48 | Reportar el progreso de tareas largas vía Server-Sent Events, con una sola tarea pesada activa a la vez (409 si hay otra en curso) | Feedback en operaciones de segundos a minutos sin bloquear la UI ni permitir concurrencia peligrosa |

### No funcionales

| ID | Requisito | Justificación |
|----|-----------|---------------|
| RNF-24 | Toda mutación de artefactos desde el backend se escribe a fichero temporal y se promociona de forma atómica (`.tmp` + rename) | Una tarea que falle a medias nunca deja artefactos de la defensa corruptos |
| RNF-25 | El estado de ejecución del servidor es reconstruible desde disco; el backend no persiste estado propio | Reiniciar el servidor siempre reproduce el estado a partir de los artefactos |

---

## Sección C — Lo que NO cambia (declararlo en la memoria)

Estos requisitos permanecen idénticos y conviene afirmarlo explícitamente, porque son
los que sostienen la validez metodológica del TFG:

- **RNF-01** semilla fija `random_state=42` — el re-train desde la UI la respeta, así
  que la reproducibilidad se mantiene.
- **RNF-02 / RNF-03** split por `LapUID` y umbral calculado solo sobre train.
- **RF-01 … RF-30** extracción, feature engineering, TSFEL, entrenamiento, selección
  de modelo, detección de anomalías y explicabilidad: sin cambios.
- La exportación estática (`run_react_export`) sigue siendo una fase válida del
  pipeline y un modo de demo alternativo.

## Riesgo metodológico que el cambio obliga a resolver (precondición técnica)

Hoy `anomaly_scores.parquet` guarda `split="scored"`, no `train`/`test`. Si la UI
recalcula el umbral con la columna actual, los cuantiles se calcularían sobre todo el
dataset y **RF-18 / RNF-03 dejarían de cumplirse** ("umbral solo sobre train").

Por tanto, la **Task 5 del plan** (scoring "split-aware", que marca cada muestra como
`train`/`test`) es **precondición** de exponer RF-45 (cambio de umbral) y RF-46
(cambio de modelo). El orden no es negociable: split-aware primero, controles después.
Esto debe quedar reflejado tanto en el código como en la narrativa de la memoria.

## Impacto en `docs/requisitos.md`

- Reescribir el texto y la justificación de **RF-31, RNF-16, RNF-23**.
- Añadir **RF-45, RF-46, RF-47, RF-48, RNF-24, RNF-25**.
- Actualizar la tabla resumen final: Funcionales 44 → 48, No Funcionales 23 → 25,
  total 90 → 96.
- Añadir, en la sección de detección o reproducibilidad, una nota sobre la
  precondición split-aware.

## Qué queda fuera de este spec

- El diseño y la implementación del backend (ya cubiertos por el spec y el plan de
  mayo de 2026).
- La redacción final en la memoria de Google Docs (la hace el usuario).
- Cualquier exposición de extracción / build / selección TSFEL desde la UI (fuera de
  alcance por decisión explícita).

## Criterios de aceptación de este delta

1. `docs/requisitos.md` reformula RF-31, RNF-16 y RNF-23 con texto y justificación
   nuevos.
2. `docs/requisitos.md` incluye RF-45 a RF-48, RNF-24 y RNF-25.
3. La tabla resumen refleja 48 / 25 / 23 (total 96).
4. Existe una nota explícita sobre la precondición split-aware ligada a RF-18 / RNF-03.
5. El núcleo metodológico (RNF-01/02/03, RF-01…RF-30) figura como no modificado.
