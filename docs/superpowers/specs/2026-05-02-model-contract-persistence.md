# Model Contract Persistence - Spec

## Contexto

`src/train/train_baseline.py` entrena los modelos baseline, calcula métricas y dispara la detección de anomalías. Hoy persiste los modelos (`*.joblib`) y el scaler (`linear_scaler.joblib`, aplicado en realidad a todos los modelos), pero no persiste el **contrato** de la matriz de features que vio el modelo:

- el orden exacto de columnas tras `pd.get_dummies`;
- las categorías usadas para el one-hot encoding;
- las columnas seleccionadas pre-encoding;
- las columnas explícitamente descartadas;
- la versión del modelo activo (qué modelo se considera "el bueno").

Mientras todo se ejecuta dentro de `ejecutar_entrenamiento`, este contrato vive en memoria (`x_train.columns`, las categorías de `codificar_categoricas`) y `puntuar_dataset_completo` lo recibe por argumento. En cuanto la fase de explicabilidad se separe, ese contrato deja de estar disponible y reconstruir la matriz se vuelve frágil.

Esta spec persiste el contrato como artefacto reproducible. Es prerrequisito de la spec de SHAP. No introduce cambios funcionales.

## Cambios concretos

### 1. Artefacto `feature_columns.json`

Ruta:

```text
data/artifacts/models/feature_columns.json
```

Estructura:

```json
{
  "target_column": "y_delta_d_1s",
  "training_columns": ["Speed", "RPM", "Throttle", "..."],
  "categorical_columns": ["GP", "Driver", "Team", "Compound", "FreshTyre"],
  "categorical_categories": {
    "GP": ["Bahrain", "Imola", "..."],
    "Driver": ["VER", "HAM", "..."],
    "Team": ["..."],
    "Compound": ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"],
    "FreshTyre": ["True", "False"]
  },
  "encoded_feature_order": ["Speed", "RPM", "...", "GP_Bahrain", "GP_Imola", "..."],
  "drop_columns": ["LapUID", "y_delta_d_1s"],
  "preprocessing_drop_columns": ["Time", "SessionTime", "Date"]
}
```

- `training_columns`: salida de `obtener_columnas_entrenamiento()`, columnas leídas del dataset final antes del encoding.
- `categorical_columns`: las que existan en `train_data` de `CATEGORICAL_COLUMNS`.
- `categorical_categories`: para cada categórica, las **categorías efectivas usadas por `codificar_categoricas`**, es decir la unión de las categorías observadas en train + test (`Index(train_vals.unique()).union(Index(test_vals.unique()))`). Es lo que el modelo realmente vio como espacio OHE; persistirlas tal cual permite reproducir la misma matriz post-OHE en scoring/SHAP sin depender de los datos en memoria.
- `encoded_feature_order`: lista exacta `x_train.columns.tolist()` tras `preparar_variables` (post-OHE). Es la firma de la matriz que vio cada modelo.
- `drop_columns`: lo que `preparar_variables` saca antes de devolver features (`LapUID`, target).
- `preprocessing_drop_columns`: lo que `normalizar_tabla` no toca pero conviene dejar declarado (`Time`, `SessionTime`, `Date`). Documental.

Se escribe una sola vez por ejecución de entrenamiento, junto a los modelos.

### 2. Artefacto `model_metadata.json`

Ruta:

```text
data/artifacts/models/model_metadata.json
```

Estructura:

```json
{
  "best_model_name": "XGBoost",
  "best_model_metric": "RMSE",
  "best_model_metric_value": 1.234,
  "scaler_file": "data/artifacts/models/linear_scaler.joblib",
  "scaler_applied_to": "all_models",
  "models": [
    { "name": "LinearRegression", "file": "...", "RMSE": 5.2, "MAE": 3.1, "R2": 0.42 },
    { "name": "XGBoost", "file": "...", "RMSE": 1.2, "MAE": 0.8, "R2": 0.95 }
  ],
  "training_rows": 400273,
  "training_years": [2021, 2022, 2023, 2024, 2025],
  "created_at": "2026-05-02T00:00:00"
}
```

- `best_model_name` se elige por menor `RMSE` (mismo criterio que ya usa `_ejecutar_deteccion_anomalias`).
- `scaler_applied_to: "all_models"` documenta que el `linear_scaler.joblib`, pese a su nombre, se aplica a todos los modelos del baseline. Se mantiene el nombre del fichero para no romper el código existente de carga.

### 3. Función nueva en `src/train/preprocessing.py`

```python
def construir_contrato_features(
    train_data: pd.DataFrame,
    encoded_train: pd.DataFrame,
) -> dict[str, Any]:
    ...
```

Devuelve el dict serializable a `feature_columns.json`. Se llama desde `ejecutar_entrenamiento` justo después de `preparar_variables`, antes del bucle de modelos.

### 4. Función nueva en `src/train/preprocessing.py`

```python
def reconstruir_matriz_features(
    raw: pd.DataFrame,
    contrato: dict[str, Any],
) -> pd.DataFrame:
    ...
```

Toma un DataFrame con columnas crudas (`training_columns`) y devuelve la matriz post-OHE alineada a `encoded_feature_order`. Centraliza la lógica para que SHAP, scoring y cualquier reuso futuro consuman el mismo punto.

Implementación: aplica `normalizar_tabla`, fija categorías con `pd.Categorical(..., categories=contrato["categorical_categories"][col])`, hace `pd.get_dummies` con `dtype=np.int8`, reindexa a `encoded_feature_order` con `fill_value=0`.

`detect_anomalies.puntuar_dataset_completo` puede empezar a usar esta función sin cambiar comportamiento. Si tocar `detect_anomalies` infla el alcance, se deja como punto de migración futuro y la spec se cumple solo escribiendo el contrato.

### 5. Test de equivalencia

`tests/test_model_contract.py` (nuevo).

- cargar `XGBoost.joblib` (o el modelo apuntado en `model_metadata.json` como `best`);
- cargar `test_predictions.parquet`;
- elegir 50 filas aleatorias por `LapUID` + `SampleInLap`;
- cargar las mismas filas crudas desde `final_dataset.parquet`;
- pasar por `reconstruir_matriz_features` con `feature_columns.json`;
- aplicar `linear_scaler.joblib`;
- ejecutar `model.predict`;
- comparar contra `y_pred_XGBoost` de `test_predictions.parquet` con `np.allclose(..., atol=1e-4)`.

Si el test falla, la matriz reconstruida no coincide con la original y SHAP no se puede confiar. Este test es la garantía mínima antes de la spec 3.

El test se marca como integración: requiere que el pipeline se haya ejecutado al menos una vez. Skip explícito si los artefactos no existen.

## Artefactos afectados

| Artefacto | Estado |
|---|---|
| `data/artifacts/models/feature_columns.json` | nuevo |
| `data/artifacts/models/model_metadata.json` | nuevo |
| `data/artifacts/models/*.joblib` | sin cambios |
| `data/artifacts/models/linear_scaler.joblib` | sin cambios |

## Cambios en código

- `src/train/preprocessing.py`: `construir_contrato_features`, `reconstruir_matriz_features`.
- `src/train/train_baseline.py`: persistir `feature_columns.json` y `model_metadata.json` antes/después del bucle de modelos. Crear `data/artifacts/models/` con `asegurar_directorios` (ya se hace).
- `tests/test_model_contract.py`: nuevo, integración.

No se toca:

- `detect_anomalies.py` (la migración a `reconstruir_matriz_features` queda fuera de alcance).
- `evaluate_models.py`.
- pipeline principal ni `config.py`.

## Tests

- Unit `tests/test_preprocessing.py` (extender o nuevo):
  - `construir_contrato_features` produce `encoded_feature_order` igual a `encoded_train.columns.tolist()`.
  - `categorical_categories` contiene exactamente las categorías efectivas usadas por `codificar_categoricas` (unión train + test) para cada columna categórica presente.
  - `reconstruir_matriz_features` aplicado al mismo `train_data` original devuelve un DataFrame con las mismas columnas y orden que el `encoded_train` que vio el modelo.
  - `reconstruir_matriz_features` con un DataFrame que tiene categorías nuevas no rompe (las desconocidas se descartan; el OHE queda en 0 para esas filas en las categorías conocidas).
- Integración `tests/test_model_contract.py`:
  - el predict reconstruido coincide con `test_predictions.parquet` para el modelo declarado como `best_model_name`.

## Criterios de aceptación

- Tras ejecutar la fase de entrenamiento (`config.pipeline.run_train_phase = True`) existen `feature_columns.json` y `model_metadata.json` en `data/artifacts/models/`.
- `feature_columns.json` contiene `encoded_feature_order` igual a las columnas que recibió el modelo en entrenamiento.
- `model_metadata.json` declara correctamente `best_model_name` por menor RMSE.
- `reconstruir_matriz_features` está disponible y cubierto por tests unitarios.
- El test de integración `test_model_contract.py` pasa o se skipea limpiamente si no hay artefactos.
- `uv run python -m unittest` pasa.
- README documenta los dos artefactos nuevos y su propósito (prerrequisito de SHAP).

## Fuera de alcance

- Migrar `detect_anomalies.puntuar_dataset_completo` a `reconstruir_matriz_features`.
- Empaquetar todo en un `model_pipeline.joblib` con `Pipeline` de scikit-learn.
- Renombrar `linear_scaler.joblib`.
- Cambios metodológicos en entrenamiento, métricas o split.
- SHAP (spec siguiente).
