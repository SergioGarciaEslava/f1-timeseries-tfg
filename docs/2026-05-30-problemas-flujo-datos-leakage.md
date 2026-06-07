# Problemas detectados en el flujo de datos y leakage

Fecha: 2026-05-30

Estado: corregido con cambios minimos el 2026-05-30. No se ha ejecutado la suite de tests por peticion explicita del usuario; solo se ha verificado compilacion con `py_compile`.

## Correcciones aplicadas

- `src/data/extraction.py`: eliminado `bfill()` en discretas, eliminado relleno bidireccional de `X`/`Y`, y limpieza de parquets raw antiguos al iniciar extraccion.
- `src/train/preprocessing.py`: OHE aprende categorias solo desde train.
- `src/train/data_loading.py`: split train/test cronologico por `Year` + `LapUID`; folds temporales expansivos por vuelta.
- `src/train/cross_validation.py`: CV usa folds temporales y prepara el OHE dentro de cada fold.
- `src/train/hyperparameter_search.py`: Optuna usa los mismos folds temporales y prepara el OHE dentro de cada fold.
- `src/data/build_final_dataset.py`: filas sin ventana TSFEL real se descartan con `join(..., how="inner")`.
- `src/train/train_baseline.py`: bloqueo simple si `final_dataset.parquet` es anterior a `selected_tsfel_features.json`.
- `tests/`: añadidos tests unitarios mínimos para OHE, split/folds temporales y `bfill` en discretas. No se han ejecutado.
- `README.md`: actualizada la metodologia de split/CV/OHE.

## Alcance revisado

Se ha trazado el flujo principal:

`extract_data -> build_dataset base -> feature_selection_tsfel -> build_dataset final -> train_baseline -> evaluate/detect_anomalies`.

Archivos revisados:

- `src/data/extraction.py`
- `src/data/build_base_dataset.py`
- `src/data/build_final_dataset.py`
- `src/data/features.py`
- `src/data/cleaning.py`
- `src/data/feature_selection.py`
- `src/train/data_loading.py`
- `src/train/preprocessing.py`
- `src/train/cross_validation.py`
- `src/train/hyperparameter_search.py`
- `src/train/train_baseline.py`
- `src/train/detect_anomalies.py`

## Hallazgos confirmados

### 1. Fuga temporal en canales discretos durante extraccion

Ubicacion: `src/data/extraction.py:64-68`

```python
telemetry[column_name] = (
    pd.to_numeric(telemetry[column_name], errors="coerce")
    .ffill()
    .bfill()
    .fillna(0)
    .astype(dtype)
)
```

Problema:

- `_normalizar_canal_entero()` aplica `bfill()` sobre `Brake`, `DRS` y `nGear`.
- Si una muestra inicial esta vacia, se rellena con un valor observado mas adelante en la vuelta.
- Eso introduce informacion futura en features que deberian representar el estado disponible en ese instante.

Impacto:

- Riesgo de leakage temporal en las primeras muestras con valores faltantes.
- Afecta variables directas de entrenamiento y tambien variables rolling derivadas.

Fix candidato:

- Usar solo `ffill().fillna(0)` para discretas.
- Documentar que el `0` inicial es valor por defecto, no medicion real.

### 2. Fuga temporal en `X` e `Y` por interpolacion bidireccional

Ubicacion: `src/data/extraction.py:132-139`

```python
telemetry["X"] = pd.to_numeric(telemetry["X"], errors="coerce").interpolate(
    limit_direction="both"
)
```

Problema:

- `interpolate(limit_direction="both")` permite rellenar huecos usando puntos posteriores.
- Aunque sea razonable para reconstruccion offline de trayectoria, no es causal para predecir `y_delta_d_1s` muestra a muestra.
- `X` e `Y` alimentan `AngleChange`, por lo que el leakage puede propagarse.

Impacto:

- Features de trayectoria pueden contener informacion suavizada con muestras futuras.
- El efecto real depende de cuantos `NaN` haya tras el merge/resample de posicion.

Fix candidato:

- Para pipeline causal: `ffill().fillna(0.0)` o descartar filas iniciales sin posicion.
- Para pipeline de reconstruccion offline: mantenerlo, pero no defenderlo como inferencia causal muestra a muestra.

### 3. OHE usa categorias de test para construir columnas de train

Ubicacion: `src/train/preprocessing.py:50-56`

```python
cats = pd.Index(train_vals.unique()).union(pd.Index(test_vals.unique()))
```

Problema:

- `codificar_categoricas()` mira valores de `test_features` para definir las categorias OHE.
- Eso filtra informacion del conjunto de test hacia el preprocesado de train.
- El contrato posterior (`feature_columns.json`) guarda categorias desde train, pero `encoded_feature_order` puede contener columnas nacidas solo por categorias de test.

Impacto:

- Leakage de esquema: el modelo no ve el target de test, pero si ve que existen categorias de test.
- Inconsistencia conceptual entre evaluacion inicial y reconstruccion posterior con contrato.

Fix candidato:

- Definir categorias solo con train.
- Reindexar test a columnas de train; categorias no vistas quedan todo ceros.

### 4. Split holdout aleatorio permite entrenar con temporadas futuras

Ubicacion: `src/train/data_loading.py:74-100`

```python
train_laps, test_laps = train_test_split(
    unique_laps.to_numpy(),
    test_size=test_lap_count,
    random_state=config.train.random_state,
    shuffle=True,
)
```

Problema:

- El split respeta `LapUID`, pero mezcla anos.
- Si hay vueltas de 2025 en train y vueltas de 2021-2024 en test, el modelo se entrena con datos cronologicamente posteriores al test.

Impacto:

- No invalida la afirmacion "evalua vueltas no vistas".
- Si se quiere defender "predecir carreras/temporadas futuras", este split no sirve.

Fix candidato:

- Split cronologico por `Year` y `LapUID`: train = vueltas mas antiguas, test = vueltas mas recientes.
- Mantener la regla metodologica de no dividir filas de una misma vuelta.

### 5. CV y Optuna tampoco son temporales

Ubicaciones:

- `src/train/cross_validation.py:42-47`
- `src/train/hyperparameter_search.py:71-74`

Problema:

- Se usa `GroupKFold`, que mantiene vueltas completas, pero no impone orden temporal.
- Dentro del subset de train, algunos folds pueden entrenar con vueltas posteriores y validar contra vueltas anteriores.

Impacto:

- Metrica CV y seleccion de hiperparametros pueden ser optimistas si el objetivo es generalizar hacia futuro.
- Menos grave que el holdout si el test final se cambia a cronologico, pero sigue siendo un punto defendible a mejorar.

Fix candidato:

- Crear folds temporales por `Year`/orden de carrera, siempre validando en bloques posteriores.
- Si se mantiene `GroupKFold`, documentarlo como "validacion de vueltas no vistas", no temporal.

### 6. Filas iniciales con TSFEL inexistente se convierten en ceros

Ubicaciones:

- `src/data/build_final_dataset.py:58-65`
- `src/data/cleaning.py:118-120`

Flujo:

```python
lap_with_tsfel = lap_data_sorted.join(tsfel_data, how="left")
return normalizar_tipos_y_valores_faltantes(lap_with_tsfel)
```

Despues:

```python
normalized_data[numeric_columns] = normalized_data[numeric_columns].fillna(0)
```

Problema:

- TSFEL se alinea al final de una ventana.
- Las primeras `window_size - 1` muestras de cada vuelta no tienen features TSFEL reales.
- El `left join` conserva esas filas y la limpieza rellena las columnas numericas `NaN` con `0`.

Impacto:

- No es fuga futura directa.
- Si se interpreta `0` como valor TSFEL real, se introduce dato artificial.
- Puede afectar entrenamiento y scoring en el inicio de cada vuelta.

Fix candidato:

- Opcion A: descartar filas sin TSFEL completo en fase final.
- Opcion B: mantenerlas, pero anadir una columna `has_tsfel_window` y tratar esas filas explicitamente.
- Opcion C: excluir primeras muestras del entrenamiento, igual que ya se excluyen del ranking visual con `anomaly.report_min_sample_in_lap`.

### 7. Riesgo de artefactos desfasados entre fases

Evidencia relacionada: `docs/auditoria_tsfel_feature_selection.md:82-104`

Problema:

- El pipeline permite ejecutar fases aisladas.
- Si se regenera `selected_tsfel_features.json` pero no se regenera `final_dataset.parquet`, el entrenamiento puede consumir artefactos incoherentes.
- El codigo escribe summaries con `flow_version`, pero no bloquea la ejecucion cuando los artefactos son de configuraciones distintas.

Impacto:

- Resultados reproducibles solo si el usuario recuerda ejecutar las fases dependientes.
- Riesgo de entrenar con dataset final antiguo y seleccion TSFEL nueva.

Fix candidato:

- Validar dependencias por `flow_version`, timestamp/config snapshot o hash de artefactos.
- En minimo defendible: al iniciar fase 5, comprobar que `final_dataset_summary.json` y `feature_selection_summary.json` son compatibles.

### 8. Riesgo de artefactos raw obsoletos tras extracciones parciales

Ubicacion: `src/data/extraction.py:329`

```python
driver_data.to_parquet(output_file, index=False)
```

Problema:

- La extraccion escribe un parquet por `(year, GP, driver, session)`.
- Si una nueva extraccion descarta una sesion/piloto que antes si existia, el archivo viejo puede quedarse en `data/raw`.
- `build_base_dataset` procesa todos los parquets presentes en `data/raw`, sin distinguir si pertenecen a la ultima ejecucion.

Impacto:

- Riesgo de mezclar datos actuales con artefactos raw antiguos.
- Especialmente peligroso al cambiar reglas de limpieza o `run_mode`.

Fix candidato:

- Escribir cada ejecucion en una carpeta versionada.
- O limpiar explicitamente `data/raw` antes de una extraccion completa.
- O guardar y validar un manifest de extraccion.

## No considerados bug en esta investigacion

### Target futuro

Ubicacion: `src/data/features.py`, funcion `anadir_columna_objetivo()`.

`y_delta_d_1s` usa distancia futura por definicion. Eso no es leakage si solo aparece como target y no como feature.

### Perdida de la ultima muestra de cada vuelta por target

Ubicacion: `src/data/build_base_dataset.py:45`

```python
lap_ready = lap_with_rolling.dropna(subset=[config.train.target_column])
```

La ultima muestra no tiene `y_delta_d_1s` porque no existe una muestra posterior dentro de la vuelta. Descartarla es metodologicamente correcto para entrenamiento supervisado con ese target.

## Prioridad sugerida

1. Corregir OHE para usar solo categorias de train.
2. Decidir si el objetivo defendible es "vueltas no vistas" o "futuro cronologico".
3. Si se elige futuro cronologico, cambiar holdout y despues CV/Optuna.
4. Eliminar rellenos con informacion futura en extraccion (`bfill`, interpolacion bidireccional).
5. Decidir politica para filas sin ventana TSFEL completa.
6. Anadir validacion de coherencia entre artefactos antes de entrenar.

## Verificacion pendiente

No ejecutada por instruccion del usuario:

- Tests unitarios existentes.
- Reproducciones minimas nuevas para OHE, split cronologico y relleno causal.
- Comparacion de conteos de filas antes/despues de tratar ventanas TSFEL incompletas.
