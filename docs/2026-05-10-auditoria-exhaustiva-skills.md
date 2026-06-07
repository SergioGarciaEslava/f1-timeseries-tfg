# Auditoria exhaustiva del proyecto -- 2026-05-10

Revision completa del proyecto usando los criterios de las skills instaladas:
scikit-learn, pandas-pro, senior-data-scientist, python-testing-patterns,
machine-learning y frontend-design.

## 1. RESUMEN EJECUTIVO

| Categoria | Count | Prioridad |
|-----------|-------|-----------|
| Criticos (datos incorrectos o pipeline roto) | 1 | CRITICAL |
| Altos (comportamiento inesperado detectable) | 2 | HIGH |
| Medios (codigo fragil o ineficiente) | 8 | MEDIUM |
| Bajos (code smells, mantenibilidad) | 8 | LOW |
| Mejoras metodologicas (no bugs) | 4 | ENHANCEMENT |
| Deuda de tests | 6 modulos + 1 test roto | -- |

El pipeline funciona. No hay bugs que generen datos incorrectos en silencio
(excepto el #CRITICAL-1 que ya estaba documentado). Los problemas principales
son de mantenibilidad, eficiencia puntual y cobertura de tests.

---

## 2. ESTADO DE AUDITORIAS ANTERIORES

### 2.1. Plan Mayo 9 (cambios pendientes) -- COMPLETADO

Los 3 bloques del plan `docs/2026-05-09-plan-cambios-pendientes.md` se aplicaron:

- **Bloque 1** (referencia por vecindad de stint): `inspect_anomalies.py` ya tiene
  el ambito `same_driver_same_stint_adjacent`, tests en
  `test_inspect_anomalies_reference.py`.
- **Bloque 2** (modulo `src/export/`): creado, `src/dashboard/` eliminado,
  `app.py` eliminado, `test_dashboard_charts.py` eliminado.
- **Bloque 3** (SHAP global en frontend): `GlobalExplainabilityPanel.tsx` existe,
  `ModelSelectionRow` y `ShapGlobalRow` en tipos, integrado en `App.tsx`.

### 2.2. Auditoria Mayo 6 (bugs) -- 10 de 16 siguen abiertos

De los 16 hallazgos del documento `docs/2026-05-06-auditoria-bugs-proyecto.md`:

**Resueltos (5):**
- CRITICAL #2 (`charts.py` NaN) -- Streamlit eliminado
- LOW #5 (codigo muerto en charts) -- Streamlit eliminado
- Plan Mayo 9 completo (stint reference, export, SHAP global)

**Pendientes (11):** ver seccion 3.

### 2.3. Analisis sobreingenieria -- Parcialmente abordado

Del documento `docs/analisis-overengineering-detect-anomalies.md`:
- Drift detection (ADWIN/KSWIN/PageHinkley): **sigue presente en el codigo**
  aunque no se menciono en el plan Mayo 9.
- `_EscritorParquetIncremental` duplicado: `detect_anomalies.py` ahora usa
  `_EscritorParquetPorBloques` de `parquet_io.py`. **Resuelto**.
- OHE reimplementado: ahora usa `reconstruir_matriz_features` del contrato.
  **Resuelto**.
- `_ResumenPuntuacionAnomalias`: sigue con agregacion incremental + sobreescritura
  final (ver MEDIUM-7).

---

## 3. BUGS PENDIENTES (Auditoria Mayo 6 no resueltos)

### CRITICAL-1: `PathConfig.__post_init__` pierde atributos en `asdict()`

**Archivo:** `src/config/config.py:11-29` + `src/data/_summary.py:19`

`PathConfig` declara solo un campo dataclass (`project_root`). Los demas paths
(`cache_dir`, `data_dir`, ..., `react_data_dir`) se asignan en `__post_init__`
como atributos de instancia normales. `dataclasses.asdict()` solo incluye campos
declarados con `field()`.

**Impacto:** Los JSON de resumen (`*_summary.json`) solo contienen
`"project_root"` en el snapshot de paths. El resto de rutas no aparecen,
rompiendo la trazabilidad.

**Correccion (3 lineas):**
```python
@dataclass
class PathConfig:
    project_root: Path = field(default_factory=lambda: Path(...).resolve().parents[2])
    cache_dir: Path = field(init=False)
    data_dir: Path = field(init=False)
    raw_data_dir: Path = field(init=False)
    # ... resto igual con field(init=False)
    react_data_dir: Path = field(init=False)

    def __post_init__(self):
        self.cache_dir = self.project_root / "cache"
        # ...
```

### HIGH-1: Columna `residual` duplicada con `absolute_error`

**Archivo:** `src/train/detect_anomalies.py:302`

```python
results["absolute_error"] = absolute_error   # abs(prediction_error)
results["residual"] = absolute_error         # identico
results["anomaly_score"] = absolute_error    # identico
```

Tres columnas con el mismo valor. En estadistica/ML, "residual" es tipicamente
el error signado (`y_hat - y_true`). La columna `prediction_error` ya tiene
el signo.

**Correccion:** Eliminar `residual` del schema (`ANOMALY_RESULT_DTYPES`) y
de `construir_resultados_puntuacion`. Si hace falta despues, se calcula con
`.abs()` desde `prediction_error`.

### HIGH-2: `LinearExplainer` faltante -- SHAP falla si el mejor modelo es LinearRegression

**Archivo:** `src/train/explain_model.py:136`

```python
explainer = shap.TreeExplainer(modelo)
```

`TreeExplainer` solo funciona con modelos basados en arboles. Si el mejor modelo
resulta ser `LinearRegression`, SHAP lanzara excepcion. No hay fallback a
`shap.LinearExplainer` ni a `shap.KernelExplainer`.

**Impacto:** La fase 7 fallaria completa. No se generarian artefactos SHAP y el
dashboard mostraria estados vacios.

**Correccion:**
```python
if isinstance(modelo, LinearRegression):
    explainer = shap.LinearExplainer(modelo, X_global_escalado)
else:
    explainer = shap.TreeExplainer(modelo)
```

### MEDIUM-1: Asercion fragil comparando subsets CV

**Archivo:** `src/train/train_baseline.py:210-213`

Dos llamadas independientes a `muestrear_vueltas_por_ano` con los mismos
parametros, seguidas de un `assert sorted(cv_laps) == sorted(cv_subset_laps)`.
Si el orden de anos o la semilla cambian, la asercion falla innecesariamente.

**Correccion:** Usar un unico muestreo compartido.

### MEDIUM-2: Scaler cargado en cada lote de puntuacion

**Archivo:** `src/train/models.py:109-111`

`predecir_features_modelo()` carga `linear_scaler.joblib` desde disco en cada
llamada. Durante `puntuar_dataset_completo`, se llama una vez por lote
(cada 50k filas). Para ~2M filas = ~40 cargas del mismo archivo.

**Correccion:** Pasar el scaler como parametro o cargarlo una vez en el caller.

### MEDIUM-3: `raw_train` cargado pero no usado en SHAP

**Archivo:** `src/train/explain_model.py:124`

```python
raw_train, raw_train_sample = _obtener_background_train(contrato)
```

`_obtener_background_train` carga `raw_train` (potencialmente muchas vueltas)
para luego descartarlo. Solo se usa `raw_train_sample`.

**Correccion:** `_obtener_background_train` debe devolver solo `raw_train_sample`,
o el caller debe hacer `del raw_train; gc.collect()` inmediatamente.

### MEDIUM-4: `enriquecer_candidatos_referencia` sin guard clauses

**Archivo:** `src/train/inspect_anomalies.py` (funcion `enriquecer_candidatos_referencia`)

```python
enriched["same_compound"] = enriched["Compound"].apply(...)
```

Si `lap_scores` no tiene las columnas `Compound`, `FreshTyre`, `Stint`,
`TyreLife` (porque el dataset final no las incluye), estas lineas lanzan
`KeyError`.

**Correccion:** Verificar existencia de cada columna antes del apply.

### MEDIUM-5: `_ResumenPuntuacionAnomalias` con dos fuentes de verdad

**Archivo:** `src/train/detect_anomalies.py:408,429-431`

Los contadores incrementales (`summary.actualizar`) se descartan al final y se
sobreescriben con los valores del parquet (`summary.total_samples = total`).
Esto es intencional pero confuso: hay dos fuentes de verdad para el mismo dato.

**Correccion:** Eliminar la clase `_ResumenPuntuacionAnomalias` y usar solo
el post-procesado desde parquet (como sugiere el analisis de sobreingenieria).

### MEDIUM-6: `random_state` no pasado a `HistGradientBoostingRegressor` ni `XGBoost`

**Archivo:** `src/train/hyperparameter_search.py:78`

```python
model = construir_modelo_por_nombre(name, params, len(tr_idx))
```

Dentro de Optuna CV, los modelos se construyen con los parametros del trial.
`HistGradientBoostingRegressor` y `XGBoost` reciben `random_state` del config,
pero esto es el mismo para todos los trials. La semilla no cambia entre trials,
lo que puede sesgar la comparacion.

Verificado: en `models.py` todos los modelos usan `config.train.random_state`.
Para Optuna seria preferible que cada trial usara una semilla diferente o
ninguna (para explorar el espacio real sin sesgo de inicializacion).

### MEDIUM-8: Test roto por `report_min_sample_in_lap = 10`

**Archivo:** `tests/test_detect_anomalies.py:311-382`

```python
# Datos de test usan SampleInLap: [1, 2, 1, 2]
```

El test `test_agregar_resumenes_desde_parquet_genera_columnas_esperadas` usa
SampleInLap = 1, 2 en los datos de prueba. `filtrar_muestras_reportables()`
descarta todas las filas con `SampleInLap < 10` (valor por defecto de
`report_min_sample_in_lap`). El `lap_summary` queda vacio y el test falla con
`IndexError: single positional indexer is out-of-bounds`.

**Correccion:** Usar `SampleInLap >= 10` en los datos del test, o mockear
`config.anomaly.report_min_sample_in_lap = 0` en el setUp.

### MEDIUM-7: Ad-hoc scripts en raiz del proyecto

**Archivos:** `fix_inspect.py`, `fix_inspect_2.py`, `test_inspect.py`,
`test_json.py`, `test_json2.py`, `test_overlap.py`, `test_plot_data.py`,
`test_samples.py`, `2026-05-06-004049-necesito-que-me-expliques-esto-para-russel-en-ne.txt`

Scripts de debugging/desarrollo abandonados en la raiz. Generan ruido y no
tienen proposito documentado.

**Correccion:** Mover a `scripts/` o eliminar.

---

## 4. NUEVOS HALLAZGOS (por skill)

### 4.1. Lente: scikit-learn

#### N-SKL-1: Scaling innecesario en modelos basados en arboles

**Archivo:** `src/train/train_baseline.py:280-282`

```python
scaler = StandardScaler(copy=False)
x_train_sc = scaler.fit_transform(x_train)
x_test_sc = scaler.transform(x_test)
```

Todos los modelos comparten el mismo `StandardScaler`, incluidos
`RandomForestRegressor`, `DecisionTreeRegressor`, `HistGradientBoostingRegressor`,
`XGBoost` y `LightGBM`. Los modelos de arboles no necesitan scaling.

Esto no es un bug, pero:
- Aplica scaling a columnas OHE (0/1), lo cual no aporta nada.
- En `detect_anomalies.py`, el scaler se carga y aplica para cada lote.
- Es computacionalmente redundante para 5 de los 6 modelos.

La skill de scikit-learn dice explicitamente: "Algorithms NOT requiring scaling:
Tree-based models (Decision Trees, Random Forest, Gradient Boosting)".

**Recomendacion:** Baja prioridad. Si se mantiene el scaler unico por simplicidad
de codigo, documentar que es intencional.

#### N-SKL-2: `OneHotEncoder` de sklearn vs `pd.get_dummies`

**Archivo:** `src/train/preprocessing.py:58-64`

El proyecto usa `pd.get_dummies()` en lugar de `sklearn.preprocessing.OneHotEncoder`.
La skill de scikit-learn recomienda `OneHotEncoder` con `handle_unknown='ignore'`
para entornos de produccion.

El contrato (`feature_columns.json`) mitiga el riesgo de columnas nuevas en scoring
porque fuerza el orden exacto de columnas. Pero `pd.get_dummies` no tiene el
mismo nivel de control que `OneHotEncoder`.

**Impacto:** Bajo. El patron de contrato funciona correctamente.

### 4.2. Lente: pandas-pro

#### N-PD-1: `ffill()` global tras rolling stats

**Archivo:** `src/data/features.py:101`

```python
return data_with_rolling.ffill()
```

Tras calcular rolling stats con `min_periods=1`, las columnas `*_std` pueden
tener NaN en las primeras filas (por `ddof=1` con una sola muestra). El
`ffill()` global rellena hacia adelante, pero tambien afecta a columnas que
no deberian forward-fillearse.

**Impacto:** Bajo. En la practica, a 1 Hz con window de 5s, las columnas
originales ya estan limpias y no tienen NaN. Pero si alguna columna original
tuviera NaN (por bug upstream), se forward-fillearia silenciosamente.

#### N-PD-2: `fillna(0)` global enmascara missing values reales

**Archivo:** `src/train/preprocessing.py:40`

```python
return df.fillna(0)
```

La skill pandas-pro dice: "Handle missing values explicitly (don't silently drop)".
Rellenar con 0 es aceptable para features binarias o de conteo, pero para
features continuas (velocidad, aceleracion) un 0 puede ser un valor
semanticamente valido (ej. velocidad 0 = coche parado), enmascarando un
verdadero missing.

**Impacto:** Bajo-Medio. Si hay NaN en columnas continuas por un bug upstream,
se convierten en 0 sin alertar. En produccion, esto podria pasar desapercibido.

#### N-PD-3: `DataFrame.copy()` innecesario en `preparar_variables`

**Archivo:** `src/train/train_baseline.py:285`

```python
raw_train_data = train_data.copy()
```

Se copia `train_data` entero solo para construir el contrato (que solo necesita
nombres de columna y categorias unicas). Para 500k filas con 100+ columnas, esto
son ~400MB de copia innecesaria.

**Correccion:** El contrato se puede construir desde `training_columns` (lista
de strings) sin copiar los datos. `categorical_categories` solo necesita
`.unique()` sobre las columnas categoricas.

### 4.3. Lente: senior-data-scientist

#### N-SDS-1: Split train/test sin separacion temporal

**Archivo:** `src/train/data_loading.py:74-97`

```python
train_laps, test_laps = train_test_split(
    lap_ids, test_size=test_lap_count,
    random_state=config.train.random_state, shuffle=True,
)
```

El split es aleatorio sobre `LapUID`. Una vuelta de 2025 puede estar en train y
otra de 2021 en test. Esto **no** evalua la capacidad de generalizar a carreras
futuras, sino solo a vueltas no vistas del mismo periodo.

El README ya lo documenta como limitacion. La skill de senior-data-scientist
recomienda `TimeSeriesSplit` o split temporal por ano/GP para series temporales.

**Recomendacion:** Es la mejora metodologica mas importante pendiente. Usar
`TimeSeriesSplit` de sklearn o un split manual por ano (ej. train 2021-2023,
val 2024, test 2025).

#### N-SDS-2: Umbral de anomalia global ignora contexto de velocidad

Documentado en README como limitacion. El umbral p99 se calcula sobre TODOS los
residuos de train. En rectas (alta velocidad, `y_delta_d_1s` ~80m), el error
absoluto es naturalmente mayor que en curvas lentas (~20m). Un umbral unico:

- Sobre-flaggea anomalias en curvas y frenadas.
- Infra-flaggea anomalias en rectas y zonas de alta velocidad.

**Recomendacion:** Umbral adaptativo por rango de velocidad o por sector del
circuito (usando `Distance` o `X`/`Y` para segmentar).

#### N-SDS-3: Sin analisis de rendimiento por subgrupo

El `evaluate_models.py` genera graficos globales (MAE/RMSE/R2 por modelo) pero
no desglosa por circuito, piloto, condicion de neumatico o temporada. Esto
oculta variaciones importantes:

- Un modelo puede ser excelente en Monaco y pesimo en Monza.
- El RMSE global puede ser enganoso si hay sesgo por circuito.

**Recomendacion:** Anadir `evaluate_models.py` un analisis por `GP`, `Driver`
y `Compound`.

#### N-SDS-4: Sin cuantificacion de incertidumbre

Los modelos dan predicciones puntuales sin intervalos de confianza. Para un
sistema de deteccion de anomalias, saber la incertidumbre de la prediccion
es crucial: un residual de 10m es mas preocupante si la incertidumbre es 1m
que si es 20m.

**Recomendacion:** Random Forest puede dar varianza entre arboles. Otros modelos
requeririan bootstrap o quantile regression. Prioridad baja para un TFG.

### 4.4. Lente: python-testing-patterns

#### N-TST-1: Seis modulos sin cobertura de tests

| Modulo | Lineas | Estado |
|--------|--------|--------|
| `cleaning.py` | 130 | Sin tests |
| `features.py` | 264 | Sin tests dedicados (parcial via integracion) |
| `build_final_dataset.py` | 395 | Solo chunk iteration, no paralelo |
| `explain_model.py` | 275 | Solo formato SHAP, no flujo completo |
| `evaluate_models.py` | 183 | Sin tests |
| `hyperparameter_search.py` | 108 | Sin tests |

#### N-TST-2: Tests usan `unittest` en lugar de `pytest`

La skill python-testing-patterns recomienda `pytest` por sus fixtures,
parametrizacion y mejores mensajes de error. El proyecto usa `unittest`
por convencion del `AGENTS.md`. Esto es aceptable para el TFG pero limita
la calidad de los tests:

- Sin `@pytest.mark.parametrize`, los tests de referencia de vuelta
  (`test_inspect_anomalies_reference.py`) repiten mucha logica de setup.
- Sin fixtures, cada test reconstruye DataFrames desde cero.

#### N-TST-3: Sin test de integracion end-to-end

No hay un test que ejecute el pipeline minimo completo (extraer -> build ->
train -> anomalias) y verifique que los artefactos generados son validos.
Esto seria costoso en tiempo pero valioso como smoke test.

### 4.5. Lente: frontend-design

#### N-FE-1: Tipos TypeScript usan `| null` en lugar de `| undefined`

**Archivo:** `frontend/src/data/types.ts`

```typescript
visual_warning_threshold?: number | null;
```

Mezclar `?` (optional = `undefined`) con `| null` es redundante en TypeScript
estricto. La mayoria de campos opcionales solo necesitan `?:` o solo `| null`,
no ambos.

**Impacto:** Bajo. Funciona, pero es una mala practica de tipado.

#### N-FE-2: Sin tests de frontend

El frontend React no tiene tests (ni unitarios con Jest/Vitest ni de integracion
con Testing Library). Para un TFG es aceptable, pero cualquier cambio en los
componentes no tiene red de seguridad.

#### N-FE-3: `vite.config.js` y `vite.config.ts` duplicados

**Archivos:** `frontend/vite.config.js`, `frontend/vite.config.ts`,
`frontend/vite.config.d.ts`

Hay 3 archivos de config de Vite. `vite.config.ts` es probablemente el activo.
Los otros dos son redundantes.

---

## 5. DEUDA TECNICA ACUMULADA

### 5.1. Drift detection (ADWIN/KSWIN/PageHinkley) -- codigo muerto

El analisis de sobreingenieria de Mayo 3 ya identifico esto (~115 LOC + dependencia
`river`). Sigue presente en el codigo. Nadie consume `drift_events.json`.

**Recomendacion:** Eliminar (ya detallado en `docs/analisis-overengineering-detect-anomalies.md`).

### 5.2. Listas de senales duplicadas

`cleaning.py:87-102` y `features.py:75-76` definen listas de senales continuas/discretas.
Si se anade un canal de telemetria, hay que modificar dos archivos.

**Recomendacion:** Centralizar en `config.py` como `SignalConfig.continuous_signals`
y `SignalConfig.discrete_signals`.

### 5.3. Nombre confuso del scaler

El archivo se llama `linear_scaler.joblib` pero contiene un `StandardScaler` usado
para TODOS los modelos, no solo regresion lineal.

**Recomendacion:** Renombrar a `feature_scaler.joblib`.

### 5.4. `fillna("")` en `LapUID`

`preprocessing.py:34` rellena `LapUID` con string vacio. Semanticamente, un
`LapUID` vacio es un error de datos. Deberia ser `"Unknown"` como las demas
categoricas, o lanzar un warning.

### 5.5. Scripts ad-hoc en raiz

Ocho scripts `fix_*.py` / `test_*.py` + un archivo `.txt` de debug en la raiz.

---

## 6. MEJORAS METODOLOGICAS RECOMENDADAS

Ordenadas por importancia para la defensa del TFG:

1. **Split temporal train/val/test** (N-SDS-1). Es la mejora mas defendible
   academicamente. Usar anos como frontera: train 2021-2023, val 2024, test 2025.

2. **Analisis de rendimiento por subgrupo** (N-SDS-3). Anadir al `evaluate_models.py`
   metricas por circuito y piloto. Facil de implementar y muy visual para la defensa.

3. **Umbral de anomalia adaptativo** (N-SDS-2). Segmentar por velocidad o sector.
   Esto haria el sistema de deteccion mas creible.

4. **Cobertura de tests** (N-TST-1). Priorizar `cleaning.py` y `features.py` por
   ser modulos fundacionales. Un bug aqui se propaga a todo el pipeline.

---

## 7. PLAN DE ACCION PRIORIZADO

### Para antes de la defensa (imprescindible)

| # | Accion | Esfuerzo | Impacto |
|---|--------|----------|---------|
| 1 | Fix CRITICAL-1: `PathConfig` dataclass fields | 5 min | Alto (trazabilidad) |
| 2 | Fix HIGH-1: eliminar columna `residual` duplicada | 10 min | Medio (claridad) |
| 3 | Fix HIGH-2: `LinearExplainer` fallback en SHAP | 10 min | Alto (evita crash) |

### Para antes de la defensa (recomendable)

| # | Accion | Esfuerzo | Impacto |
|---|--------|----------|---------|
| 4 | Fix MEDIUM-3: `raw_train` no usado en SHAP | 5 min | Medio (memoria) |
| 5 | Fix MEDIUM-6: `random_state` en Optuna trials | 5 min | Bajo (reproducibilidad) |
| 6 | Cobertura tests `cleaning.py` + `features.py` | 1-2 h | Alto (confianza) |
| 7 | Split temporal train/val/test | 2-3 h | Alto (metodologia) |

### Mejoras post-defensa (opcionales)

| # | Accion | Esfuerzo |
|---|--------|----------|
| 8 | Analisis rendimiento por circuito/piloto | 2 h |
| 9 | Umbral de anomalia adaptativo por velocidad | 3 h |
| 10 | Eliminar drift detection (ADWIN/KSWIN) | 30 min |
| 11 | Simplificar `_ResumenPuntuacionAnomalias` | 1 h |
| 12 | Migrar tests a pytest | 2 h |

---

## 8. VERIFICACION

NOTA: Actualmente 1 test falla (MEDIUM-8). Los otros 9 modulos de test pasan OK.

```bash
# Ejecutar tests actuales (1 failure esperado)
uv run python -m unittest

# Formatear tras cambios
uv run black src/ tests/

# Ejecutar pipeline minimo (modo PRUEBA)
# Editar src/config/config.py: extract.run_mode = "PRUEBA"
uv run python main.py
```

---

*Auditoria generada el 2026-05-10. Alcance: todos los modulos Python (`src/`,
`main.py`, `tests/`) y frontend React (`frontend/`). Skills aplicadas:
scikit-learn v2.1.0, pandas-pro v1.1.0, senior-data-scientist, python-testing-patterns,
machine-learning v2.1.0, frontend-design.*
