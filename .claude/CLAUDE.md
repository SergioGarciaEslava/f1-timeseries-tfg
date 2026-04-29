# CLAUDE.md

## Contexto del proyecto

- TFG Python para predecir dinamica temporal de telemetria F1 con FastF1 y series a 1 Hz.
- Target principal: `y_delta_d_1s`, distancia recorrida en el siguiente segundo.
- Prioriza fases simples, artefactos reproducibles, trazabilidad y decisiones defendibles en memoria.

## Como colaborar

- El usuario quiere aprender mientras trabaja; explica el razonamiento y senala los archivos implicados.
- No hagas el trabajo completo si basta con guiar, acotar o hacer un cambio incremental.
- Prefiere cambios pequenos que el usuario pueda revisar y defender.
- Pregunta antes de reescrituras amplias, cambios metodologicos o ejecuciones caras.
- Usa prosa directa, especifica y sin relleno generico.
- Comentarios en codigo: solo cuando el PORQUÉ no es obvio (decision tecnica, restriccion oculta). Nunca repitas lo que ya dice el nombre o el codigo.
- Actualiza `README.md` siempre que un cambio afecte al pipeline, la metodologia, los artefactos generados o los parametros de configuracion descritos en el.

## Reglas metodologicas

- Frecuencia fija: 1 Hz.
- Unidad de analisis: muestra temporal dentro de vuelta.
- Target: `y_delta_d_1s`.
- Alcance actual: vueltas limpias.
- TSFEL es obligatorio para features.
- Split train/test por vuelta completa (`LapUID`), no por filas.
- Persiste resultados intermedios a disco.
- Modelos baseline: Linear Regression, Decision Tree Regressor y Random Forest Regressor.

## Pipeline

- `main.py` ejecuta las fases activadas en `src/config.py`.
- Orden: `extract_data` -> `build_dataset` base -> `feature_selection_tsfel` -> `build_dataset` final -> `train_baseline` -> `evaluate_models` -> `detect_anomalies` -> `inspect_anomalies`.
- Revisa los flags `RUN_*` antes de ejecutar el pipeline.
- El config usa dataclasses: accede siempre via `config.tsfel.*`, `config.train.*`, `config.paths.*`, etc. Las constantes planas (`config.RANDOM_STATE`, `config.TARGET_COLUMN`, etc.) estan rotas.

## Comandos

- Instalar/sincronizar: `uv sync`
- Ejecutar pipeline: `uv run python main.py`
- Tests: `uv run python -m unittest`
- Formatear Python tocado: `uv run black <paths>`

## Datos y memoria

- Trata `data/` como artefactos generados salvo que el usuario diga lo contrario.
- Evita cargar parquets completos si bastan lotes, columnas o subconjuntos de `LapUID`.
- Conserva la escritura incremental y promocion por fichero temporal en `src/build_dataset.py`.
- En inspeccion de anomalias, carga solo vueltas objetivo y referencia.
- Cuidado con `RUN_MODE = "COMPLETO"` y rangos de anos completos; pueden ser caros en local.

## Verificacion

- Para cambios de logica, anade o actualiza tests enfocados en `tests/`.
- Usa `uv run python -m unittest` para la suite actual.
- Si una fase completa es demasiado cara, dilo y verifica unidades mas pequenas.
- No afirmes que se regeneraron artefactos si no ejecutaste el comando.

## Leer mas

- Vision general y fases: `README.md`; dataset: `docs/01_definicion_dataset.md`; disenos previos: `docs/superpowers/specs/`.
