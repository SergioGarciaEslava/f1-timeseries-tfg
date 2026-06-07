# Plan de Refactorización para Aprender Python

## Contexto y objetivo real

Este plan no es solo para mejorar el código. Es para que entiendas el proyecto y recuperes Python tras más de dos años sin tocarlo (viniendo de Java). Tienes tiempo limitado, así que el criterio principal es: **cada cambio debe enseñarte algo concreto y defendible, y no bloquear el TFG**.

La regla de trabajo es: **tú escribes, yo guío**. Si me pides el código completo sin haberlo intentado, te daré pistas en su lugar. Pide código solo cuando estés atascado.

---

## Fase 1: Entender `config.py` y las dataclasses (RECOMENDADA)

**Qué aprenderás:** cómo Python organiza configuración, qué son las `dataclasses` y por qué son mejores que variables globales sueltas.

**Por qué este archivo primero:** `config.py` no tiene lógica de datos. Si lo rompes, no pierdes ningún artefacto. Es el cambio más seguro y aislado del proyecto.

**Qué harás:**
- Leer `src/config.py` entero y entender qué hace cada sección.
- Agrupar las variables relacionadas en clases con `@dataclass`: una para rutas (`PathConfig`), una para el pipeline (`PipelineConfig`), una para entrenamiento (`TrainConfig`).
- Adaptar los imports en los módulos que usan estas variables.

**Validación:** `uv run python -m unittest` pasa sin cambios en resultados.

**Tiempo estimado:** 2-3 sesiones cortas.

**No hagas todavía:** mover `_EscritorParquetPorBloques`. Eso va en la Fase 2.

---

## Fase 2: Leer y entender `build_dataset.py` (OPCIONAL según tiempo)

**Qué aprenderás:** clases en Python, escritura incremental a disco, por qué se usa un fichero temporal antes de promocionar.

**Por qué este archivo:** es el más complejo del proyecto y el que más patrones de ingeniería tiene. Entenderlo te ayuda a defender el TFG.

**Qué harás:**
- Leer `src/build_dataset.py` y `src/data_pipeline.py` con detenimiento.
- Extraer `_EscritorParquetPorBloques` a `src/io_utils.py` sin cambiar su lógica.
- Entender por qué se escribe por bloques y no de golpe.

**Validación:** el dataset final generado tiene los mismos registros que antes.

**Condición:** solo aborda esta fase si la Fase 1 está terminada y tienes margen de tiempo.

---

## Fases 3 y 4 del plan original (Gemini): POSPUESTAS

Las fases de patrones abstractos (Template Method, TypedDict, mypy) son valiosas pero no prioritarias para un TFG con tiempo justo. Las dejo documentadas aquí para después de la defensa si quieres profundizar en diseño de software.

---

## Cómo trabajar en cada paso

1. Lee el archivo implicado antes de tocar nada.
2. Intenta el cambio tú solo, aunque sea mal.
3. Muéstramelo y te digo qué corregir y por qué.
4. Ejecuta los tests antes y después.

Si en algún momento un cambio te lleva más de una sesión y no ves el final, para y dímelo. Antes del TFG, la funcionalidad manda.
