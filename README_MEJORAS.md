# Propuestas de Mejora y Ruta de Aprendizaje (TFG F1 Time Series)

Este documento nace con un doble objetivo:
1. **Simplificar y refactorizar** la arquitectura actual del proyecto para que sea más legible, mantenible y profesional.
2. **Crear una Ruta de Aprendizaje Autodidacta** basada en Jupyter Notebooks para recuperar el control sobre el código, entender matemáticamente qué hace la inteligencia artificial y aprender los conceptos subyacentes de FastF1, Feature Engineering y Machine Learning aplicado a series temporales.

---

## Parte 1: Propuestas de Simplificación Arquitectónica

El proyecto actual funciona bien automatizando un pipeline complejo en 8 fases, pero la complejidad ha crecido hasta el punto en que el flujo de datos es difícil de seguir (una "caja negra"). Para mejorar esto, se proponen las siguientes refactorizaciones:

### 1. Desacoplamiento de la Configuración (`config.py`)
Actualmente, `config.py` mezcla variables de entorno, hiperparámetros de Machine Learning, selecciones de pilotos/años y controles de ejecución de fases.
*   **Propuesta:** Migrar la configuración estática a archivos `YAML` (ej. `config/model_params.yaml`, `config/pipeline.yaml`). Mantener en Python solo la validación de estos archivos (usando librerías como `Pydantic`).
*   **Beneficio:** Permite ejecutar diferentes experimentos modificando solo un archivo de texto, sin tocar código Python.

### 2. Modularización de la Ingeniería de Características (`data_pipeline.py`)
El archivo `data_pipeline.py` centraliza demasiada lógica matemática y de transformación.
*   **Propuesta:** Dividir este módulo en submódulos especializados dentro de una nueva carpeta `src/features/`:
    *   `src/features/physics.py`: Cálculos de aceleración, ángulos, distancias.
    *   `src/features/tsfel_extraction.py`: Aislamiento de la lógica pesada de TSFEL.
    *   `src/features/targets.py`: Creación de la variable objetivo (`y_delta_d_1s`).
*   **Beneficio:** Código más limpio, funciones más cortas y fáciles de testear unitariamente.

### 3. Estandarización de I/O (Lectura/Escritura de Datos)
Cada fase del pipeline (ej. `build_dataset.py`, `detect_anomalies.py`) implementa su propia lógica para leer y guardar archivos `.parquet`.
*   **Propuesta:** Crear una clase o módulo `src/data_io.py` dedicado exclusivamente a cargar particiones de Parquet, guardar resultados incrementales y manejar las rutas del sistema de archivos de forma segura.
*   **Beneficio:** Se elimina el código repetitivo (*boilerplate*) y se centraliza el manejo de errores de lectura/escritura.

---

## Parte 2: Ruta de Aprendizaje Autodidacta (De "Caja Negra" a Experto)

Para solucionar la sensación de que "la IA programa todo y no me entero de lo que pasa", el siguiente paso en este proyecto es construir un entorno interactivo. 

Se propone crear una carpeta `notebooks/` que contendrá un curso práctico dividido en 4 fases. En lugar de ejecutar el pipeline entero, el objetivo es **hacer el proceso a mano, línea a línea, visualizando los resultados paso a paso.**

### 📘 Notebook 1: Jugando con FastF1 (Extracción y Exploración)
*   **Objetivo:** Entender la API de FastF1 sin la abstracción del pipeline.
*   **Práctica sugerida:** 
    1. Descargar una única sesión (ej. Qualy de Bahréin 2023).
    2. Cargar la telemetría de un solo piloto (ej. Alonso).
    3. Plotear la velocidad (`Speed`) contra la distancia (`Distance`) usando `matplotlib`.
    4. Identificar visualmente dónde frena y dónde acelera el coche.

### 📘 Notebook 2: Feature Engineering a Mano (Física y TSFEL)
*   **Objetivo:** Desmitificar las fórmulas matemáticas y la creación de variables complejas.
*   **Práctica sugerida:**
    1. Seleccionar una recta del circuito.
    2. Calcular manualmente la aceleración derivando la velocidad respecto al tiempo (recrear la lógica de `data_pipeline.py`).
    3. Pasar una pequeña ventana de datos (ej. 3 segundos) por la librería `TSFEL` e inspeccionar el diccionario resultante. ¿Qué significa la energía espectral o la varianza en ese contexto?

### 📘 Notebook 3: Prediciendo el Futuro (Regresión Simple)
*   **Objetivo:** Entender cómo aprende el modelo de Machine Learning y cómo se crea el *Target*.
*   **Práctica sugerida:**
    1. Aislar los datos de una sola vuelta.
    2. Crear manualmente la columna `y_delta_d_1s` (desplazando la distancia 1 segundo al futuro).
    3. Entrenar un `RandomForestRegressor` básico de `scikit-learn` en esa única vuelta.
    4. Predecir y plotear: Predicción vs. Realidad.

### 📘 Notebook 4: Cazando Anomalías y Residuos
*   **Objetivo:** Comprender matemáticamente qué es una anomalía en este contexto.
*   **Práctica sugerida:**
    1. Tomar las predicciones del Notebook 3 y restar los valores reales para obtener los **residuos**.
    2. Graficar la distribución (histograma) de los residuos.
    3. Definir un umbral (ej. percentil 99) "a ojo" y marcar en la gráfica de telemetría los puntos exactos que superan ese umbral.
    4. *Opcional:* Implementar un detector ADWIN simple con la librería `River` sobre ese array de residuos para ver cómo detecta el "drift".

---
*Este documento marca el inicio de una fase de refactorización y estudio profundo. Cuando estés listo, puedes pedir la creación del primer Notebook para comenzar la ruta de aprendizaje interactivo.*
