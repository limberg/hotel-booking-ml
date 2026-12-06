## Justificación del problema

El proyecto se centra en un problema de clasificación binaria, cuyo objetivo es predecir si una reserva hotelera será cancelada o no. Esta elección permite abordar una necesidad real de negocio: anticipar cancelaciones para mejorar la planificación de la ocupación, la gestión operativa y la toma de decisiones del hotel. El documento de la práctica especifica precisamente que se debe diseñar un sistema automático para entrenar, evaluar y comparar distintos modelos de clasificación binaria.

En el dataset, la variable objetivo es "is_canceled", donde 0 indica que la reserva no fue cancelada y 1 que sí lo fue. Esto convierte el problema en una tarea clara de predicción supervisada, donde el modelo aprende patrones históricos para estimar el riesgo de cancelación de nuevas reservas.

## Análisis exploratorio de datos (EDA)

El dataset contiene una estructura rica para el análisis, con variables relacionadas con la reserva, el cliente, el canal de distribución y el estado final de la reserva. En las primeras observaciones ya se aprecia la presencia de valores ausentes en columnas como company, agent, country y children, por lo que será necesario tratarlas antes del modelado.

Durante el EDA se identificaron varios aspectos relevantes:

La variable objetivo presenta desbalance moderado, con más reservas no canceladas que canceladas.

Existen filas duplicadas, por lo que será necesario revisar si corresponden a registros repetidos reales o a duplicados del fichero.

Algunas variables numéricas, como lead_time y adr, muestran valores extremos, por lo que conviene analizarlas con cuidado antes de decidir su tratamiento.

lead_time resulta especialmente interesante porque mide la antelación con la que se realiza una reserva.

Variables como hotel, market_segment, deposit_type y customer_type aportan información útil para comparar el comportamiento de las cancelaciones.

La comparación entre hoteles muestra diferencias de comportamiento, lo que refuerza la utilidad de estas variables para el modelado.

A nivel interpretativo, el EDA permite concluir que el problema está bien planteado para un enfoque predictivo, ya que existen variables potencialmente explicativas y una variable objetivo clara. Además, el análisis descriptivo justifica decisiones futuras de preprocesamiento, como el tratamiento de nulos, duplicados, outliers y codificación de variables categóricas.

## Conclusión

El objetivo del proyecto es construir un sistema capaz de estimar el riesgo de cancelación de una reserva hotelera a partir de sus características. El análisis exploratorio confirma que el dataset es adecuado para este propósito y que existen patrones que pueden aprovecharse en modelos de Machine Learning para comparar distintos algoritmos y seleccionar el más efectivo.

## Diseño del sistema

El sistema se ha diseñado siguiendo una arquitectura modular para separar de forma clara las responsabilidades de cada componente. La estructura propuesta organiza el proyecto en una carpeta `src` con módulos específicos para configuración, carga de datos, preprocesamiento, entrenamiento, evaluación y predicción, además de una organización separada para los notebooks de exploración y resultados finales. 

### Estructura general

La solución se divide en tres niveles principales:

- **Capa de datos y preparación**: se encarga de cargar el dataset, limpiar los registros y preparar las variables.
- **Capa de modelado**: entrena varios clasificadores y guarda los modelos resultantes.
- **Capa de evaluación e inferencia**: compara el rendimiento de los modelos y permite hacer predicciones sobre nuevas reservas.

### Módulos principales

#### `config.py`
Centraliza rutas, constantes de columnas y parámetros de experimentación. Esta centralización facilita el mantenimiento del proyecto y evita repetir valores en distintos archivos.

#### `data_loader.py`
Se utiliza para cargar los datos y realizar la limpieza inicial. En esta fase se eliminan duplicados, se revisan columnas no útiles para el modelado y se prepara el dataset para el análisis posterior.

#### `preprocessing.py`
Contiene el preprocesamiento necesario para el modelado. En la implementación actual, el transformador se construye con `ColumnTransformer` y separa el tratamiento de variables numéricas, la variable `adr`, las variables binarias y las categóricas. Además, incorpora imputación, escalado y codificación one-hot.

#### `model_trainer.py`
Este módulo define los modelos a entrenar y el flujo principal de entrenamiento. La función `get_models()` devuelve el conjunto de clasificadores a probar, `train_model()` construye el pipeline completo con preprocesado y estimador, y `main()` coordina la carga, limpieza, partición y entrenamiento de los modelos.  

#### `evaluator.py`
Evalúa los modelos entrenados sobre el conjunto de prueba y calcula métricas como accuracy, precision, recall, F1-score y ROC-AUC. También genera matrices de confusión y curvas ROC comparativas para visualizar el comportamiento de cada algoritmo.

#### `predictor.py`
Permite cargar un modelo previamente guardado y realizar predicciones sobre nuevas reservas. Este módulo está pensado para la fase de inferencia y reutiliza el pipeline ya entrenado, incluyendo el preprocesamiento.

### Organización de notebooks

Los notebooks se dividen en dos carpetas:

- **`notebooks/exploration/`**: contiene el análisis exploratorio inicial y las pruebas de modelos.
- **`notebooks/finales/`**: contiene las versiones definitivas del análisis y la comparativa final de modelos.

Esta separación permite distinguir entre el trabajo experimental y la documentación final del proyecto.

### Flujo de ejecución

El funcionamiento del sistema sigue el siguiente orden:

1. Carga del dataset.
2. Limpieza inicial de datos.
3. División en conjuntos de entrenamiento y prueba.
4. Construcción del preprocesamiento.
5. Entrenamiento de los modelos.
6. Evaluación sobre el conjunto de prueba.
7. Guardado de métricas, figuras y modelos.
8. Predicción sobre nuevas observaciones con el modelo seleccionado.

### Beneficios del diseño

Este diseño aporta varias ventajas:

- **Modularidad**: cada archivo cumple una función concreta.
- **Reutilización**: el mismo preprocesamiento se aplica a todos los modelos.
- **Mantenibilidad**: los cambios en rutas, parámetros o columnas se realizan en un solo lugar.
- **Trazabilidad**: los resultados de entrenamiento y evaluación se guardan en archivos separados.
- **Escalabilidad**: permite añadir nuevos modelos o nuevos experimentos sin reescribir todo el proyecto.

En conjunto, el diseño del sistema busca una solución clara, ordenada y reproducible para la predicción de cancelaciones hoteleras.