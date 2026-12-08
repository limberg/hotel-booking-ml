## Roles

- **Julio Limberg Rivera Ricaldes:** estructura del repositorio y entorno, EDA inicial, modelos de regresión logística, árbol de decisión y Random Forest, optimización de hiperparámetros con GridSearchCV y RandomizedSearchCV,  evaluación con métricas, matrices de confusión y curva ROC, predictor, informe: justificación, EDA y diseño del sistema.
- **Jorge Veiga Chouciño:** limpieza y preparación de datos, preprocesado con ColumnTransformer, script principal de entrenamiento con Pipeline, modelos XGBoost y red neuronal con Keras, notebook de comparativa de modelos, README, informe.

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

## Resultados y elección final

Entrenamos los 5 modelos con los mismos datos de train y el mismo preprocesado, y los evaluamos con el mismo test. Así la comparación es justa.

| Modelo | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Regresión logística | 0,799 | 0,684 | 0,508 | 0,583 | 0,854 |
| Árbol de decisión | 0,800 | 0,641 | 0,632 | 0,637 | 0,750 |
| **Random Forest** | **0,847** | **0,767** | 0,645 | **0,701** | **0,909** |
| XGBoost | 0,839 | 0,751 | 0,627 | 0,684 | 0,902 |
| Red neuronal (Keras) | 0,844 | 0,748 | **0,656** | 0,699 | 0,906 |

La accuracy sola no nos sirve, porque diciendo siempre "no cancela" ya se acierta un 72%. Por eso la métrica principal es el **F1 de las canceladas**, que tiene en cuenta a la vez cuántas cancelaciones encuentra el modelo (recall) y cuántas veces acierta cuando dice que cancela (precision). Al hotel le importan los dos errores: si no ve una cancelación se queda con la habitación vacía, y si da una falsa alarma puede vender una habitación de más. Como métrica secundaria usamos el AUC-ROC, que mide lo bien que ordena las reservas de más a menos riesgo sin depender del umbral de 0,5.

Las matrices de confusión de cada modelo y la curva ROC comparativa están en `outputs/figures/`.

### Por qué gana cada uno

- **Regresión logística:** es la que menos cancelaciones encuentra (recall de 0,51). Es un modelo lineal y seguramente aquí las relaciones entre las variables y la cancelación no lo son tanto.
- **Árbol de decisión:** tiene el AUC más bajo (0,750). Lo dejamos crecer sin límite de profundidad y se aprende demasiado bien el train. En las pruebas con `GridSearchCV` la mejor profundidad fue 10 y el F1 subió a 0,670 y el AUC a 0,889, lo que confirma que el problema era ese.
- **Random Forest:** junta muchos árboles entrenados con partes distintas de los datos y hace que voten, así se compensan los errores de cada árbol. Es el mejor en F1, AUC, accuracy y precision. En las pruebas se uso `RandomizedSearchCV` pero aun asi no supero a los parametros predeterminados.
- **XGBoost:** va muy cerca del Random Forest. Seguramente jugando con más hiperparámetros podría mejorar.
- **Red neuronal:** también muy cerca, y es la que más cancelaciones encuentra (recall de 0,656). Paró sola en la época 24 por el EarlyStopping. El problema es que tarda más en entrenar y es más difícil de explicar.

### Elección final

El script principal elige solo el modelo con el F1 más alto y lo guarda en `models/best_model.pkl`, que es el que usa el predictor. Sale el **Random Forest**, con un F1 de 0,701, y además también tiene el AUC más alto (0,909), así que gana con las dos métricas. Además entrena rápido y con `feature_importances_` se puede ver qué variables pesan más.

Las que más usa son la antelación (`lead_time`, 12,5%), el precio por noche (`adr`, 8,2%), el día del mes de llegada, las peticiones especiales y si la reserva es de Portugal. Cuadra con lo que vimos en el EDA. El gráfico está en `outputs/figures/random_forest_feature_importances.png`.

Su matriz de confusión en test es:

| | Predice no cancela | Predice cancela |
|---|---|---|
| **No cancela** | 11.591 | 940 |
| **Cancela** | 1.704 | 3.093 |

O sea, de 4.797 cancelaciones detecta 3.093 y se le escapan 1.704, y da 940 falsas alarmas.

En las pruebas probamos también otros hiperparámetros, `GridSearchCV` para Decission Tree y `RandomizedSearchCV` para el Random Forest, pero salió peor que con los parámetros por defecto (F1 de 0,622). Al limitarle la profundidad se vuelve más prudente, cuando dice que cancela acierta más, pero se le escapan muchas más cancelaciones.

## Reflexión crítica

### Limitaciones

- **`Non Refund`:** las reservas sin reembolso cancelan un 94,7%, algo muy raro (lo normal sería que cancelaran menos, porque pierden el dinero). Casi todas son de Portugal y muchas de grupos, así que el modelo puede estar aprendiendo algo propio de estos hoteles que no sirva para otros.
- **Duplicados:** quitamos 31.994 filas duplicadas. Como no hay un ID de reserva, puede que algunas fueran reservas reales distintas con los mismos datos, por ejemplo de un grupo. Al quitarlas la cancelación baja del 37% al 27,5%, así que esta decisión cambia bastante los datos.
- **Recall mejorable:** el mejor modelo se deja un 35% de las cancelaciones sin detectar. Si para el hotel es más grave no ver una cancelación que dar una falsa alarma, habría que mejorar esto.
- **Umbral fijo:** usamos 0,5 para decidir si cancela o no, sin pensar en cuánto le cuesta al hotel cada tipo de error.

### Mejoras

- **Mover el umbral:** bajarlo de 0,5 haría que el modelo encontrara más cancelaciones a cambio de más falsas alarmas. Lo ideal sería elegirlo según lo que le cueste al hotel cada error.
- **Ajustar más los hiperparámetros:** sobre todo de XGBoost y la red neuronal, que van muy cerca del Random Forest.
- **Validación cruzada:** comparar los modelos con validación cruzada además del test, para ver si las diferencias entre ellos son reales o salen por cómo cayó el split.
- **Nuevas variables:** por ejemplo el total de noches o de huéspedes, o si la reserva es en temporada alta.
