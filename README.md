### Predicción de cancelaciones de reservas hoteleras mediante Machine Learning

## Autores

- Jorge Veiga Chouciño
- Julio Limberg Rivera Ricaldes

## Problema de negocio

Los hoteles necesitan anticipar las cancelaciones de reservas para mejorar la planificación de su ocupación y optimizar la gestión de su disponibilidad.

## Objetivo general

Desarrollar un sistema automático de clasificación binaria capaz de estimar la probabilidad de cancelación de una reserva hotelera a partir de sus características, utilizando diferentes algoritmos de Machine Learning.

## Resultado esperado

Obtener un modelo que identifique las reservas con mayor riesgo de cancelación, proporcionando información que permita al hotel anticiparse y tomar mejores decisiones operativas y comerciales.

## Datos

El dataset utilizado contiene información relacionada con reservas hoteleras. Entre sus variables se incluyen el tipo de hotel, la antelación de la reserva, fechas de llegada, duración de la estancia, número de adultos, niños y bebés, tipo de comida, país de origen, segmento de mercado, canal de distribución, historial del cliente, tipo de habitación, tipo de depósito, agente, empresa, precio medio diario y estado final de la reserva. La variable objetivo es is_canceled, donde 0 indica que la reserva no fue cancelada y 1 que sí fue cancelada.

En las primeras observaciones del archivo también se aprecia la presencia de valores ausentes en columnas como company, agent, country y children, por lo que será necesario tratar estos casos durante el preprocesamiento.

## Variable objetivo

is_canceled: variable objetivo binaria.

0 = reserva no cancelada
Devuelve la clase, la etiqueta y la probabilidad de cancelar.
1 = reserva cancelada

## Consideraciones

Algunas variables describen características de la reserva en el momento de la solicitud, mientras que otras aportan información del resultado final. Por ello, durante el modelado se deberá evitar el uso de variables que puedan provocar fuga de información (Data Leakage) y sesgar la predicción.

## Qué hemos hecho con los datos

- **Fuga de información:** quitamos `reservation_status` ya que parece que puede indicar lo mismo que `is_canceled`, `reservation_status_date` porque es una fecha de posterior de la reserva y `assigned_room_type` ya que la habitación se asigna al llegar.
- **Limpieza:** quitamos los duplicados, los `adr` negativos o exagerados, las reservas sin huéspedes y las de 0 noches. Pasamos de 119.390 filas a 86.637, con un 27,7% de canceladas.
- **Nulos:** `children` a 0, `country` a "Unknown", `agent` pasa a texto con "Sin agente" y de `company` solo nos quedamos con si tiene empresa o no creando la columna `tiene_empresa`.
- **Preprocesado:** escalado de las numéricas y one-hot de las categóricas, todo dentro de un `Pipeline` de scikit-learn que se ajusta solo con train.
- **Partición:** 80% train y 20% test, estratificado y con `random_state=42`.

## Estructura del proyecto

```text
hotel-booking-ml/
├── data/raw/                  # dataset original
├── models/tests/              # modelos entrenados (.pkl)
├── notebooks/exploration/     # EDA y pruebas de modelos
├── outputs/
│   ├── figures/               # matrices de confusión y curva ROC
│   └── metrics/               # tablas de métricas
└── src/hotel_booking_ml/
    ├── config.py              # rutas, columnas e hiperparámetros
    ├── data_loader.py         # carga, limpieza y split
    ├── preprocessing.py       # ColumnTransformer
    ├── neural_network.py      # red neuronal de Keras
    ├── model_trainer.py       # script principal, entrena los 5 modelos
    ├── evaluator.py           # métricas y gráficos
    └── predictor.py           # predicciones con un modelo guardado
```

## Cómo ejecutarlo

Hace falta **Python 3.12**.

### Instalación con uv

```bash
git clone https://github.com/limberg/hotel-booking-ml.git
cd hotel-booking-ml
uv sync
```

`uv sync` crea el entorno virtual `.venv` e instala las librerías.

### Entrenar y evaluar los modelos

```bash
uv run python -m hotel_booking_ml.model_trainer
```

Este comando lanza todo el flujo: carga los datos, los limpia, los separa en train y test, entrena los 5 modelos, los guarda en `models/tests/` y los evalúa. Al final elige el mejor según el F1 y lo guarda en `models/best_model.pkl`. Las métricas se guardan en `outputs/metrics/` y los gráficos en `outputs/figures/`.

### Predecir reservas nuevas

```python
from hotel_booking_ml.data_loader import load_raw_data
from hotel_booking_ml.predictor import load_best_model, predict_bookings

reservas = load_raw_data().head(5)
print(predict_bookings(load_best_model(), reservas))
```

Esto usa el mejor modelo. Para probar otro, se puede usar `predict_with_saved_model("xgboost", reservas)` con su nombre.

Las reservas pueden venir tal cual del CSV, el predictor ya las prepara antes de predecir. 

### Notebooks

```bash
uv run jupyter lab
```

## Resultados

Resultados de los 5 modelos sobre el grupo de test:

| Modelo | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Regresión logística | 0,799 | 0,684 | 0,508 | 0,583 | 0,854 |
| Árbol de decisión | 0,800 | 0,641 | 0,632 | 0,637 | 0,750 |
| **Random Forest** | **0,847** | **0,767** | 0,645 | **0,701** | **0,909** |
| XGBoost | 0,839 | 0,751 | 0,627 | 0,684 | 0,902 |
| Red neuronal (Keras) | 0,844 | 0,748 | **0,656** | 0,699 | 0,906 |

La accuracy sola no nos vale, porque si dijéramos siempre "no cancela" ya acertaríamos un 72%. Por eso la métrica principal es el **F1 de las canceladas**, que junta cuántas cancelaciones encuentra el modelo y cuántas veces acierta cuando dice que cancela. Como métrica secundaria miramos el AUC-ROC.

En `notebooks/exploration/pruebas_modelos.ipynb` probamos otros hiperparámetros, `GridSearchCV` con la regresión logística y el árbol, y `RandomizedSearchCV` con el Random Forest. El árbol mejora bastante, pero el Random Forest con los parámetros por defecto sigue siendo el mejor.

## Conclusiones

- El **Random Forest** es el mejor modelo: tiene el F1 y el AUC más altos. La red neuronal y XGBoost se quedan muy cerca.
- La regresión logística es la que peor detecta las cancelaciones con un recall de 0,51.
- El árbol de decisión solo tiene el AUC más bajo. Seguramente sobreajusta, porque crece sin límite de profundidad. Al juntar muchos árboles con Random Forest el problema se reduce.
- Todos los modelos tienen más problemas con el recall que con la precision, de las cancelaciones reales, cuántas se detectan.
- Limitaciones: `Non Refund` cancela casi siempre (94,7%), y casi todas esas reservas son de Portugal, así que puede que no generalice a otros hoteles. Además, algunos duplicados que quitamos podrían ser reservas reales distintas, porque no hay un ID de reserva.