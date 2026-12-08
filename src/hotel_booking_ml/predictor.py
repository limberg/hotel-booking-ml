import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from hotel_booking_ml.config import BEST_MODEL_PATH, MODELS_TESTS_DIR
from hotel_booking_ml.data_loader import prepare_features


def load_model(model_name: str) -> Pipeline:
    """Carga un modelo previamente entrenado.

    Args:
        model_name (str):
            Nombre del modelo guardado, por ejemplo:
            'logistic_regression', 'decision_tree', etc.

    Return:
        Pipeline:
            Pipeline entrenado y guardado en formato .pkl.
    """

    model_path = MODELS_TESTS_DIR / f"{model_name}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return joblib.load(model_path)


def load_best_model() -> Pipeline:
    """Carga el mejor modelo, el que elige el entrenamiento.

    Returns:
        Pipeline: Pipeline del mejor modelo guardado en best_model.pkl.
    """
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {BEST_MODEL_PATH}")

    return joblib.load(BEST_MODEL_PATH)


def predict_bookings(
    model: Pipeline,
    bookings: pd.DataFrame,
) -> pd.DataFrame:
    """Predice la cancelación de nuevas reservas.

    Args:
        model (Pipeline):
            Pipeline entrenado que incluye preprocesado + modelo.
        bookings (pd.DataFrame):
            Nuevas observaciones con las mismas variables predictoras
            usadas durante el entrenamiento.

    Return:
        DataFrame con:
        - prediction: clase predicha (0 o 1)
        - prediction_label: etiqueta legible
        - cancellation_probability: probabilidad de cancelación
    """

    if not isinstance(bookings, pd.DataFrame):
        raise TypeError("bookings must be a DataFrame")

    if bookings.empty:
        raise ValueError("No bookings provided")

    bookings_prepared = prepare_features(bookings)

    predictions = model.predict(bookings_prepared)

    probabilities = model.predict_proba(bookings_prepared)[:, 1]

    results = pd.DataFrame(index=bookings.index)

    results["prediction"] = predictions

    results["prediction_label"] = results["prediction"].map(
        {
            0: "No cancelada",
            1: "Cancelada",
        }
    )

    results["cancellation_probability"] = probabilities

    return results


def predict_with_saved_model(
    model_name: str,
    bookings: pd.DataFrame,
) -> pd.DataFrame:
    """Carga un modelo y realiza predicciones.

    Args:
        model_name (str):
            Nombre del modelo guardado en disco.
        bookings (pd.DataFrame):
            Nuevas reservas a predecir.

    Return:
        pd.DataFrame:
            Resultado de las predicciones del modelo.
    """

    model = load_model(model_name)

    return predict_bookings(model, bookings)
