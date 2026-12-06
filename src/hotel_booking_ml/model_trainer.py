"""Entrenamiento de los modelos. Es el script principal del proyecto."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from hotel_booking_ml.config import (
    LOGISTIC_REGRESSION_PARAMS,
    MODELS_TESTS_DIR,
    NEURAL_NETWORK_PARAMS,
    PROJECT_ROOT,
    RANDOM_STATE,
    XGBOOST_PARAMS,
)
from hotel_booking_ml.data_loader import (
    clean_data,
    load_raw_data,
    split_data,
)
from hotel_booking_ml.evaluator import evaluate_models
from hotel_booking_ml.neural_network import KerasNeuralNetwork
from hotel_booking_ml.preprocessing import build_preprocessor


def get_models() -> dict:
    """Devuelve los modelos que se van a entrenar.

    Returns:
        dict: Nombre del modelo -> estimador de scikit-learn sin entrenar.
    """
    return {
        "logistic_regression": LogisticRegression(
            **LOGISTIC_REGRESSION_PARAMS,
            random_state=RANDOM_STATE,
        ),
        "decision_tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            **XGBOOST_PARAMS,
            random_state=RANDOM_STATE,
        ),
        "neural_network": KerasNeuralNetwork(
            **NEURAL_NETWORK_PARAMS,
            random_state=RANDOM_STATE,
        ),
    }


def save_model(modelo: Pipeline, nombre: str) -> Path:
    """Guarda un modelo entrenado en la carpeta models/tests.

    Args:
        modelo (Pipeline): Pipeline entrenado (preprocesado + modelo).
        nombre (str): Nombre del modelo, se usa como nombre del archivo.

    Returns:
        Path: Ruta del archivo .pkl guardado.
    """
    MODELS_TESTS_DIR.mkdir(parents=True, exist_ok=True)

    ruta = MODELS_TESTS_DIR / f"{nombre}.pkl"
    joblib.dump(modelo, ruta)
    print(f"Modelo guardado en: {ruta.relative_to(PROJECT_ROOT)}")

    return ruta


def train_model(
    nombre: str,
    estimador: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Entrena un modelo junto con el preprocesado y lo guarda.

    Args:
        nombre (str): Nombre del modelo.
        estimador (BaseEstimator): Modelo de scikit-learn sin entrenar.
        X_train (pd.DataFrame): Variables independientes de entrenamiento.
        y_train (pd.Series): Variable dependiente de entrenamiento.

    Returns:
        Pipeline: Pipeline entrenado (preprocesado + modelo).
    """
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimador),
        ]
    )

    print(f"Entrenando {nombre}...")
    pipeline.fit(X_train, y_train)
    save_model(pipeline, nombre)

    return pipeline


def main() -> dict:
    """Lanza el flujo completo: carga, limpieza, split y entrenamiento.

    Returns:
        dict: Nombre del modelo -> Pipeline entrenado.
    """
    # 1. Cargar datos
    df = load_raw_data()

    # 2. Limpieza
    df_limpio = clean_data(df)

    # 3. Separar entrenamiento y prueba
    X_train, X_test, y_train, y_test = split_data(df_limpio)

    # 4. Entrenar modelos
    modelos_entrenados = {}
    for nombre, estimador in get_models().items():
        modelos_entrenados[nombre] = train_model(
            nombre, estimador, X_train, y_train
        )

    # 5. Evaluar modelos
    results_df = evaluate_models(
        models=modelos_entrenados,
        X_test=X_test,
        y_test=y_test,
    )

    # 6. Mostrar resultados
    print("\nResultados de la evaluación:")
    print(results_df.round(4))

    return modelos_entrenados


if __name__ == "__main__":
    main()
