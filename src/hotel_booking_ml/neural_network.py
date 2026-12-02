"""Red neuronal de Keras con la forma de un modelo de scikit-learn."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from tensorflow.keras import layers, models, utils
from tensorflow.keras.callbacks import EarlyStopping


class KerasNeuralNetwork(ClassifierMixin, BaseEstimator):
    """Red neuronal de Keras con la forma de un modelo de scikit-learn.

    Args:
        units_h1 (int): Neuronas de la primera capa oculta.
        units_h2 (int): Neuronas de la segunda capa oculta.
        dropout (float): Proporción de neuronas que se apagan en cada capa.
        epochs (int): Número máximo de épocas.
        batch_size (int): Tamaño del lote.
        patience (int): Épocas sin mejora antes de parar (EarlyStopping).
        random_state (int): Semilla para que el resultado se repita.
    """

    def __init__(
        self,
        units_h1: int = 64,
        units_h2: int = 32,
        dropout: float = 0.3,
        epochs: int = 100,
        batch_size: int = 32,
        patience: int = 10,
        random_state: int = 42,
    ):
        self.units_h1 = units_h1
        self.units_h2 = units_h2
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: pd.Series) -> "KerasNeuralNetwork":
        """Construye y entrena la red.

        Args:
            X (np.ndarray): Datos de entrenamiento ya preprocesados.
            y (pd.Series): Variable dependiente (0 o 1).

        Returns:
            KerasNeuralNetwork: El propio modelo entrenado.
        """
        utils.set_random_seed(self.random_state)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        # Definimos la arquitectura del modelo
        self.model_ = models.Sequential(
            layers=[
                layers.Input(shape=(X.shape[1],), name="entrada"),
                layers.Dense(self.units_h1, activation="relu", name="h1"),
                layers.Dropout(self.dropout),
                layers.Dense(self.units_h2, activation="relu", name="h2"),
                layers.Dropout(self.dropout),
                layers.Dense(1, activation="sigmoid", name="o1"),
            ]
        )

        # Compilamos el modelo
        self.model_.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        # Paramos si la pérdida de validación deja de mejorar
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=self.patience,
            restore_best_weights=True,
        )

        # Entrenamos y guardamos el historial de la pérdida
        history = self.model_.fit(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.2,
            callbacks=[early_stopping],
            verbose=1,
        )
        self.history_ = history.history
        print(f"Red neuronal entrenada en {len(self.history_['loss'])} épocas")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Devuelve la probabilidad de cada clase.

        Args:
            X (np.ndarray): Datos ya preprocesados.

        Returns:
            np.ndarray: Dos columnas: probabilidad de 0 y de 1.
        """
        prob_cancelar = self.model_.predict(X, verbose=0).ravel()
        return np.column_stack([1 - prob_cancelar, prob_cancelar])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice 0 o 1 con un umbral de 0,5.

        Args:
            X (np.ndarray): Datos ya preprocesados.

        Returns:
            np.ndarray: 1 si se predice cancelación, 0 si no.
        """
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
