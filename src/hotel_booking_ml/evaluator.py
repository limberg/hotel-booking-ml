import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from hotel_booking_ml.config import (
    FIGURES_DIR,
    METRICS_DIR,
    PRIMARY_METRIC,
    PROJECT_ROOT,
    RESULTS_TABLE_PATH,
)


def get_prediction_probabilities(
    model: BaseEstimator,
    X_test: pd.DataFrame,
) -> np.ndarray:
    """Obtiene las probabilidades de cancelación.

    Args:
        model (BaseEstimator):
            Modelo entrenado que debe implementar predict_proba().
        X_test (pd.DataFrame):
            Conjunto de datos de prueba con las variables predictoras.

    Returns:
        np.ndarray: Array con la probabilidad de cancelación
        para cada observación.
    """
    classes = list(model.classes_)
    positive_index = classes.index(1)

    return model.predict_proba(X_test)[:, positive_index]


def plot_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
) -> None:
    """Genera y guarda la matriz de confusion.

    Args:
        y_test (pd.Series):
            Valores reales de la variable objetivo.
        y_pred (np.ndarray):
            Predicciones del modelo (0 o 1).
        model_name (str):
            Nombre del modelo, usado para el título y el nombre del archivo.

    Return:
        None: Nada solo guarda la figura en la carpeta FIGURES_DIR.
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=["No cancelada", "Cancelada"],
        cmap="Blues",
        values_format="d",
        ax=ax,
    )

    ax.set_title(f"Matriz de confusion - {model_name}")

    fig.tight_layout()

    fig.savefig(FIGURES_DIR / f"{model_name}_confusion_matrix.png")

    plt.close(fig)


def plot_roc_curves(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Genera una curva ROC comparativa de todos los modelos.

    Args:
        models (dict):
            Diccionario con nombre del modelo -> modelo entrenado.
        X_test (pd.DataFrame):
            Conjunto de prueba con las variables predictoras.
        y_test (pd.Series):
            Valores reales de la variable objetivo.

    Return:
        None
        Guarda la figura ROC en FIGURES_DIR.
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 7))

    for model_name, model in models.items():
        # Obtener probabilidades de cancelación
        y_prob = get_prediction_probabilities(
            model,
            X_test,
        )

        # Calcular puntos de la curva ROC
        fpr, tpr, thresholds = roc_curve(
            y_test,
            y_prob,
            pos_label=1,
        )

        # Calcular AUC
        roc_auc = roc_auc_score(y_test, y_prob)

        # Dibujar curva
        ax.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC = {roc_auc:.3f})",
        )

    # Línea de referencia: clasificador aleatorio
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Clasificador aleatorio",
    )

    ax.set_title("Comparación de curvas ROC")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")

    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "roc_curve_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def evaluate_model(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    """Evalua un modelo y devuelve sus metricas.

    Args:
        model (BaseEstimator):
            Modelo entrenado ya ajustado con fit().
        X_test (pd.DataFrame):
            Variables predictoras del conjunto de prueba.
        y_test (pd.Series):
            Variable objetivo real del conjunto de prueba.
        model_name (str):
            Nombre del modelo, usado para identificar resultados y figuras.

    Return:
        dict: Diccionario con las métricas del modelo:
            accuracy, precision, recall, f1_score y roc_auc.
    """

    y_pred = model.predict(X_test)
    y_prob = get_prediction_probabilities(model, X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }

    plot_confusion_matrix(
        y_test,
        y_pred,
        model_name,
    )

    return metrics


def evaluate_models(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evalua todos los modelos y compara sus resultados.

    Args:
        models (dict):
            Diccionario con nombre del modelo -> modelo entrenado.
        X_train (pd.DataFrame):
            Conjunto de prueba con las variables predictoras.
        y_train (pd.Series):
            Valores reales de la variable objetivo.

    Returns:
            pd.Dataframe:
                Tabla con las métricas de todos los modelos evaluados..
    """

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for model_name, model in models.items():
        print(f"Evaluando {model_name}...")

        results[model_name] = evaluate_model(
            model,
            X_test,
            y_test,
            model_name,
        )

    results_df = pd.DataFrame(results).T
    results_df.index.name = "model"

    results_df.to_csv(RESULTS_TABLE_PATH)

    # Generar curva ROC comparativa
    plot_roc_curves(
        models,
        X_test,
        y_test,
    )

    print(
        "Métricas guardadas en: "
        f"{RESULTS_TABLE_PATH.relative_to(PROJECT_ROOT)}"
    )
    print("Curva ROC comparativa generada.")

    return results_df


def select_best_model(results_df: pd.DataFrame) -> str:
    """Elige el mejor modelo según la métrica principal.

    Args:
        results_df (pd.DataFrame): Tabla de métricas de `evaluate_models`,
            con un modelo por fila.

    Returns:
        str: Nombre del modelo con el valor más alto de PRIMARY_METRIC.
    """
    best_model_name = results_df[PRIMARY_METRIC].idxmax()
    best_score = results_df.loc[best_model_name, PRIMARY_METRIC]

    print(
        f"Mejor modelo: {best_model_name} "
        f"({PRIMARY_METRIC} = {best_score:.3f})"
    )

    return best_model_name
