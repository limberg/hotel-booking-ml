from pathlib import Path

# Rutas
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "dataset_practica_final.csv"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_TESTS_DIR = MODELS_DIR / "tests"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
RESULTS_TABLE_PATH = METRICS_DIR / "resultados_modelos.csv"
PRIMARY_METRIC = "f1_score"

# Número de variables que se muestran en el gráfico de importancias
TOP_FEATURES = 15

# Aleatoriedad y partición de los datos
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Variable dependiente
TARGET = "is_canceled"

# Fuga de información
LEAKAGE_COLS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
]

# Limpieza de filas
ADR_MIN = 0
ADR_MAX = 1000
MIN_GUESTS = 1
MIN_NIGHTS = 1

# Nulos y variables nuevas
CHILDREN_FILL_VALUE = 0
COUNTRY_MISSING_LABEL = "Unknown"
AGENT_MISSING_LABEL = "Sin agente"

COMPANY_COL = "company"
HAS_COMPANY_COL = "tiene_empresa"

# Columnas que usará el modelo
NUMERIC_COLS = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

BINARY_COLS = [
    "is_repeated_guest",
    HAS_COMPANY_COL,
]

CATEGORICAL_COLS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "customer_type",
]

FEATURE_COLS = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS

# Preprocesado
ONEHOT_MIN_FREQUENCY = 100

# Decision Tree
EXPERIMENTAL_PARAMS_DECISION_TREE = {
    "max_depth": 5,
    "min_samples_leaf": 10,
}

# Random Forest
EXPERIMENTAL_PARAMS_RANDOM_FOREST = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "n_jobs": -1,
}

# Logistic Regression
# Base parameters
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 1000,
}
# Experimental parameters
EXPERIMENTAL_PARAMS_LOGISTIC_REGRESSION = {
    "max_iter": 2000,
    "C": 0.5,
}

# =====================================================
# GRID SEARCH CONFIGURATION
# =====================================================

# Decision Tree
PARAM_GRID_DECISION_TREE = {
    "model__max_depth": [3, 5, 7, 10, None],
    "model__min_samples_leaf": [1, 5, 10],
    "model__min_samples_split": [2, 5, 10],
}

# Random Forest
PARAM_GRID_RANDOM_FOREST = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [10, 15],
    "model__min_samples_split": [2, 10],
    "model__min_samples_leaf": [1, 5],
}

# Logistic Regression
PARAM_GRID_LOGISTIC_REGRESSION = {
    "model__C": [0.01, 0.1, 1.0, 10.0],
    "model__solver": ["lbfgs", "liblinear"],
}

# GridSearchCV general configuration
GRID_SEARCH_CV = 5
GRID_SEARCH_SCORING = "f1"
GRID_SEARCH_N_JOBS = -1
GRID_SEARCH_VERBOSE = 1

# RandomizedSearchCV
RANDOM_SEARCH_N_ITER = 5
RANDOM_SEARCH_SCORING = "f1"
RANDOM_SEARCH_CV = 2
RANDOM_SEARCH_N_JOBS = 1
RANDOM_SEARCH_VERBOSE = 2


XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.1,
    "eval_metric": "logloss",
}

NEURAL_NETWORK_PARAMS = {
    "units_h1": 64,
    "units_h2": 32,
    "dropout": 0.3,
    "epochs": 100,
    "batch_size": 32,
    "patience": 10,
}
