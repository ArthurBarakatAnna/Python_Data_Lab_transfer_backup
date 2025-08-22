"""
models.py

Contains different machine learning models used for data analysis.
Each function represents a separate model.

"""
from lightgbm import LGBMRegressor, LGBMClassifier
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import AdaBoostClassifier,AdaBoostRegressor,RandomForestRegressor, ExtraTreesRegressor
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.linear_model import Ridge, LogisticRegression, LinearRegression,ElasticNet, HuberRegressor
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis, LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from config import DEFAULT_PARAMS  # Import hyperparameter defaults
import inspect  # Import inspect module to check function signatures

def get_model(model_name, task=None, model_params=None,seed = 42):
    """
    Initializes the correct model with given hyperparameters for either classification or regression.

    Args:
        model_name (str): Model name (e.g., "SVM", "XGBoost", "GMM").
        task (str): Either "classification" or "regression".
        model_params (dict): Hyperparameters for the model.

    Returns:
        model: Initialized (untrained) model.
    """
    if model_params is None:
        model_params = {}
    if task != "regression" and task != "classification":
        raise ValueError(f"Task {task} is not supported.")

    # Dictionary-based model selection (classification vs regression versions)
    model_constructors = {
        "XGBoost": {
            "regression": XGBRegressor,
            "classification": XGBClassifier,
        },
        "AdaBoost": {
            "regression": AdaBoostRegressor,
            "classification": AdaBoostClassifier
        },
        "CatBoost": {
            "regression": CatBoostRegressor,
            "classification": CatBoostClassifier
        },
        "Lightgbm": {
            "regression": LGBMRegressor,
            "classification": LGBMClassifier
        },
        "RandomForest": {
            "regression": RandomForestRegressor,
        },
        "ExtraTrees": {
            "regression": ExtraTreesRegressor,
        },
        "SVM": {
            "regression": SVR,
            "classification": SVC

        },
        "Ridge": {
            "regression": Ridge,
            "classification": Ridge
        },
        "ElasticNet": {
            "regression": ElasticNet,
        },
        "Huber": { # robut to outliers, flexible double loss fct for outliers
            "regression": HuberRegressor,
        },
        "Logistic": { #model only for classification, despite the name.
            "classification": LogisticRegression,
        },
        "LinearRegression": {
            "regression": LinearRegression,
        },
        "KNN": {
            "classification": KNeighborsClassifier
        },
        "Dummy": {
            "regression": DummyRegressor,
            "classification": DummyClassifier,
        },
        "GMM": {
            "classification": GaussianMixture
        },
        "NB": {
            "classification": GaussianNB
        },
        "QDA": {
            "classification": QuadraticDiscriminantAnalysis
        },

        "LDA": {
            "classification": LinearDiscriminantAnalysis
        }
    }

    # Ensure the model exists
    if model_name not in model_constructors:
        raise ValueError(f"Model {model_name} not recognized!")

    # Ensure the task is supported for this model
    if task not in model_constructors[model_name]:
        raise ValueError(f"Model {model_name} does not support task '{task}'.")

    # Get default parameters
    default_params = DEFAULT_PARAMS.get(model_name, {})

    # Merge user-defined parameters, keeping defaults for missing ones
    # {**dict1,**dict2} merges two dicts
    final_params = {**default_params, **{k: v for k, v in model_params.items() if k in default_params}}

    # Special Case for AdaBoost: Manually create the base estimator it needs, as we cannot give it in default param
    if model_name == "AdaBoost" and task == "classification":
        tree_depth = final_params.pop("tree_depth", 2)  # Remove tree_depth from params
        final_params["estimator"] = DecisionTreeClassifier(max_depth=tree_depth)  # Set base estimator
    elif model_name == "AdaBoost" and task == "regression":
        tree_depth = final_params.pop("tree_depth", 2) # Remove tree_depth from params
        final_params["estimator"] = DecisionTreeRegressor(max_depth=tree_depth) # Set base estimator
    # Instantiate the model with its parameters
    model_class = model_constructors[model_name][task]
    if "random_state" in inspect.signature(model_class).parameters:
        final_params["random_state"] = seed

    # Special Case for SVM (regression)
    if model_name == "SVM" and task == "regression":
        allowed = set(inspect.signature(SVR).parameters)
        final_params = {k: v for k, v in final_params.items() if k in allowed}

    # **final params transforms params = {"n_estimators": 100, "learning_rate": 0.05} into (n_estimators=100, learning_rate=0.05)
    model = model_class(**final_params)

    return model

