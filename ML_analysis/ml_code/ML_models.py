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
from hyperopt import hp
import math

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

def get_hyperopt_space(model_name, task="classification"):
    """
    Initializes the correct model with given hyperparameters for either classification or regression.

    Args:
        model_name (str): Model name (e.g., "SVM", "XGBoost", "GMM").
        task (str): Either "classification" or "regression

    Returns:
        spaces: hyperparam space to optimize, and select the one for a specific model.
    """
    if task == "classification":
        spaces = {
            "QDA": {
                "reg_param": hp.uniform("reg_param", 0.01, 1.0),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "LDA": {
                # LDA a peu d'hyperparams stables; on ne met pas de threshold si tu ne le veux pas globalement
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "GMM": {
                "n_components": hp.choice("n_components", [2, 3, 4, 5, 10]),
                "covariance_type": hp.choice("covariance_type", ["full", "tied", "diag", "spherical"]),
                "max_iter": hp.choice("max_iter", [200, 500, 1000, 2000]),
            },
            "NB": {
                "var_smoothing": hp.loguniform("var_smoothing", -9, -3),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "SVM": {
                "C": hp.uniform("C", 0.1, 10.0),
                "kernel": hp.choice("kernel", ["linear", "rbf", "sigmoid"]),
                "gamma": hp.choice("gamma", ["scale", "auto"]),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "Ridge": {
                "alpha": hp.uniform("alpha", 0.0, 10.0),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "Logistic": {
                "C": hp.uniform("C", 0.01, 5.0),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "AdaBoost": {
                "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
                "learning_rate": hp.uniform("learning_rate", 0.01, 1.0),
                "tree_depth": hp.choice("tree_depth", [1, 3, 5, 10]),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "XGBoost": {
                "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
                "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
                "max_depth": hp.choice("max_depth", [3, 5, 7]),
                "gamma": hp.uniform("gamma", 0.0, 0.5),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "Lightgbm": {
                "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
                "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
                "max_depth": hp.choice("max_depth", [-1, 3, 5, 7]),
                "num_leaves": hp.choice("num_leaves", [15, 25, 51]),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "CatBoost": {
                "iterations": hp.choice("iterations", [50, 100, 200]),
                "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
                "depth": hp.choice("depth", [3, 4, 5, 7, 10]),
                "l2_leaf_reg": hp.uniform("l2_leaf_reg", 1.0, 10.0),
                "threshold": hp.uniform("threshold", 0.1, 0.9),
            },
            "KNN": {
                "n_neighbors": hp.choice("n_neighbors", list(range(1, 20))),
                # Optionnel : "threshold" si tu veux calibrer un score décisionnel
            },
        }
    else:  # regression
        spaces = {
            "SVM": {
                "C": hp.uniform("C", 0.1, 10.0),
                "kernel": hp.choice("kernel", ["linear", "rbf", "sigmoid"]),
                "gamma": hp.choice("gamma", ["scale", "auto"]),
            },
            "XGBoost": {
                "n_estimators": hp.choice("n_estimators", [100, 200, 400]),
                "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
                "max_depth": hp.choice("max_depth", [3, 5, 7]),
                "gamma": hp.uniform("gamma", 0.0, 0.5),
            },
            "AdaBoost": {
                "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
                "learning_rate": hp.uniform("learning_rate", 0.01, 1.0),
                "tree_depth": hp.choice("tree_depth", [1, 3, 5, 10])
            },
            "Lightgbm": {
                "n_estimators": hp.choice("n_estimators", [100, 200, 400]),
                "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
                "max_depth": hp.choice("max_depth", [-1, 3, 5, 7]),
                "num_leaves": hp.choice("num_leaves", [15, 25, 51]),
            },
            "Ridge": {
                "alpha": hp.uniform("alpha", 0.0, 10.0),
            },
            "ElasticNet": {
                "alpha": hp.loguniform("alpha", math.log(1e-5), 0.0),   # ~ [0.00001, 1]
                "l1_ratio": hp.uniform("l1_ratio", 0.0, 1.0),
                "selection": hp.choice("EN_selection", ["cyclic", "random"])
            },
            "Huber": {
                "alpha": hp.loguniform("alpha", math.log(1e-5), 0.0),
                "epsilon": hp.uniform("epsilon", 1.1, 2.5),
            },
            "RandomForest": {
                "n_estimators": hp.choice("RF_n_estimators", [200, 400, 500, 750]),
                "max_depth": hp.choice("RF_max_depth", [None, 3, 5, 10, 20, 30]),
                "min_samples_split": hp.choice("RF_min_samples_split", [3, 4, 5]),
                "min_samples_leaf": hp.choice("RF_min_samples_leaf", [1, 2, 4]),
                "max_features": hp.choice("RF_max_features", ["sqrt", "log2", "int"]),
                "bootstrap": hp.choice("RF_bootstrap", [True, False]),
            },
            "ExtraTrees": {
                "n_estimators": hp.choice("ET_n_estimators", [300, 600, 900]),
                "max_depth": hp.choice("ET_max_depth", [None, 8, 12, 16, 24, 32]),
                "min_samples_split": hp.choice("ET_min_samples_split", [2, 5, 10]),
                "min_samples_leaf": hp.choice("ET_min_samples_leaf", [1, 2, 4]),
                "max_features": hp.choice("ET_max_features", ["sqrt", "log2", 0.5, 0.8, None]),
                "bootstrap": hp.choice("ET_bootstrap", [False, True]),
            },
        }
    if model_name not in spaces:
        raise ValueError(f"Espace Hyperopt non défini pour '{model_name}' ({task}).")
    return spaces[model_name]