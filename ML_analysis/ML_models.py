"""
models.py

Contains different machine learning models used for data analysis.
Each function represents a separate model.

"""



from xgboost import XGBClassifier, XGBRegressor
from sklearn.ensemble import AdaBoostClassifier,AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import Ridge, LogisticRegression, LinearRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis, LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from config import DEFAULT_PARAMS  # Import hyperparameter defaults
import inspect  # Import inspect module to check function signatures
from utility import *

def get_model(model_name, task="classification", model_params=None,seed = 42):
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
        "SVM": {
            "regression": SVR,
            "classification": SVC

        },
        "Ridge": {
            "regression": Ridge,
            "classification": Ridge
        },
        "Logistic": {
            "regression": LogisticRegression,
            "classification": LogisticRegression
        },
        "LinearRegression": {
            "regression": LinearRegression,
            "classification": LinearRegression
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
            "regression": GaussianNB,
            "classification": GaussianNB
        },
        "QDA": {
            "regression": QuadraticDiscriminantAnalysis,
            "classification": QuadraticDiscriminantAnalysis
        },

        "LDA": {
            "regression": LinearDiscriminantAnalysis,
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
    if model_name == "AdaBoost":
        tree_depth = final_params.pop("tree_depth", 2)  # Remove tree_depth from params
        final_params["estimator"] = DecisionTreeClassifier(max_depth=tree_depth)  # Set base estimator

    # Instantiate the model with its parameters
    model_class = model_constructors[model_name][task]
    if "random_state" in inspect.signature(model_class).parameters:
        final_params["random_state"] = seed

    # **final params transforms params = {"n_estimators": 100, "learning_rate": 0.05} into (n_estimators=100, learning_rate=0.05)
    model = model_class(**final_params)

    return model

def train_model(model_name, X_train, y_train, task="classification", model_params=None,threshold=None):
    """
    Trains a machine learning model and returns the trained model.

    Args:
        model_name (str): The name of the model (e.g., "SVM", "XGBoost").
        X_train (ndarray): Training feature set.
        y_train (array): Training labels.
        task (str): Either "classification" or "regression".
        hyperparams (dict): Optional hyperparameters for the model.

    Returns:
        model: Trained model.
    """

    # Get the model from our modular function
    model = get_model(model_name, task=task, model_params=model_params)

    # Train the model
    model.fit(X_train, y_train)

    y_train_pred = make_prediction(model, X_train, task=task)

    # Print training accuracy if classification
    if task == "classification" and y_train is not None and threshold is not None:
        # Retrieve selected model function and parameters
        threshold = model_params.get("threshold", 0.5)
        print_acc_score(y_train,y_train_pred,threshold)


    return model

import numpy as np
from sklearn.metrics import accuracy_score


def make_prediction(model, X, task="classification"):
    """
    Helper function to make predictions for a given dataset.

    Args:
        model: Trained model.
        X (ndarray): Input feature set.
        task (str): Either "classification" or "regression".
        apply_threshold (bool): Whether to apply a threshold for binary classification.
        threshold (float): Threshold for classification.

    Returns:
        y_pred: Predictions for the given dataset.
    """

    if task == "classification":
        if hasattr(model, "predict_proba"):  # If model supports probability predictions
            y_proba = model.predict_proba(X)

            # Handle cases where `predict_proba` returns 1D instead of 2D
            y_pred = y_proba if len(y_proba.shape) == 1 else y_proba[:, 1]

        else:  # Model does not support `predict_proba`, use `predict`
            y_pred = model.predict(X)

    else:  # Regression case
        y_pred = model.predict(X)

    return y_pred
