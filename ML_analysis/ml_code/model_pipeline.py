"""
model_pipeline.py

Contains functions to select a type of cross-validation and run it. later might containt classic splits and nested-cv
"""
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, KFold
from preprocessing import *
from utility import *
from ML_models import *
from sklearn.model_selection import train_test_split
from sklearn.base import clone
import numpy as np
from feature_selection import feature_selection_method
#from my_metrics import *

def get_train_test_splits(X, y, split_param):
    """
    Generate the initial train_test split

    Args:
        X (ndarray): Feature matrix.
        y (ndarray): Target labels.
        split_param (dict): contains information of about type of cv and the split

    Returns:
        X_train, X_test (ndarray): Feature matrix. split as the train and test set.
        y_train, y_test (ndarray): Target labels. split as the train and test set.
    """
    if split_param["split_type"] == "stratified":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=split_param["test_size"], random_state=split_param["seed"], stratify=y)
    elif split_param["split_type"] == "classic":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=split_param["test_size"], random_state=split_param["seed"])
    elif split_param["split_type"] == "custom_imbalanced":
        raise ValueError("is not defined yet")
    else:
        raise ValueError(f" undefined split type: {split_param['split_type']}")
    return X_train, X_test, y_train, y_test

def get_cv_splits(X, y=None, cv_param=None,task = None):
    """
    Generate cross-validation splits.

    Args:
        X (ndarray): Feature matrix.
        y (ndarray): Target labels. kfold and loo don't require it, but strat does !
        cv_param (dict): contains information of about type of cv, seed, nb_folds and if you should shuffle before splitting

    Returns:
        list: List of (train_idx, test_idx) splits.
    """
    if cv_param["cv_type"] == "LOO":
        cv = LeaveOneOut()
    elif cv_param["cv_type"] == "STRAT" and task == "classification":
        if y is None:
            raise ValueError("StratifiedKFold requires 'y'. Please provide target labels.")
        cv = StratifiedKFold(n_splits=cv_param["n_folds"],shuffle=cv_param["shuffle"], random_state=cv_param["seed"])
    else:
        cv = KFold(n_splits=cv_param["n_folds"],shuffle=cv_param["shuffle"], random_state=cv_param["seed"])

    return list(cv.split(X, y))


def perform_cv(X, y, selected_model, best_params, preprocessing_param, cv_param,feat_select_param=None,task="classification"):
    """
    Perform Cross-Validation with cloned model and sorted index-safe aggregation.

    Args:
        X (ndarray): Feature matrix.
        y (ndarray): Target labels.
        selected_model (str): Model name.
        best_params (dict): Optimized hyperparameters (may include 'threshold').
        preprocessing_param (dict): Preprocessing parameters.
        cv_param (dict): Info about CV type, seed, number of folds, shuffle, etc.
        task (str): Either "classification" or "regression".

    Returns:
        np.ndarray: y_true (original order), y_pred (probabilities), y_pred_binary (0/1)
    """
    splits = get_cv_splits(X, y, cv_param,task)
    threshold = best_params.get("threshold", 0.5)

    results = []

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        print(f"Processing fold {fold}/{len(splits)}...")

        # Extract folds
        X_train, X_valid = X[train_idx], X[val_idx]
        y_train, y_valid = y[train_idx], y[val_idx]

        # select feature on the train set
        if feat_select_param is not None:
            X_train, selected_idx, _, _ = feature_selection_method(X=X_train, y=y_train,feat_select_param=feat_select_param, feature_names=None)
            X_valid = X_valid[:,selected_idx]

        # Preprocess
        X_train, y_train, X_valid, _ = preprocess_data(X_train, y_train, preprocessing_param, X_test=X_valid,task = task)

        # Train model (clone to ensure independence across folds)
        if task == "classification":
            model = train_model(selected_model,X_train,y_train,task=task,
        # version if threshold is a problematic param.
        # model_params={k: v for k, v in best_params.items() if k != "threshold"},threshold=threshold
            model_params=best_params,threshold=threshold)
        elif task == "regression":
            model = train_model(selected_model,X_train,y_train,task=task,model_params=best_params,threshold=None)

        # Predict
        y_pred = make_prediction(model, X_valid, task=task).ravel()

        # Store predictions alongside original indices
        for i, idx in enumerate(val_idx):
            results.append((idx, y_valid[i], y_pred[i]))

    # Sort by index to restore original order
    results.sort(key=lambda x: x[0])
    y_true_full = np.array([r[1] for r in results])
    y_pred_full = np.array([r[2] for r in results])
    if task == "classification":
        y_pred_binary = (y_pred_full >= threshold).astype(int)

        return y_true_full, y_pred_full, y_pred_binary
    elif task == "regression":
        return y_true_full, y_pred_full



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

    # Train the model on internal loss function
    model.fit(X_train, y_train)

    y_train_pred = make_prediction(model, X_train, task=task)

    # Print training accuracy if classification
    if task == "classification" and y_train is not None and threshold is not None:
        # Retrieve selected model function and parameters
        threshold = model_params.get("threshold", 0.5)
        print_acc_score(y_train,y_train_pred,threshold)


    return model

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


