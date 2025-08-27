"""
ML_tools.py

Contains functions using libraries like SHAP, hyperopt to help automatise ML and interpret it
"""
from model_pipeline import *
import numpy as np
#from my_metrics import *
from my_metrics import compute_single_classification_metric,compute_single_regression_metric
from model_pipeline import make_prediction
import shap
from hyperopt import  STATUS_OK
from preprocessing import preprocess_data

def get_shap_explainer(model, X_train, model_type="tree"):
    """
    Select the correct SHAP explainer based on model type.

    Args:
        model: Trained model.
        X_train: Training data (before PCA).
        model_type: 'tree', 'linear', or 'kernel'.

    Returns:
        SHAP explainer and SHAP values.
    """
    if model_type == "tree":
        # Tree (e.g., xgboost, randomforest, decision tree)
        explainer = shap.Explainer(model)
    elif model_type == "linear":
        # Linear (e.g., Logistic, Ridge, SVM)
        explainer = shap.LinearExplainer(model, X_train)
    else:  # KERNEL (e.g., SVM, GMM, LDA, QDA, etc.)
        explainer = shap.KernelExplainer(model.predict, X_train)

    shap_values = explainer(X_train)

    # Print SHAP values
    #print("SHAP Values Summary:")
    #print(shap_values.values)  # Check if all values are ~0
    return explainer, shap_values

def hyperopt_train(params, X, y,splits,task,selected_model,preprocessing_param,selected_optim_param):
    """ Function to optimize hyperparameters using LOO-CV """


    all_true, all_pred = [], []

    for train_idx, valid_idx in splits:
        X_train, X_valid = X[train_idx], X[valid_idx]
        y_train, y_valid = y[train_idx], y[valid_idx]

        X_train,y_train,X_valid,_ = preprocess_data(X_train, y_train, preprocessing_param, X_test=X_valid,task=task)

        if task == "classification":
            threshold = params.get("threshold", 0.5)
            model = train_model(selected_model, X_train, y_train, task=task, model_params=params, threshold=threshold)
            # train model and do validation prediction
            y_valid_pred = make_prediction(model, X_valid, task=task)
            all_true.append(y_valid)
            all_pred.append(y_valid_pred)
        elif task == "regression":
            model = train_model(selected_model, X_train, y_train, task=task, model_params=params)
            # train model and do validation prediction
            y_valid_pred = make_prediction(model, X_valid, task=task)
            all_true.append(y_valid)
            all_pred.append(y_valid_pred)

        else:
            raise NotImplementedError

    y_all = np.concatenate(all_true)
    p_all = np.concatenate(all_pred)
    if task == "regression":
        score = compute_single_regression_metric(y_all, p_all, selected_optim_param)
    elif task == "classification":
        score = compute_single_classification_metric(y_all, p_all, selected_optim_param)
    else:
        raise NotImplementedError

    if selected_optim_param in {"R", "R2", "EVS"}:
        loss = (1 - score)
    elif task == "classification":
        loss = (1 - score)
    else:
        loss = score  # if you want to maximise a score, it's 1-score. else just score to minimize

    return {"loss": float(loss), "status": STATUS_OK}
