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
from feature_engineering import *
from functools import partial
from hyperopt import fmin, tpe, space_eval, Trials

from feature_selection import feature_selection_method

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

def hyperopt_train(params, X, y,splits,task,selected_model,preprocessing_param,selected_optim_param,feat_select_param= None,feature_eng_param=None):
    """ Function to optimize hyperparameters using LOO-CV """


    all_true, all_pred = [], []

    for train_idx, valid_idx in splits:
        X_train, X_valid = X[train_idx], X[valid_idx]
        y_train, y_valid = y[train_idx], y[valid_idx]

        if feature_eng_param["do_feat_ENG"]:
            X_train, X_valid, _ = feature_engineering_method(X_train=X_train, y_train=y_train, X_valid=X_valid,feature_eng_param= feature_eng_param, feature_names=None)

        if feat_select_param["method"] is not None:
            X_train, selected_idx,_, _ = feature_selection_method(X=X_train, y=y_train,feat_select_param=feat_select_param,feature_names=None)
            X_valid = X_valid[:,selected_idx]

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
        score = compute_single_classification_metric(y_all, p_all, selected_optim_param,threshold=params.get("threshold", 0.5))
    else:
        raise NotImplementedError

    if selected_optim_param in {"r", "R2", "EVS"}:
        loss = (1 - score)
    elif task == "classification":
        loss = (1 - score)
    else:
        loss = score  # if you want to maximise a score, it's 1-score. else just score to minimize

    return {"loss": float(loss), "status": STATUS_OK}

def run_hyperopt_on_inner(X, y,inner_splits,space,task,selected_model,preprocessing_param,feat_select_param,feature_eng_param,selected_optim_param,max_evals=50,trials=None,seed=42):
    """
    run_hyperopt_on_inner

    Thin wrapper to run Hyperopt over the inner-CV loop.
    - Uses your existing objective `hyperopt_train(...)`, which already:
      * refits preprocessing per inner fold,
      * trains, predicts, and computes the loss on the validation fold(s).
    - Returns `best_params` (via `space_eval`), ready to:
      (i) replay inner-CV with `perform_cv(...)` for diagnostics/plots, and
      (ii) refit on the full outer-train and predict on the outer-test.

    Args:
        X, y (ndarray): Data from the *outer-train* (features and labels).
        inner_splits (list of tuples): (train_idx, val_idx) for inner CV.
        space (dict of hp.*): Hyperopt search space (see `ML_models.get_hyperopt_space`).
        task (str): "classification" or "regression".
        selected_model (str): Model name (e.g., "XGBoost").
        preprocessing_param (dict): Preprocessing parameters (SMOTE, PCA, OPLS, etc.).
        feat_select_param (dict): Feature selection parameters (MRMR, etc.)
        feature_eng_param (dict): Feature engineering parameters (addition, sub, etc)
        selected_optim_param (str): Optimization metric key (e.g., "B_ACC", "AUC", "RMSE", ...).
        max_evals (int): Number of Hyperopt trials.
        trials (hyperopt.Trials | None): Optional Trials object to log trials.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: best_params as a plain dictionary from `space_eval(space, best_idx)`.
    """
    # Ensure a Trials object exists (your main may pass one already)
    if trials is None:
        trials = Trials()

    # Objective = your existing function that runs inner-CV and returns a loss
    objective = partial(
        hyperopt_train,
        X=X, y=y,
        splits=inner_splits,
        task=task,
        selected_model=selected_model,
        preprocessing_param=preprocessing_param,
        feat_select_param=feat_select_param,
        feature_eng_param=feature_eng_param,
        selected_optim_param=selected_optim_param
    )

    # Run the search
    best_idx = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=max_evals,
        trials=trials,
        rstate=np.random.default_rng(seed)
    )

    # Convert Hyperopt's choice indices into a readable param dict
    best_params = space_eval(space, best_idx)

    # Note: if "threshold" is part of the space (classification), it will be in best_params already.
    print(f"[Hyperopt inner] Best hyperparameters: {best_params}")
    return best_params