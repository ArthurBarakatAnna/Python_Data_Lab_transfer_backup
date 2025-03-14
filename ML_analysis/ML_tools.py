"""
ML_tools.py

Contains functions using libraries like SHAP, hyperopt to help automatise ML and interpret it
"""
from imblearn.over_sampling import SMOTE
import shap
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from ML_models import *
from model_pipeline import *
from hyperopt import  STATUS_OK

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

def hyperopt_train(params, X, y,splits,seed,task,selected_model,preprocessing_param):
    """ Function to optimize hyperparameters using LOO-CV """


    smote = SMOTE(sampling_strategy=1.0, random_state=seed, k_neighbors=preprocessing_param["SMOTE"]["smote_k_neighbors"])
    scores = []

    for train_idx, valid_idx in splits:
        X_train, X_valid = X[train_idx], X[valid_idx]
        y_train, y_valid = y[train_idx], y[valid_idx]

        # Apply SMOTE
        if preprocessing_param["SMOTE"]["do_SMOTE"]:
            X_train, y_train = smote.fit_resample(X_train, y_train)

        # Standardization & PCA
        if preprocessing_param["STAND"]["do_standardize"]:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_valid = scaler.transform(X_valid)

        if preprocessing_param["PCA"]["do_PCA"]:
            pca = PCA(n_components=preprocessing_param["PCA"]["nb_PC"])
            X_train = pca.fit_transform(X_train)
            X_valid = pca.transform(X_valid)

        threshold = params.get("threshold", 0.5)
        model = train_model(selected_model, X_train, y_train, task=task, model_params=params, threshold=threshold)
        # train model and do validation prediction
        y_valid_pred = make_prediction(model, X_valid, task=task)
        if task == "classification":
            y_valid_pred_binary = [1 if pred >= threshold else 0 for pred in y_valid_pred]
            scores.append(accuracy_score(y_valid, y_valid_pred_binary))
        else:
            raise ValueError(f"regression metric not defined for hyperopt")

    return {"loss": -np.mean(scores), "status": STATUS_OK}
