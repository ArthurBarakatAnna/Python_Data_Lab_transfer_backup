# file to add nice for specific checks
import shap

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
        # Tree (e.g., xgboost, adaboost, randomforest, decision tree)
        explainer = shap.Explainer(model)
    elif model_type == "linear":
        # Linear (e.g., Logistici, Ridge, SVM)
        explainer = shap.LinearExplainer(model, X_train)
    else:  # KERNEL (e.g., SVM, GMM, LDA, QDA, etc.)
        explainer = shap.KernelExplainer(model.predict, X_train)

    shap_values = explainer(X_train)

    # Print SHAP values
    #print("SHAP Values Summary:")
    #print(shap_values.values)  # Check if all values are ~0
    return explainer, shap_values