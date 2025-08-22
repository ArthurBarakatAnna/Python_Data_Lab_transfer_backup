"""
preprocessing.py

Contains functions to modify the data before applying any machine learning techniques.
"""
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from pyopls import OPLS
import numpy as np
import umap.umap_ as umap

def preprocess_data(X_train,y_train,preprocessing_param,X_test=None,task = None):
    """
    Select apply different transformations based on preprocessing parameters.
    Note that the test set could be a validation set, depending on what you feed the function. both works

    Args:
        X_train: Training data
        y_train: Training labels
        X_test: Validation data
        preprocessing_param: Preprocessing parameters to select what transformation to apply

    Returns:
        X_train: Training data
        y_train: Training labels
        X_test: Validation data
        with selected modifications
    """
    # Standardize
    if preprocessing_param["STAND"]["do_standardize"]:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        if X_test is not None:
            X_test = scaler.transform(X_test)

    # Apply SMOTE
    if task == "classification":
        if preprocessing_param["SMOTE"]["do_SMOTE"]:
            # Compute a SMOTE instance
            smote = SMOTE(sampling_strategy=1.0, random_state=preprocessing_param["SEED"],
                        k_neighbors=preprocessing_param["SMOTE"]["smote_k_neighbors"])
            X_train, y_train = smote.fit_resample(X_train, y_train)



    # OPLS (supervised denoising)
    if preprocessing_param.get("OPLS", {}).get("do_OPLS", False):
        n_comp = preprocessing_param["OPLS"]["n_components"]
        model = OPLS(n_components=n_comp)
        model.fit(X_train, y_train)
        t = model.T_pred_.ravel()
        t0 = model.T_ortho_[:, 0]
        preprocessing_param["OPLS"]["t"] = t; preprocessing_param["OPLS"]["t0"] = t0 # for plotting later on

        # Apply the transformation (X minus orthogonal variation)
        X_train = model.transform(X_train)
        if X_test is not None:
            X_test = model.transform(X_test)
            t_test = np.dot(X_test, model.W_pred_)  # compute predictive score for test set
            preprocessing_param["OPLS"]["t_test"] = t_test.ravel()
    # PCA
    if preprocessing_param["PCA"]["do_PCA"]:
        pca = PCA(n_components=preprocessing_param["PCA"]["nb_PC"])
        X_train = pca.fit_transform(X_train)
        if X_test is not None:
            X_test = pca.transform(X_test)

    # UMAP
    if preprocessing_param["UMAP"]["do_UMAP"]:
        reducer = umap.UMAP(n_components=preprocessing_param["UMAP"]["nb_components"],
                            random_state=42)
        X_train = reducer.fit_transform(X_train)
        if X_test is not None:
            X_test = reducer.transform(X_test)

    return X_train, y_train, X_test, preprocessing_param

