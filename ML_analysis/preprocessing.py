"""
preprocessing.py

Contains functions to modify the data before applying any machine learning techniques.
"""
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def preprocess_data(X_train,y_train,preprocessing_param,X_test=None):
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
    # Apply SMOTE
    if preprocessing_param["SMOTE"]["do_SMOTE"]:
        # Compute a SMOTE instance
        smote = SMOTE(sampling_strategy=1.0, random_state=preprocessing_param["SEED"],
                      k_neighbors=preprocessing_param["SMOTE"]["smote_k_neighbors"])
        X_train, y_train = smote.fit_resample(X_train, y_train)

    # Standardize
    if preprocessing_param["STAND"]["do_standardize"]:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        if X_test is not None:
            X_test = scaler.transform(X_test)

    if preprocessing_param["PCA"]["do_PCA"]:
        pca = PCA(n_components=preprocessing_param["PCA"]["nb_PC"])
        X_train = pca.fit_transform(X_train)
        if X_test is not None:
            X_test = pca.transform(X_test)

    return X_train, y_train, X_test