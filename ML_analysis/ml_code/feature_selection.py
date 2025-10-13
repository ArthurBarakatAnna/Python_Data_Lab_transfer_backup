"""
feature_selection.py

Contain functions to select a subset of features based on our current features.
"""
from skrebate import ReliefF, SURF, MultiSURF
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import pymrmr
import os, sys
from contextlib import contextmanager
# et pour Information Gain / Mutual Information
from sklearn.feature_selection import mutual_info_classif

#from ML_analysis.ml_code.Main_hyperopt_NCV_classification import feature_names


def feature_selection_method(X,y,feat_select_param,feature_names=None):
    """
    function to select which method to use


        Args:
        X (ndarray): Input feature matrix.
        y (ndarray): Target labels.
        feature_names (list): List of original feature names.
        feat_select_param (dict): dict with all necessary parameters

    Returns:
        selected_X (ndarray): X reduced to top_k features.
        selected_features (list): Names of the selected features.
        scores (dict): Dictionary {feature_name: method score}.
    """
    if feat_select_param["method"] == "MI":
        selected_X, selected_idx,feature_names, scores = select_features_mutual_info(X=X, y=y, feature_names=feature_names, top_k=feat_select_param["nb_feat"], discrete_features=False,
                                    random_state=feat_select_param["seed"],verbose=feat_select_param["verbose"])
    elif feat_select_param["method"] == "REL":
        selected_X, selected_idx,feature_names, scores =apply_relief_variant(X=X, y=y, feature_names=feature_names, method="relieff", top_k=feat_select_param["nb_feat"], n_neighbors=15, verbose=feat_select_param["verbose"])
    elif feat_select_param["method"] == "SURF":
        selected_X, selected_idx,feature_names, scores = apply_relief_variant(X=X, y=y, feature_names=feature_names, method="surf", top_k=feat_select_param["nb_feat"],verbose=feat_select_param["verbose"])
    elif feat_select_param["method"] == "MSURF":
        selected_X, selected_idx,feature_names, scores = apply_relief_variant(X=X, y=y, feature_names=feature_names, method="multisurf", top_k=feat_select_param["nb_feat"],verbose=feat_select_param["verbose"])
    elif feat_select_param["method"] == "MRMR":
        selected_X, selected_idx,feature_names, scores = apply_pymrmr_selection(X=X, y=y, feature_names=feature_names, top_k=feat_select_param["nb_feat"], method="MIQ", verbose=feat_select_param["verbose"])
    elif feat_select_param["method"] == "none":
        selected_X = X; selected_idx = None; feature_names = feature_names; scores = None
        #do nothing
    else:
        raise ValueError(f"Unknown method: {feat_select_param['method']}.")
    return selected_X, selected_idx,feature_names, scores

def select_features_mutual_info(X, y, feature_names, top_k=10, discrete_features=False, random_state=42, verbose=True):
    """
    Select top K features based on mutual information with the target.

    Args:
        X (ndarray): Input feature matrix.
        y (ndarray): Target labels.
        feature_names (list): List of original feature names.
        top_k (int): Number of top features to keep.
        discrete_features (str or array): Whether to treat features as discrete. Default: 'auto'.
        random_state (int): Random seed for reproducibility.
        verbose (bool): If True, prints the selected features and their scores.

    Returns:
        selected_X (ndarray): X reduced to top_k features.
        selected_features (list): Names of the selected features.
        scores (dict): Dictionary {feature_name: MI score}.
    """
    # Compute mutual information
    mi_scores = mutual_info_classif(X, y, discrete_features=discrete_features, n_neighbors=10, random_state=random_state)

    # Sort features by score
    sorted_idx = np.argsort(mi_scores)[::-1]  # Descending order
    selected_idx = sorted_idx[:top_k]

    selected_X = X[:, selected_idx]
    if feature_names is not None:
        selected_features = [feature_names[i] for i in selected_idx]
    else:
        selected_features = []

    if verbose:
        print("\nTop {} features based on mutual information:".format(top_k))
        for i in selected_idx:
            print(f"{feature_names[i]:<30} -> MI: {mi_scores[i]:.4f}")


    return selected_X,selected_idx, selected_features, mi_scores



def apply_relief_variant(X, y, feature_names, method="ReliefF", top_k=None, n_neighbors=10, verbose=True):
    """
    Apply a Relief-based feature selection method (ReliefF, SURF, MultiSURF).

    Parameters:
        X (array-like): Feature matrix.
        y (array-like): Target labels (binary classification).
        method (str): "ReliefF", "SURF", or "MultiSURF".
        top_k (int): Number of top features to select. If None, all features are returned with their scores.
        n_neighbors (int): Number of neighbors (only used for ReliefF).
        verbose (bool): If True, prints the selected features.

    Returns:
        selected_idx (List[int]): Indices of selected features.
        feature_scores (np.array): Importance scores for all features.
    """
    method = method.lower()
    if method == "relieff":
        fs = ReliefF(n_neighbors=n_neighbors, discrete_threshold=5, verbose=verbose)
    elif method == "surf":
        fs = SURF(discrete_threshold=5, verbose=verbose)
    elif method == "multisurf":
        fs = MultiSURF(discrete_threshold=5, verbose=verbose)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'ReliefF', 'SURF', or 'MultiSURF'.")

    # Normaliser les données (fortement conseillé pour Relief/SURF)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    fs.fit(X_scaled, y)
    feature_scores = fs.feature_importances_

    # Sélectionner les indices des meilleurs features

    selected_idx = np.argsort(feature_scores)[::-1][:top_k]
    if feature_names is not None:
        selected_features = [feature_names[i] for i in selected_idx]
    else:
        selected_features = []


    if verbose:
        print(f"[{method.upper()}] Top selected features: {selected_features}")
        print(f"[{method.upper()}] Scores: {feature_scores[selected_idx]}")

    selected_X = X[:, selected_idx]
    return selected_X,selected_idx, selected_features, feature_scores

def apply_pymrmr_selection(X, y, feature_names=None, top_k=10, method="MIQ", verbose=False):
    """
    Apply mRMR feature selection using the pymrmr library.

    Parameters:
        X (np.ndarray): Feature matrix (samples × features)
        y (np.ndarray): Binary target vector
        feature_names (list): Optional list of feature names
        top_k (int): Number of features to select
        method (str): Either "MIQ" or "MID"
        verbose (bool): Whether to print selected features

    Returns:
        X_selected (np.ndarray): Matrix with selected features
        selected_feature_names (list): Names of selected features
        scores (dict): Rank score (only order is known, no numerical score)
    """
    # Define default names if not provided
    if feature_names is None:
        feature_names = [f"feat_{i}" for i in range(X.shape[1])]

    # Prepare DataFrame with features and target
    df = pd.DataFrame(X, columns=feature_names)


    # ensure features don't have crazy values
    # Compute mean/std (ddof=0 like sklearn); protect against std == 0 or NaN
    means = df.mean(axis=0)
    stds = df.std(axis=0, ddof=0).replace(0, 1.0).fillna(1.0)
    # Z-score features
    df = (df - means) / stds

    df.insert(0, "label", y)  # Required by pymrmr: label must be the first column
    # Run mRMR
    with suppress_stdout_stderr():
        selected_feature_names = pymrmr.mRMR(df, method, top_k)


    # Get index of selected features in original feature set
    selected_idx = [feature_names.index(f) for f in selected_feature_names]
    selected_X = X[:, selected_idx]

    if verbose:
        print(f"[pymrmr] Method: {method}, Top {top_k} features selected:")
        print(" → " + ", ".join(selected_feature_names))

    # Create a "score" dict based on ranking position
    scores = {f: top_k - i for i, f in enumerate(selected_feature_names)}

    return selected_X,selected_idx, selected_feature_names, scores

@contextmanager
def suppress_stdout_stderr():
    """
    Silence both Python-level prints and C-level stdout/stderr (e.g., from C extensions like pymrmr).
    Works on Windows and POSIX by temporarily redirecting file descriptors 1 and 2 to os.devnull.
    """
    # Flush buffers
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass

    # Save original fds
    old_stdout_fd = os.dup(1)
    old_stderr_fd = os.dup(2)

    try:
        with open(os.devnull, 'w') as devnull:
            os.dup2(devnull.fileno(), 1)  # stdout -> devnull
            os.dup2(devnull.fileno(), 2)  # stderr -> devnull
            yield
    finally:
        # Restore original fds
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)