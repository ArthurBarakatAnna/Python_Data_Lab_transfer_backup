"""
feature_distinctiveness_analysis.py

Contains functions to compute how the label matches the feature, can also be used for feature extraction
"""
from scipy.stats import pointbiserialr
import numpy as np

def computed_biserial_correlation(X,y,feature_names):
    """
    This function iterates over the dataframe and computes the biserial correlation for each feature

    Args:
        X (ndarray): dataset features by column. (2D)
        y (ndarray):  labels for the test set. (1D)


    Returns:
        corr_per_feat (ndarray): correlation between features and labels.
    """
    corr_per_feat = []
    p_per_feat = []
    print('Checking correlation between features and labels')
    for col,feature_name in enumerate(feature_names):
        corr,p = pointbiserialr(X[:,col],y)
        p_per_feat.append(p)
        corr_per_feat.append(corr)
    corr_per_feat = np.array(corr_per_feat)
    sorted_idx  = np.argsort(np.abs(corr_per_feat))[::-1]
    for sorted_idx_i in sorted_idx: print(f"{feature_names[sorted_idx_i]}: corr = {corr_per_feat[sorted_idx_i]:.4f}. p_val = {p_per_feat[sorted_idx_i]:.4f}")
    return corr_per_feat,sorted_idx