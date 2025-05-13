"""
feature_distinctiveness_analysis.py

Contains functions to compute how the label matches the feature, can also be used for feature extraction
"""
from scipy.stats import pointbiserialr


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
    print('Checking correlation between features and labels')
    for col,feature_name in enumerate(feature_names):
        corr,p = pointbiserialr(X[:,col],y)
        corr_per_feat.append(corr)
        print(f"{feature_name}: corr = {corr:.4f}")
    return corr_per_feat