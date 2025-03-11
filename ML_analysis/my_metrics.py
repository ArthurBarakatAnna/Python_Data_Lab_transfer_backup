"""
my_metrics.py

Contains functions to compute performance metrics for models.
"""
from sklearn.metrics import  confusion_matrix

def compute_fnr_npv(y_true, y_pred):
    """
    Compute False Negative Rate (FNR) and Negative Predictive Value (NPV).

    FNR = False Negatives / (False Negatives + True Positives)
    NPV = True Negatives / (True Negatives + False Negatives)
    """
    # Compute confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # Compute False Negative Rate (FNR)
    fnr = fn / (fn + tp) if (fn + tp) != 0 else 0  # Avoid division by zero

    # Compute Negative Predictive Value (NPV)
    npv = tn / (tn + fn) if (tn + fn) != 0 else 0  # Avoid division by zero

    return fnr, npv