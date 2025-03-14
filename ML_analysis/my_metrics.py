"""
my_metrics.py

Contains functions to compute performance metrics for models.
"""
from sklearn.metrics import  confusion_matrix
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score
import mlflow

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


def compute_and_print_classification_metrics(all_y_true, all_y_pred,threshold):
    """
    Computes and prints final performance metrics for a classification model.

    Args:
        all_y_true (array-like): Ground truth labels.
        y_test_pred_binary (array-like): Binary predictions from the model.
        all_y_pred (array-like): Model's probability predictions or continuous outputs.
        threshold(int): Threshold for classification.

    Returns:
        dict: A dictionary containing all computed metrics.
    """
    # some metrics requires proba instead of binary classification
    y_test_pred_binary = [1 if pred >= threshold else 0 for pred in all_y_pred]

    # Compute final performance metrics
    final_accuracy = accuracy_score(all_y_true, y_test_pred_binary)
    final_auc = roc_auc_score(all_y_true, all_y_pred)
    final_recall = recall_score(all_y_true, y_test_pred_binary, zero_division=0)
    final_precision = precision_score(all_y_true, y_test_pred_binary, zero_division=0)
    final_balanced_accuracy = (final_recall + final_precision) / 2
    final_f1 = (2 * final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0
    fnr_value, npv_value = compute_fnr_npv(all_y_true, y_test_pred_binary)

    # Store metrics in a dictionary
    metrics_dict = {
        "Accuracy": final_accuracy,
        "Balanced Accuracy": final_balanced_accuracy,
        "AUC": final_auc,
        "Recall": final_recall,
        "Precision": final_precision,
        "NPV": npv_value,
        "FNR": fnr_value,
        "F1-score": final_f1
    }

    # Print Final Model Performance
    print("\nFinal Model Performance with Leave-One-Out CV:")
    for metric, value in metrics_dict.items():
        print(f"{metric}: {value:.4f}")

    """
    # Log metrics to MLflow
    global mlflow_active
    if mlflow_active:
        try:
            for metric, value in metrics_dict.items():
                mlflow.log_metric(metric, value)
        except Exception as e:
            print(f"MLflow logging failed: {e}")
    """

    return metrics_dict


