"""
my_metrics.py

Contains functions to compute performance metrics for models.
"""
from sklearn.metrics import  confusion_matrix
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, balanced_accuracy_score,f1_score
from sklearn.metrics import matthews_corrcoef
import mlflow
import numpy as np
from sklearn.metrics import mean_squared_error, accuracy_score

#from graphs import *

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

def compute_single_classification_metric(y_true,y_pred,selected_optim_param,threshold = 0.5):
    """
    Computes metric performance for a classification model and returns the selected on.

    Args:
        y_true (array-like): Ground truth labels.
        y_pred (array-like): Model's probability predictions or continuous outputs.
        threshold(int): Threshold for classification.
        selected_optim_param (str): selected optimization parameter.

    Returns:
        float: the score requested for optimization.
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    # as LOO works differently with auc
    try:
        auc = roc_auc_score(y_true, y_pred)
    except ValueError:
        auc = np.nan
    try:
        fnr = (fnr_npv := compute_fnr_npv(y_true, y_pred_binary))[0] # fnr_npv := (walrus operator) is giving the result of the function. then splice [0],[1]
        npv = fnr_npv[1]
    except ValueError:
        fnr = np.nan;npv = np.nan;
    # instead of if-else logic, go with dict, cleaner
    metrics_dict = {
        "acc": accuracy_score(y_true, y_pred_binary),
        "b_acc": balanced_accuracy_score(y_true, y_pred_binary),
        "auc": auc,
        "sens": recall_score(y_true, y_pred_binary, zero_division=0),
        "prec": precision_score(y_true, y_pred_binary, zero_division=0),
        "fnr": fnr,
        "npv": npv,
        "f1": f1_score(y_true, y_pred_binary, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred_binary)
    }

    if selected_optim_param not in metrics_dict:
        raise ValueError(f"Metric '{selected_optim_param}' is not supported.")

    return metrics_dict[selected_optim_param]


def compute_and_print_classification_metrics(all_y_true, all_y_pred,threshold,print_metrics=False):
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
    final_balanced_accuracy = balanced_accuracy_score(all_y_true, y_test_pred_binary)
    final_f1 = (2 * final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0
    fnr_value, npv_value = compute_fnr_npv(all_y_true, y_test_pred_binary)
    final_mcc = matthews_corrcoef(all_y_true, y_test_pred_binary)

    # Store metrics in a dictionary
    metrics_dict = {
        "Accuracy": final_accuracy,
        "Balanced Accuracy": final_balanced_accuracy,
        "AUC": final_auc,
        "Sensitivity": final_recall,
        "Precision": final_precision,
        "NPV": npv_value,
        "FNR": fnr_value,
        "F1-score": final_f1,
        "Math corr coeff (MCC)": final_mcc
    }
    if print_metrics:
        # Print Final Model Performance
        print("\nFinal Model Performance:")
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


def significance_permutation_test(model, X_test, y_test,true_score, seed, nb_of_permutation=5000,selected_metric="Accuracy",
                                  task=None,threshold=None):
    """
    Performs a permutation test by randomly shuffling test labels to assess whether
    the predictions made by the already trained model on the test set are significantly better than random chance.

    Note: This does not test the significance of the entire training procedure (e.g., hyperparameter optimization),
    but specifically checks that the test set predictions were not obtained by chance.

    Supports both **classification** and **regression** by randomly shuffling the labels and measuring
    the performance distribution.

    Args:
        model (object): A trained model with a `.predict()` method.
        X_test (ndarray): Test set features.
        y_test (ndarray): True labels for the test set.
        true_score (float): The true performance metric:
            - RMSE for regression (lower is better).
            - Accuracy for classification (higher is better).
        seed (int): Random seed for reproducibility.
        nb_of_permutation (int, optional): Number of permutations to perform (default: 5000).
        task (str, optional): Specifies `"classification"` or `"regression"`. If `None`, it will be detected automatically.
        title (str, optional): Custom title for the permutation test plot.
        save_path (str, optional): Directory path where the plot should be saved.
        save_plot (bool, optional): Whether to save the plot (`True`) or just display it (`False`).
        selected_metric (str, optional): The metric used to select the permutation test.

    Returns:
        None. Prints whether the model achieves statistical significance and displays (or saves) a histogram plot.
    """

    np.random.seed(seed)
    score_rand = np.empty(nb_of_permutation)

    print("\nRunning permutation test to check for significance... Please wait.")

    # Perform Permutations
    for rand in range(nb_of_permutation):
        y_true_shuffled = np.random.permutation(y_test)  # Shuffle labels
        y_pred_shuffled = make_prediction(model, X_test, task=task)  # Predict using unchanged X_test

        if task == "regression":
            score_rand[rand] = mean_squared_error(y_true_shuffled, y_pred_shuffled, squared=False)  # Compute RMSE
        else:  # Classification
            metrics_dict = compute_and_print_classification_metrics(y_true_shuffled, y_pred_shuffled, threshold,print_metrics=False)
            score_rand[rand] = metrics_dict[selected_metric]

        if rand % 1000 == 0 and rand != 0:
            print(f"Permutation {rand} / {nb_of_permutation} completed.")

    limit1 = np.percentile(score_rand, 5)
    limit2 = np.percentile(score_rand, 95)

    #Check significance
    if (task == "regression" and true_score < limit1) or (task == "classification" and true_score > limit2):
        print("\033[1m" + "\n MODEL ACHIEVED SIGNIFICANCE" + "\033[0m")
        print(f"True Score: {true_score:.4f} | 5th Percentile: {limit1:.4f} | 95th Percentile: {limit2:.4f}")
    else:
        print("\n Model is " + "\033[1m" + "NOT" + "\033[0m"+" significant")
        print(f"5th Percentile: {limit1:.4f} | True Score: {true_score:.4f} | 95th Percentile: {limit2:.4f}")
    return score_rand