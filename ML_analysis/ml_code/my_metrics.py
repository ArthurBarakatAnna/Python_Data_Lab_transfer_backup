"""
my_metrics.py

Contains functions to compute performance metrics for models.
"""
from sklearn.metrics import  confusion_matrix
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, balanced_accuracy_score,f1_score
from sklearn.metrics import matthews_corrcoef
import mlflow
import numpy as np
from sklearn.utils import resample
from tqdm import tqdm
from model_pipeline import make_prediction

#from graphs import *

def compute_fnr_npv(y_true, y_pred):
    """
    Compute False Negative Rate (FNR) and Negative Predictive Value (NPV).

    FNR = False Negatives / (False Negatives + True Positives)
    NPV = True Negatives / (True Negatives + False Negatives)
    """
    # Compute confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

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
        fnr = np.nan;npv = np.nan
    # instead of if-else logic, go with dict, cleaner
    metrics_dict = {
        "ACC": accuracy_score(y_true, y_pred_binary),
        "B_ACC": balanced_accuracy_score(y_true, y_pred_binary),
        "AUC": auc,
        "SENS": recall_score(y_true, y_pred_binary, zero_division=0),
        "PREC": precision_score(y_true, y_pred_binary, zero_division=0),
        "FNR": fnr,
        "NPV": npv,
        "F1": f1_score(y_true, y_pred_binary, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred_binary)
    }

    if selected_optim_param not in metrics_dict:
        raise ValueError(f"Metric '{selected_optim_param}' is not supported.")

    return metrics_dict[selected_optim_param]

def compute_single_regression_metric(y_true, y_pred, selected_optim_param):
    """
    Computes metric performance for a regression model and returns the selected one.

    Args:
        y_true (array-like): Ground truth targets.
        y_pred (array-like): Model predictions (continuous).
        selected_optim_param (str): Selected optimization metric. One of "rmse","mse", "mae", "r2", "evs"

    Returns:
        float: the score requested for optimization.
               Note: RMSE/MSE/MAE (smaller is better), R2/EVS (larger is better).
    """
    r,_ = pearsonr(y_true, y_pred)
    # Dict-based selection (propre et extensible)
    metrics_dict = {
        "MSE": mean_squared_error(y_true, y_pred), # Mean squared error, basic regression metric
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)), # Root mean squared error, easier to intrepret
        "MAE":  mean_absolute_error(y_true, y_pred), # Mean absolute error, less sensitive to outliers
        "r": r,#Pearson correlation — how strongly y_true and y_pred move together in a straight line; ignores shift and scale.
        "R2":   r2_score(y_true, y_pred),# R2: Coefficient of determination — how much of y’s variance the model explains; penalizes bias; can be negative.
        "EVS":  explained_variance_score(y_true, y_pred),# EVS: Explained variance — how much spread (variance) is captured; ignores any constant offset between y_true and y_pred.
    }

    if selected_optim_param not in metrics_dict:
        raise ValueError(
            f"Metric '{selected_optim_param}' is not supported. "
            f"Use one of: {list(metrics_dict.keys())}"
        )

    return metrics_dict[selected_optim_param]

def compute_and_print_classification_metrics(all_y_true, all_y_pred,threshold,all_y_pred_binary=None,print_boostrap=True,seed = None):
    """
    Computes and prints final performance metrics for a classification model.

    Args:
        all_y_true (array-like): Ground truth labels.
        y_test_pred_binary (array-like): Binary predictions from the model.
        all_y_pred (array-like): Model's probability predictions or continuous outputs.
        threshold(float): Threshold for classification.
        print_boostrap(bool): launches boostrapping after metric computation
        seed(int): Random seed.

    Returns:
        dict: A dictionary containing all computed metrics.
    """
    if all_y_pred_binary is None:
        # some metrics requires proba instead of binary classification
        all_y_pred_binary = np.array([1 if pred >= threshold else 0 for pred in all_y_pred])

    # Compute final performance metrics
    final_accuracy = accuracy_score(all_y_true, all_y_pred_binary)
    final_auc = roc_auc_score(all_y_true, all_y_pred)
    final_recall = recall_score(all_y_true, all_y_pred_binary, zero_division=0)
    final_precision = precision_score(all_y_true, all_y_pred_binary, zero_division=0)
    final_balanced_accuracy = balanced_accuracy_score(all_y_true, all_y_pred_binary)
    final_f1 = (2 * final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0
    fnr_value, npv_value = compute_fnr_npv(all_y_true, all_y_pred_binary)
    final_mcc = matthews_corrcoef(all_y_true, all_y_pred_binary)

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
    """
    if print_metrics:
        # Print Final Model Performance
        print("\nFinal Model Performance:")
        for metric, value in metrics_dict.items():
            print(f"{metric}: {value:.4f}")
    """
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
    ci_dict = {}
    if print_boostrap:
        # Bootstrapping for 95% CIs
        CI_metrics = {key: [] for key in metrics_dict.keys()}
        n_boostrap = 5000

        for i in tqdm(range(n_boostrap), desc="Bootstrapping"):

            # Resample indices with replacement
            idx = resample(np.arange(len(all_y_true)), replace = True,random_state=seed+i)
            y_true_bs = all_y_true[idx]
            y_pred_bs = all_y_pred[idx]
            y_pred_binary_bs = all_y_pred_binary[idx]

            # Recompute the metrics with boostrap
            # if the boostrap only extracted one class
            if np.unique(y_true_bs).size < 2:
                # metrics that require both classes → set to NaN
                CI_metrics["AUC"].append(np.nan)
                CI_metrics["FNR"].append(np.nan)
                CI_metrics["NPV"].append(np.nan)
            else:
                # compute normally
                CI_metrics["AUC"].append(roc_auc_score(y_true_bs, y_pred_bs))
                fnr_value_bs, npv_value_bs = compute_fnr_npv(y_true_bs, y_pred_binary_bs)
                CI_metrics["FNR"].append(fnr_value_bs)
                CI_metrics["NPV"].append(npv_value_bs)

            CI_metrics["Accuracy"].append(accuracy_score(y_true_bs, y_pred_binary_bs))
            CI_metrics["Balanced Accuracy"].append(balanced_accuracy_score(y_true_bs, y_pred_binary_bs))
            recall = recall_score(y_true_bs, y_pred_binary_bs, zero_division=0)
            precision = precision_score(y_true_bs, y_pred_binary_bs, zero_division=0)
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            CI_metrics["Sensitivity"].append(recall)
            CI_metrics["Precision"].append(precision)
            CI_metrics["F1-score"].append(f1)
            CI_metrics["Math corr coeff (MCC)"].append(matthews_corrcoef(y_true_bs, y_pred_binary_bs))

    # compute the 2.5 and 97.5 percentile of CI

        for metric,value in CI_metrics.items():
            value = [v for v in value if not np.isnan(v)]
            lower_CI, upper_CI = np.percentile(value, [2.5, 97.5])
            ci_dict[metric] = (lower_CI, upper_CI)

        print("\nModel Performance with 95% CI (bootstrap):")
        for metric, value in metrics_dict.items():
            ci_low, ci_high = ci_dict[metric]
            print(f"{metric}: {value:.4f}     (95% CI: {ci_low:.4f} – {ci_high:.4f})")

    return metrics_dict,ci_dict

def compute_and_print_regression_metrics(all_y_true, all_y_pred,print_metrics=False):
    """
    Computes and prints final performance metrics for a regression model.

    Args:
        all_y_true (array-like): Ground truth labels.
        all_y_pred (array-like): Model's probability predictions or continuous outputs.

    Returns:
        dict: A dictionary containing all computed metrics.
    """

    r, _ = pearsonr(all_y_true, all_y_pred)
    # Store metrics in a dictionary
    metrics_dict = {
        "MSE": mean_squared_error(all_y_true, all_y_pred),
        "RMSE": np.sqrt(mean_squared_error(all_y_true, all_y_pred)),
        "MAE":  mean_absolute_error(all_y_true, all_y_pred),
        "r": r,
        "R2":   r2_score(all_y_true, all_y_pred),
        "EVS":  explained_variance_score(all_y_true, all_y_pred),
    }

    """
    if print_metrics:
        # Print Final Model Performance
        print("\nFinal Model Performance:")
        for metric, value in metrics_dict.items():
            print(f"{metric}: {value:.4f}")
    """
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

    # Bootstrapping for 95% CIs
    CI_metrics = {key: [] for key in metrics_dict.keys()}
    n_boostrap = 5000

    for i in tqdm(range(n_boostrap), desc="Bootstrapping"):

        # Resample indices with replacement
        idx = resample(np.arange(len(all_y_true)), replace = True)
        y_true_bs = all_y_true[idx]
        y_pred_bs = all_y_pred[idx]

        r, _ = pearsonr(y_true_bs, y_pred_bs)
        # Recompute the metrics with boostrap
        CI_metrics["MSE"].append(float(mean_squared_error(y_true_bs, y_pred_bs)))
        CI_metrics["RMSE"].append(float(np.sqrt(mean_squared_error(y_true_bs, y_pred_bs))))
        CI_metrics["MAE"].append(float(mean_absolute_error(y_true_bs, y_pred_bs)))
        CI_metrics["r"].append(r)
        CI_metrics["R2"].append(float(r2_score(y_true_bs, y_pred_bs)))
        CI_metrics["EVS"].append(float(explained_variance_score(y_true_bs, y_pred_bs)))

    # compute the 2.5 and 97.5 percentile of CI
    ci_dict = {}
    for metric,value in CI_metrics.items():
        lower_CI, upper_CI = np.percentile(value, [2.5, 97.5])
        ci_dict[metric] = (lower_CI, upper_CI)

    if print_metrics:
        print("\nFinal Model Performance with 95% CI (bootstrap):")
        for metric, value in metrics_dict.items():
            ci_low, ci_high = ci_dict[metric]
            print(f"{metric}: {value:.4f}     (95% CI: {ci_low:.4f} – {ci_high:.4f})")

    return metrics_dict,ci_dict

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
            #score_rand[rand] = mean_squared_error(y_true_shuffled, y_pred_shuffled, squared=False)  # Compute RMSE
            #(metrics_dict,ci_dict) = compute_and_print_regression_metrics(y_true_shuffled, y_pred_shuffled,print_metrics=False)
            score_rand[rand] = compute_single_regression_metric(y_true_shuffled, y_pred_shuffled, selected_metric)
        else:  # Classification
            (metrics_dict,ci_dict) = compute_and_print_classification_metrics(y_true_shuffled, y_pred_shuffled, threshold,print_boostrap=False)
            score_rand[rand] = metrics_dict[selected_metric]

        if rand % 1000 == 0 and rand != 0:
            print(f"Permutation {rand} / {nb_of_permutation} completed.")

    limit1 = np.percentile(score_rand, 5)
    limit2 = np.percentile(score_rand, 95)

    #Check significance
    if (task == "regression" and true_score < limit1) or (task == "regression" and true_score > limit2) or (task == "classification" and true_score > limit2):
        print("\033[1m" + "\n MODEL ACHIEVED SIGNIFICANCE" + "\033[0m")
        print(f"True Score: {true_score:.4f} | 5th Percentile: {limit1:.4f} | 95th Percentile: {limit2:.4f}")
    else:
        print("\n Model is " + "\033[1m" + "NOT" + "\033[0m"+" significant")
        print(f"5th Percentile: {limit1:.4f} | True Score: {true_score:.4f} | 95th Percentile: {limit2:.4f}")
    return score_rand, limit1, limit2