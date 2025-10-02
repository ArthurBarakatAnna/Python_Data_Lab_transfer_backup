from copy import deepcopy

from sklearn.metrics import roc_curve,roc_auc_score
import seaborn as sns
import pandas as pd
from ML_tools import *
import numpy as np
import shap
import matplotlib.pyplot as plt
import umap.umap_ as umap
import lightgbm as lgb
import copy
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from matplotlib.colors import TwoSlopeNorm
import os
import pandas as pd
from sklearn.calibration import calibration_curve
from utility import interpolate_colors
from sklearn.metrics import brier_score_loss
plt.rcParams.update({
    'font.family': 'Calibri',
    'font.size': 16,#16,           # Default font size for everything
    'axes.labelsize': 18,#18,      # Font size for x and y labels
    'xtick.labelsize': 18,#18,     # Font size for x tick labels
    'ytick.labelsize': 18,#18,     # Font size for y tick labels
    'legend.fontsize': 16,     # Font size for legend
    'axes.titlesize': 18       # Font size for plot titles
})


#WARNING FUNCTION DEPRECATED
def plot_train_test_distribution(X_train_pca, y_train, X_test_pca, y_test, y_pred, fold, save_plot = False):
    """
    Plots the first two features (or PCA components) of the train and test sets.
    - Different colors represent classes (0 and 1).
    - Different markers distinguish train vs. test sets.
    - Predictions are plotted in green for Class 0 and pink for Class 1.
    - Each fold is plotted separately.
    - ONLY the "X" markers are 2x larger.
    """

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_facecolor("grey")

    # Plot Training Data (Circles)
    ax.scatter(X_train_pca[y_train == 0, 0], X_train_pca[y_train == 0, 1],
               color="blue", label="Train Class 0", alpha=1.0, marker="o", s=40)
    ax.scatter(X_train_pca[y_train == 1, 0], X_train_pca[y_train == 1, 1],
               color="red", label="Train Class 1", alpha=1.0, marker="o", s=40)

    # Plot Testing Data (X Marks)
    ax.scatter(X_test_pca[y_test == 0, 0], X_test_pca[y_test == 0, 1],
               color="blue", alpha=1.0, marker="x", label="Test Class 0", s=120)  # s for bigger
    ax.scatter(X_test_pca[y_test == 1, 0], X_test_pca[y_test == 1, 1],
               color="red", alpha=1.0, marker="x", label="Test Class 1", s=120)  # s for bigger

    # Plot Model Predictions (Green for Class 0, Pink for Class 1)
    ax.scatter(X_test_pca[y_pred == 0, 0], X_test_pca[y_pred == 0, 1],
               color="#00ff00", alpha=1.0, marker="^", label="Predicted Class 0", s=40)  # Correct Green
    ax.scatter(X_test_pca[y_pred == 1, 0], X_test_pca[y_pred == 1, 1],
               color="#ff69b4", alpha=1.0, marker="^", label="Predicted Class 1", s=40)  # Correct Pink

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title(f"Fold {fold+1}")
    ax.legend()
    plt.tight_layout()

    plt.show()  # Show each plot separately






def plot_confusion_matrix(conf_matrix, labels=["Class 0", "Class 1"], title="Confusion Matrix",
                          save_path="results/confusion_matrix.png", save_plot=False, normalize=True):
    """
    Plots a confusion matrix using seaborn, displaying both counts and percentages,
    with an option to color based on accuracy per class.

    Parameters:
    - conf_matrix: 2D NumPy array (confusion matrix).
    - labels: List of class labels (default: ["Class 0", "Class 1"]).
    - title: Title of the plot (default: "Confusion Matrix").
    - save_path: Path to save the figure.
    - save_plot: If True, saves the plot to the specified path.
    - normalize: If True, colors based on per-class accuracy instead of raw count.
    """

    plt.figure(figsize=(5, 4))

    # Normalize confusion matrix row-wise (per-class accuracy)
    if normalize:
        conf_matrix_display = conf_matrix.astype(float) / conf_matrix.sum(axis=1, keepdims=True)
    else:
        conf_matrix_display = conf_matrix  # Use raw values

    # Compute percentages for annotation
    conf_matrix_percent = conf_matrix.astype(float) / conf_matrix.sum(axis=1, keepdims=True) * 100
    conf_matrix_percent = np.nan_to_num(conf_matrix_percent)  # Handle divisions by zero

    # Create annotation text (both count and percentage)
    annot_text = np.array([
        [f"{conf_matrix[i, j]}\n({conf_matrix_percent[i, j]:.1f}%)" for j in range(conf_matrix.shape[1])]
        for i in range(conf_matrix.shape[0])
    ])

    # Heatmap with per-class normalization
    sns.heatmap(conf_matrix_display, annot=annot_text, fmt="", cmap="Blues", xticklabels=labels, yticklabels=labels,
                cbar=True, annot_kws={"size": 18, "weight": "bold"}, linecolor="black",vmin=0,vmax=1)  # <-- Force color scaling from 0 to 1)

    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.title(title)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()
    # Ensure the save directory exists
    base_dir = "../results"
    sub_dir = "Classification_plots"
    plot_save_dir = os.path.join(base_dir, sub_dir)
    os.makedirs(plot_save_dir, exist_ok=True)

    # Modify save path
    file_name = os.path.basename(save_path)
    save_path = os.path.join(plot_save_dir, file_name)

    # Save the plot if required
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")

    plt.show(block=False)  # Prevents freezing in interactive environments



def plot_classification_results(X, y, y_pred,preprocessing_param=None, feature_names=None, feat_to_plot=[0, 1],
                                title="CVLOO Prediction Distribution", save_path="results/prediction_distribution.png",
                                save_plot=False, legend_labels=None):
    """
    Plots the first two features of X, showing the classification results.
    - Class 0 is plotted as a **triangle (`^`)**.
    - Class 1 is plotted as a **circle (`o`)**.
    - **Brighter green if correctly predicted, brighter red if misclassified**.
    - Adds a legend for correctly and incorrectly classified points.

    Args:
        X (ndarray): Feature set (first two dimensions used).
        y (ndarray): True labels (0 or 1).
        y_pred (ndarray): Predicted labels.
        feature_names (list): Names of the features.
        feat_to_plot (list): Indices of the features to plot.
        title (str): Plot title.
        save_path (str): Path to save the plot.
        save_plot (bool): Whether to save the plot.
        legend_labels (list): Labels for the two classes (e.g., ["Arr", "Dev"]).
    """

    # Preprocess data
    preprocessing_param = copy.deepcopy((preprocessing_param)) # we deactivate smote for the plot only, otherwise we would have synth points the plot
    preprocessing_param["SMOTE"]["do_SMOTE"] = False
    X, y, _,_ = preprocess_data(X, y, preprocessing_param)

    fig, ax = plt.subplots(figsize=(6, 5))

    # Define colors and marker sizes
    colors = {
        (0, 0): "#28a828",  # Correct Class 0 - Green triangle
        (1, 1): "#00FF00",  # Correct Class 1 - Green circle
        (0, 1): "#bf0000",  # Incorrect Class 0 - Red triangle
        (1, 0): "#ff0000"   # Incorrect Class 1 - Red circle
    }
    sizes = {
        0: 80,  # Size for Class 0
        1: 160  # Double size for Class 1
    }

    # Loop through each point in dataset
    for i in range(len(X)):
        true_label = y[i]
        pred_label = y_pred[i]
        color = colors[(true_label, pred_label)]  # Select correct color
        marker = "^" if true_label == 0 else "o"  # Triangle for Class 0, Circle for Class 1
        size = sizes[true_label]  # Size based on class (Class 1 is double)

        ax.scatter(X[i, feat_to_plot[0]], X[i, feat_to_plot[1]], color=color, marker=marker, s=size, edgecolors="black")

    ax.set_xlabel(feature_names[feat_to_plot[0]])
    ax.set_ylabel(feature_names[feat_to_plot[1]])
    plt.title(title)
    # Extend the x-axis range so that the legend isn't on the plot
    x_min, x_max = X[:, feat_to_plot[0]].min(), X[:, feat_to_plot[0]].max()
    x_range = x_max - x_min
    x_min -= 0.05 * x_range  # Extend left by 5%
    x_max += 0.25 * x_range  # Extend right by 25%
    ax.set_xlim(x_min, x_max)  # Apply new limits
    # **Adding Legend for all four cases**
    legend_handles = [
        plt.scatter([], [], color="#28a828", marker="^", s=80,edgecolors="black", label=f"{legend_labels[0]} - Correct"),
        plt.scatter([], [], color="#00FF00", marker="o", s=160,edgecolors="black", label=f"{legend_labels[1]} - Correct"),
        plt.scatter([], [], color="#bf0000", marker="^", s=80,edgecolors="black", label=f"{legend_labels[0]} - Error"),
        plt.scatter([], [], color="#ff0000", marker="o", s=160,edgecolors="black", label=f"{legend_labels[1]} - Error"),
    ]
    plt.legend(handles=legend_handles, loc="upper right", frameon=True)
    # Create directory if not exists
    base_dir = "../results"
    sub_dir = "Classification_plots"
    plot_save_dir = os.path.join(base_dir, sub_dir)
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving

    # Modify the save path
    file_name = os.path.basename(save_path)
    save_path = os.path.join(plot_save_dir, file_name)

    # Final plot adjustments
    ax.set_title(title)
    plt.grid(True, linestyle='dotted', linewidth=0.5, color='gray', alpha=0.7)
    plt.tight_layout()
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")  # ✅ High-resolution save

    plt.show(block=False)

def plot_outer_fold_predictions(X, y, outer_splits, outer_predictions, outer_true_labels,preprocessing_param=None,
                                feature_names=None, feat_to_plot=[0, 1],title="Prediction Distribution (Nested CV)",
                                save_path="results/Classification_plots/ncv_prediction_distribution.png",save_plot=True,legend_labels=None):
    """
    Visualizes prediction outcomes from all outer test folds in Nested CV.
    Concatenates all outer predictions and shows classification correctness on 2D projection.

    Parameters:
        X (ndarray): Original full feature matrix (before split).
        y (ndarray): True labels (full dataset).
        outer_splits (list of tuples): Outer CV splits (train_idx, test_idx).
        outer_predictions (list of np.array): List of predicted probs or labels (outer test folds).
        outer_true_labels (list of np.array): List of true labels for each outer test fold.
        preprocessing_param (dict): Dictionary of preprocessing settings.
        feature_names (list): List of feature names.
        feat_to_plot (list): Indices of the two features to visualize.
        title (str): Plot title.
        save_path (str): Path to save the plot.
        save_plot (bool): Whether to save the plot.
        legend_labels (list): Labels for the two classes (e.g., ["Class 0", "Class 1"]).
    """

    preprocessing_param = copy.deepcopy(preprocessing_param)
    preprocessing_param["SMOTE"]["do_SMOTE"] = False  # Disable SMOTE for visualization

    all_X = []
    all_y_true = []
    all_y_pred = []

    # Process each fold
    for (train_idx, test_idx), y_pred, y_true in zip(outer_splits, outer_predictions, outer_true_labels):
        X_test_fold = X[test_idx]
        y_test_fold = y[test_idx]

        # Preprocess each fold
        _, _, X_test_processed, _ = preprocess_data(X[train_idx], y[train_idx],
                                                    preprocessing_param=preprocessing_param,
                                                    X_test=X_test_fold,
                                                    task="classification")

        all_X.append(X_test_processed)
        all_y_true.append(y_true)
        all_y_pred.append((y_pred > 0.5).astype(int))  # Binarize predictions

    # Stack everything
    all_X = np.vstack(all_X)
    all_y_true = np.concatenate(all_y_true)
    all_y_pred = np.concatenate(all_y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    # Define colors and marker sizes
    colors = {
        (0, 0): "#28a828",  # Correct Class 0
        (1, 1): "#00FF00",  # Correct Class 1
        (0, 1): "#bf0000",  # Incorrect Class 0
        (1, 0): "#ff0000"   # Incorrect Class 1
    }
    sizes = {0: 80, 1: 160}

    # Scatter each point
    for i in range(len(all_X)):
        true_label = all_y_true[i]
        pred_label = all_y_pred[i]
        color = colors[(true_label, pred_label)]
        marker = "^" if true_label == 0 else "o"
        size = sizes[true_label]
        ax.scatter(all_X[i, feat_to_plot[0]], all_X[i, feat_to_plot[1]],
                   color=color, marker=marker, s=size, edgecolors="black")

    # Labels
    ax.set_xlabel(feature_names[feat_to_plot[0]] if feature_names else f"Feature {feat_to_plot[0]}")
    ax.set_ylabel(feature_names[feat_to_plot[1]] if feature_names else f"Feature {feat_to_plot[1]}")
    ax.set_title(title)

    # Adjust limits
    x_min, x_max = all_X[:, feat_to_plot[0]].min(), all_X[:, feat_to_plot[0]].max()
    x_range = x_max - x_min
    x_min -= 0.05 * x_range
    x_max += 0.25 * x_range
    ax.set_xlim(x_min, x_max)

    # Legend
    if legend_labels is None:
        legend_labels = ["Class 0", "Class 1"]
    legend_handles = [
        plt.scatter([], [], color="#28a828", marker="^", s=80, edgecolors="black", label=f"{legend_labels[0]} - Correct"),
        plt.scatter([], [], color="#00FF00", marker="o", s=160, edgecolors="black", label=f"{legend_labels[1]} - Correct"),
        plt.scatter([], [], color="#bf0000", marker="^", s=80, edgecolors="black", label=f"{legend_labels[0]} - Error"),
        plt.scatter([], [], color="#ff0000", marker="o", s=160, edgecolors="black", label=f"{legend_labels[1]} - Error"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)

    # Create directory if not exists
    base_dir = "../results"
    sub_dir = "Classification_plots"
    plot_save_dir = os.path.join(base_dir, sub_dir)

    # Modify the save path
    file_name = os.path.basename(save_path)
    save_path = os.path.join(plot_save_dir, file_name)
    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.grid(True, linestyle='dotted', linewidth=0.5, color='gray', alpha=0.7)
    plt.tight_layout()
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
        print(f"[Saved] Classification result plot at: {save_path}")

    plt.show(block=False)



def plot_final_roc_curve(y_true, y_pred_probs, title="ROC Curve (LOOCV)", save_path="results/roc_curve.png", save_plot = False):
    """
    Plots a single ROC curve using the  accumulated predictions from LOO-CV.

    Parameters:
    - y_true: Array of all true labels across LOO-CV.
    - y_pred_probs: Array of predicted probabilities for the positive class.
    - title: Title of the plot.
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = roc_auc_score(y_true, y_pred_probs)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='b', label=f"ROC Curve (AUC = {roc_auc:.3f})")

    # Plot the diagonal (random chance)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    #plt.legend(loc="lower right")
    plt.tight_layout()
    # change the name to add a specific directory
    base_dir = "../results"  # Base directory
    sub_dir = "ROC_plots"  # New subdirectory
    plot_save_dir = os.path.join(base_dir, sub_dir)  # Full path to save folder
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving
    # Modify the save path
    file_name = os.path.basename(save_path)  # Extract filename
    save_path = os.path.join(plot_save_dir, file_name)  # Rebuild full save path
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")  # Save the figure
    plt.show(block=False)  # Prevents freezing in interactive environments


def plot_mean_roc_curve(list_y_true, list_y_pred, save_path=None, save_plot=False, title="Mean ROC Curve across Outer Folds"):
    """
    Plot the mean ROC curve with ±1 std envelope based on predictions from each outer fold.
    This version shows the variability across folds, not just a single ROC from concatenated predictions.

    Parameters:
        list_y_true (List[array]): List of true labels for each outer fold.
        list_y_pred (List[array]): List of predicted probabilities for each outer fold.
        save_path (str): Filename to save the plot (e.g., "roc_ncv.png").
        save_plot (bool): If True, saves the figure.
        title (str): Title for the plot.

    Returns:
        float: Mean AUC across folds.
    """

    # Custom colors (extracted from image)
    dot_blue = '#6399d8'
    pink = '#f3d7e5'

    # Interpolation base
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    aucs = []

    # Loop over folds
    for y_true, y_pred in zip(list_y_true, list_y_pred):
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        aucs.append(roc_auc_score(y_true, y_pred))

    # Mean and std TPR
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)
    mean_tpr[-1] = 1.0

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(mean_fpr, mean_tpr, color=dot_blue,
            label=f'Mean ROC (AUC = {mean_auc:.2f})', lw=2)

    ax.fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr,
                    color=dot_blue, alpha=0.6)

    ax.plot([0, 1], [0, 1], color='grey', lw=1.5, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.7)

    # Save the figure if required
    if save_plot and save_path is not None:
        base_dir = "../results"
        sub_dir = "ROC_plots"
        plot_save_dir = os.path.join(base_dir, sub_dir)
        os.makedirs(plot_save_dir, exist_ok=True)
        file_name = os.path.basename(save_path)
        full_save_path = os.path.join(plot_save_dir, file_name)
        plt.savefig(full_save_path, dpi=600, bbox_inches="tight")
        print(f"[Saved] Mean ROC curve at: {full_save_path}")

    plt.show(block=False)






def plot_shap_summary(model, X_train, model_type="tree",feat_names=None, save_path=None, save_plot = False):
    """
    Generate SHAP summary plot. by selecting a number of feature_names to plot, you choose how many features are plotted

    Args:
        model: Trained model.
        X_train: Training data.
        model_type: 'tree', 'linear', or 'kernel'.
        save_path: Optional path to save the plot.

    Returns:
        SHAP feature ranking
    """
    explainer, shap_values = get_shap_explainer(model, X_train, model_type)

    # Compute mean absolute SHAP values for ranking, then rank them based on importance
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    feature_ranking = sorted(zip(feat_names, mean_abs_shap), key=lambda x: x[1], reverse=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values.values[:, 0:len(feat_names)], X_train[:,0:len(feat_names)],feature_names=feat_names, show=False)

    # change shap plot style
    plt.rcParams["font.family"] = "Calibri"
    plt.title("SHAP Summary", fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.gca().set_xlabel(plt.gca().get_xlabel(), fontsize=18)
    plt.tight_layout()
    # change the name to add a specific directory
    base_dir = "../results"  # Base directory
    sub_dir = "SHAP_plots"  # New subdirectory
    plot_save_dir = os.path.join(base_dir, sub_dir)  # Full path to save folder
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving
    file_name = os.path.basename(save_path)  # Extract filename
    save_path = os.path.join(plot_save_dir, file_name)  # Rebuild full save path

    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show(block=False)

    return feature_ranking

def plot_shap_bar(model, X_train, model_type="tree",feat_names= None, save_path=None, save_plot = False):
    """
    Generate SHAP bar chart for feature importance ranking. by selecting a number of feature_names to plot, you choose how many features are plotted

    Args:
        model: Trained model.
        X_train: Training data.
        model_type: 'tree', 'linear', or 'kernel'.
        save_path: Optional path to save the plot.

    Returns:
        SHAP feature ranking
    """
    explainer, shap_values = get_shap_explainer(model, X_train, model_type)

    # Compute mean absolute SHAP values for ranking, then rank them based on importance
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    feature_ranking = sorted(zip(feat_names, mean_abs_shap), key=lambda x: x[1], reverse=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values.values[:, 0:len(feat_names)], X_train[:,0:len(feat_names)],feature_names=feat_names, plot_type="bar", show=False)

    # change shap plot style
    plt.rcParams["font.family"] = "Calibri"
    plt.title("SHAP BAR", fontsize=16)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.gca().set_xlabel(plt.gca().get_xlabel(), fontsize=18)
    plt.tight_layout()
    # change the name to add a specific directory
    base_dir = "../results"  # Base directory
    sub_dir = "SHAP_plots"  # New subdirectory
    plot_save_dir = os.path.join(base_dir, sub_dir)  # Full path to save folder
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving
    file_name = os.path.basename(save_path)  # Extract filename
    save_path = os.path.join(plot_save_dir, file_name)  # Rebuild full save path

    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show(block=False)

    return feature_ranking

def plot_shap_dependence(model, X_train, feature_idx=0, model_type="tree", save_path=None, save_plot = False):
    """
    Generate SHAP dependence plot for a selected feature.

    Args:
        model: Trained model.
        X_train: Training data.
        feature_idx: Index of feature to analyze.
        model_type: 'tree', 'linear', or 'kernel'.
        save_path: Optional path to save the plot.
    """
    explainer, shap_values = get_shap_explainer(model, X_train, model_type)

    plt.figure(figsize=(10, 6))
    shap.dependence_plot(feature_idx, shap_values.values, X_train, show=False)

    # change shap plot style
    plt.rcParams["font.family"] = "Calibri"
    plt.title("SHAP Dependence", fontsize=16)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.gca().set_xlabel(plt.gca().get_xlabel(), fontsize=16)
    plt.tight_layout()
    # change the name to add a specific directory
    base_dir = "../results"  # Base directory
    sub_dir = "SHAP_plots"  # New subdirectory
    plot_save_dir = os.path.join(base_dir, sub_dir)  # Full path to save folder
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving
    file_name = os.path.basename(save_path)  # Extract filename
    save_path = os.path.join(plot_save_dir, file_name)  # Rebuild full save path

    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show(block=False)

def plot_shap_decision_for_binary(model, X, model_type="tree", feat_names=None, save_path=None, save_plot = False):
    """
    Generate SHAP decision plot for binary classification.

    Args:
        model: Trained model.
        X: Input data.
        model_type: 'tree', 'linear', or 'kernel'.
        feat_names: List of feature names.
        save_path: Path to save the plot.
    """
    # Get SHAP values
    explainer, shap_values = get_shap_explainer(model, X, model_type)

    # For binary classification, expected_value is a single float
    expected_value = explainer.expected_value

    plt.figure(figsize=(12, 6))
    # it seems shap decision_plot is stuck somewhere, preventing other plots from running
    shap.decision_plot(expected_value, shap_values.values, feature_names=feat_names)#, link="logit")

    # change shap plot style
    plt.rcParams["font.family"] = "Calibri"
    plt.title("SHAP Decision", fontsize=16)
    plt.xlabel("SHAP Value", fontsize=16)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    plt.gca().set_xlabel(plt.gca().get_xlabel(), fontsize=16)
    plt.tight_layout()
    # change the name to add a specific directory
    base_dir = "../results"  # Base directory
    sub_dir = "SHAP_plots"  # New subdirectory
    plot_save_dir = os.path.join(base_dir, sub_dir)  # Full path to save folder
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving
    file_name = os.path.basename(save_path)  # Extract filename
    save_path = os.path.join(plot_save_dir, file_name)  # Rebuild full save path

    if save_plot:
        plt.savefig(save_path,dpi=600, bbox_inches="tight")
    plt.show(block=False)




def plot_pca_feature_matrix(X, n_components=None, feature_names=None, title="PC loadings heatmap",
                            save_path="results/PC_loadings_heatmap.png", save_plot = False):
    # Perform PCA
    pca = PCA(n_components=n_components)
    pca_components = pca.fit(X).components_

    num_pcs, num_features = pca_components.shape

    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(num_features)]

    df_pca = pd.DataFrame(pca_components, index=[f"PC{i + 1}" for i in range(num_pcs)], columns=feature_names)

    plt.figure(figsize=(16, 6))
    ax = sns.heatmap(df_pca, annot=True, cmap="coolwarm",annot_kws={"size": 13}, center=0, fmt=".2f", linewidths=0.5, cbar=True)
    plt.title(title)
    plt.xlabel("Features")
    plt.ylabel("Principal Components")

    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    plt.tight_layout()

    # change the name to add a specific directory
    base_dir = "../results"  # Base directory
    sub_dir = "Dimension_reduction_plots"  # New subdirectory
    plot_save_dir = os.path.join(base_dir, sub_dir)  # Full path to save folder
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving
    file_name = os.path.basename(save_path)  # Extract filename
    save_path = os.path.join(plot_save_dir, file_name)  # Rebuild full save path

    # Save figure safely
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show(block=False)


def plot_permutation_results(score_rand, true_score, task,title="Permutation_test",
                            save_path="results/Permutation_test.PNG", save_plot = False):
    """
    Plots the histogram of randomized scores from the permutation test and marks the true score.

    Args:
        score_rand (ndarray): Array of permutation test scores.
        true_score (float): The true performance score (RMSE for regression, accuracy for classification).
        task (str): Either 'classification' or 'regression'.
        title (str): Title of the plot.
        save_path (str): Path to save the plot and it's name
        save_plot (bool): Whether to save the plot.
    """
    limit1 = np.percentile(score_rand, 5)
    limit2 = np.percentile(score_rand, 95)

    plt.figure(figsize=(8, 6))
    plt.hist(score_rand, bins=50, density=True, ec='black', color='#7931b0', alpha=0.7)
    plt.xlabel('Randomized Performance Score')
    plt.ylabel('Density')
    plt.title(f'Permutation Test: {task.upper()} Score Distribution')
    plt.axvline(limit1, color='black', linestyle='--', linewidth=2, label='5th Percentile')
    plt.axvline(true_score, color='r', linestyle='solid', linewidth=3, label='True Score')
    plt.axvline(limit2, color='black', linestyle='--', linewidth=2, label='95th Percentile')
    plt.legend()
    plt.tight_layout()
    plt.title(title)
    plt.grid(True, linestyle='dotted', alpha=0.6)
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show(block=False)


def plot_PCA(X, y, label_name=None, task="classification",
             save_path="results/PCA_first_two_PC_full_data.png", save_plot=False):
    """
    Plot PCA, projecting to 2D or 3D. which is a projecting in a space to maximise variance

    Args:
        X (ndarray): dataset of features
        y (ndarray): dataset of labels
        label_name (ndarray of str): Name of labels
        task (str): Type of task, either "classification" or "regression"
        save_path (str): Path to save the plot and it's name
        save_plot (bool): Whether to save the plot.

    """

    # PCA
    n_components = min(X.shape[1], X.shape[0])
    pca = PCA(n_components=n_components)
    X_PCA = pca.fit_transform(X)

    plt.figure(figsize=(8, 6))

    if task == "regression":
        # Normalisation divergente centrée sur la médiane de y (centre blanc)
        y_vals = np.asarray(y).ravel()
        if np.ptp(y_vals) > 0:
            norm = TwoSlopeNorm(vmin=y_vals.min(), vcenter=np.median(y_vals), vmax=y_vals.max())
        else:
            norm = None  # y constant, fallback (couleur uniforme)
        sc = plt.scatter(X_PCA[:, 0], X_PCA[:, 1],
                         c=y_vals, cmap="bwr", norm=norm,
                         s=80, alpha=1.0, edgecolors="black", linewidths=0.5)
        cbar = plt.colorbar(sc)
        cbar.set_label("Target value", rotation=90)
        plt.title("PCA Data Projection (colored by target)")
        plt.legend([], [], frameon=False)  # pas de légende en régression
    else:
        # Classification: inchangé, couleurs discrètes par classe
        classes = np.unique(y)
        for class_val in classes:
            idx = (y == class_val)
            label = (label_name[class_val] if label_name is not None
                     and class_val < len(label_name) else str(class_val))
            plt.scatter(X_PCA[idx, 0], X_PCA[idx, 1],
                        label=label, s=30, alpha=0.8, edgecolors="black", linewidths=0.3)
        plt.title("PCA Data Projection")
        plt.legend(loc="upper right")

    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.grid(True, linestyle='dotted', alpha=0.6)
    plt.tight_layout()

    # Save
    base_dir = "../results"
    sub_dir = "Dimension_reduction_plots"
    plot_save_dir = os.path.join(base_dir, sub_dir)
    os.makedirs(plot_save_dir, exist_ok=True)
    file_name = os.path.basename(save_path)
    save_path = os.path.join(plot_save_dir, file_name)
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show(block=False)



def plot_UMAP(X, y, label_name=None, task="classification", seed=42,
              save_path="results/UMAP.png", save_plot=False):
    """
    Plot UMAP, projecting to 2D or 3D. which is a combination of KNN locally and graph node systems.

    Args:
        X (ndarray): dataset of features
        y (ndarray): dataset of labels
        label_name (ndarray of str): Name of labels
        task (str): Type of task, either "classification" or "regression"
        save_path (str): Path to save the plot and it's name
        save_plot (bool): Whether to save the plot.
    """


    reducer = umap.UMAP(random_state=seed, n_neighbors=15, min_dist=0.1, metric='correlation')
    X_umap = reducer.fit_transform(X)

    plt.figure(figsize=(8, 6))

    if task == "regression":
        y_vals = np.asarray(y).ravel()
        if np.ptp(y_vals) > 0:
            norm = TwoSlopeNorm(vmin=y_vals.min(), vcenter=np.median(y_vals), vmax=y_vals.max())
        else:
            norm = None
        sc = plt.scatter(X_umap[:, 0], X_umap[:, 1],
                         c=y_vals, cmap="bwr", norm=norm,
                         s=80, alpha=1.0, edgecolors="black", linewidths=0.5)
        cbar = plt.colorbar(sc)
        cbar.set_label("Target value", rotation=90)
        plt.title("UMAP Data Projection (colored by target)")
        plt.legend([], [], frameon=False)
    else:
        classes = np.unique(y)
        for class_val in classes:
            idx = (y == class_val)
            label = (label_name[class_val] if label_name is not None
                     and class_val < len(label_name) else str(class_val))
            plt.scatter(X_umap[idx, 0], X_umap[idx, 1],
                        label=label, s=30, alpha=0.8, edgecolors="black", linewidths=0.3)
        plt.title("UMAP Data Projection")
        plt.legend(loc="upper right")

    plt.xlabel("UMAP Dim 1")
    plt.ylabel("UMAP Dim 2")
    plt.grid(True, linestyle='dotted', alpha=0.6)
    plt.tight_layout()

    base_dir = "../results"
    sub_dir = "Dimension_reduction_plots"
    plot_save_dir = os.path.join(base_dir, sub_dir)
    os.makedirs(plot_save_dir, exist_ok=True)
    file_name = os.path.basename(save_path)
    save_path = os.path.join(plot_save_dir, file_name)
    if save_plot:
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.show(block=False)




def plot_TSNE(X, y, label_name=None, task="classification", seed=42,
              save_path="results/t-sne_.png", save_plot=False):
    """
    Plot t-SNE, projecting to 2D or 3D. which is coordinates computes to preserve sample neighborhood relationships.

    Args:
        X_original (ndarray): dataset of features
        y (ndarray): dataset of labels
        label_name (ndarray of str): Name of labels
        task (str): Type of task, either "classification" or "regression"
        seed (int): Random seed
        save_path (str): Path to save the plot and it's name
        save_plot (bool): Whether to save the plot.
    """

    tsne = TSNE(n_components=2, perplexity=30, random_state=seed)
    X_tsne = tsne.fit_transform(X)

    plt.figure(figsize=(8, 6))

    if task == "regression":
        y_vals = np.asarray(y).ravel()
        if np.ptp(y_vals) > 0:
            norm = TwoSlopeNorm(vmin=y_vals.min(), vcenter=np.median(y_vals), vmax=y_vals.max())
        else:
            norm = None
        sc = plt.scatter(X_tsne[:, 0], X_tsne[:, 1],
                         c=y_vals, cmap="bwr", norm=norm,
                         s=80, alpha=1.0, edgecolors="black", linewidths=0.5)
        cbar = plt.colorbar(sc)
        cbar.set_label("Target value", rotation=90)
        plt.title("t-SNE Data Projection (colored by target)")
        plt.legend([], [], frameon=False)
    else:
        classes = np.unique(y)
        for class_val in classes:
            idx = (y == class_val)
            label = (label_name[class_val] if label_name is not None
                                              and class_val < len(label_name) else str(class_val))
            plt.scatter(X_tsne[idx, 0], X_tsne[idx, 1],
                        label=label, s=30, alpha=0.8, edgecolors="black", linewidths=0.3)
        plt.title("t-SNE Data Projection")
        plt.legend(loc="upper right")

    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    plt.grid(True, linestyle='dotted', alpha=0.6)
    plt.tight_layout()

    if save_plot:
        base_dir = "../results"
        sub_dir = "Dimension_reduction_plots"
        plot_save_dir = os.path.join(base_dir, sub_dir)
        os.makedirs(plot_save_dir, exist_ok=True)
        file_name = os.path.basename(save_path)
        full_save_path = os.path.join(plot_save_dir, file_name)
        plt.savefig(full_save_path, dpi=600, bbox_inches="tight")

    plt.show(block=False)


def plot_feature_autocorr_matrix(X, feature_names=None, title="Autocorrelation Matrix",
                                    save_path="results/feature_autocorr_matrix.png", save_plot=False):
    """
    Plot a heatmap of pairwise feature correlations.

    Args:
        X (ndarray): 2D array of shape (n_samples, n_features)
        feature_names (list): List of feature names
        title (str): Title of the plot
        save_path (str): Path to save the plot
        save_plot (bool): Whether to save the plot
    """

    # Compute correlation matrix
    corr_matrix = np.corrcoef(X.T)  # X: [samples x features] → transpose for feature-wise correlation

    num_features = corr_matrix.shape[0]
    if feature_names is None:
        feature_names = [f"Feature {i + 1}" for i in range(num_features)]

    # Convert to DataFrame for seaborn heatmap
    df_corr = pd.DataFrame(corr_matrix, index=feature_names, columns=feature_names)

    plt.figure(figsize=(16, 10))
    ax = sns.heatmap(df_corr, annot=True, cmap="coolwarm", center=0, fmt=".2f",
                     annot_kws={"size": 11}, linewidths=0.5, cbar=True)
    plt.title(title)
    plt.xlabel("Features")
    plt.ylabel("Features")
    plt.tight_layout()
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    # Save setup
    base_dir = "../results"
    sub_dir = "Correlation_plots"
    plot_save_dir = os.path.join(base_dir, sub_dir)
    os.makedirs(plot_save_dir, exist_ok=True)
    file_name = os.path.basename(save_path)
    save_path = os.path.join(plot_save_dir, file_name)

    # change the name to add a specific directory
    base_dir = "../results"  # Base directory
    sub_dir = "Correlation_plots"  # New subdirectory
    plot_save_dir = os.path.join(base_dir, sub_dir)  # Full path to save folder
    os.makedirs(plot_save_dir, exist_ok=True)  # Ensure directory exists before saving
    file_name = os.path.basename(save_path)  # Extract filename
    save_path = os.path.join(plot_save_dir, file_name)  # Rebuild full save path

    if save_plot:
        plt.savefig(save_path, dpi=900, bbox_inches="tight")
    plt.show(block=False)


def plot_OPLS(preprocessing_param, y, label_name=None, task="classification",
              title="OPLS Score Plot",
              save_path="results/OPLS_dimension_reduction.png",
              save_plot=False):
    """
    Plot the OPLS scores in 2D space for classification or regression.

    Parameters:
    - preprocessing_param (dict): Must contain "OPLS" key with "t" and "t0" for scores.
    - y (array-like): Labels or continuous targets.
    - label_name (list, optional): Names of classes for classification.
    - task (str): Either "classification" or "regression".
    - title (str): Title of the plot.
    - save_path (str): Path where to save the plot.
    - save_plot (bool): Whether to save the plot or just display it.
    """
    t = preprocessing_param["OPLS"]["t"]
    t0 = preprocessing_param["OPLS"]["t0"]

    if task == "classification":
        if not hasattr(y, '__len__') or len(np.unique(y)) < 2:
            print("Skipping OPLS plot: insufficient class diversity.")
            return

        plt.figure(figsize=(6, 5))
        for class_val in np.unique(y):
            idx = y == class_val
            label = label_name[class_val] if label_name and class_val < len(label_name) else str(class_val)
            plt.scatter(t[idx], t0[idx], label=label, alpha=0.7, edgecolors="black")

        plt.legend()

    elif task == "regression":
        y_vals = np.asarray(y).ravel()
        plt.figure(figsize=(6, 5))
        if np.ptp(y_vals) > 0:
            norm = TwoSlopeNorm(vmin=y_vals.min(), vcenter=np.median(y_vals), vmax=y_vals.max())
        else:
            norm = None

        sc = plt.scatter(t, t0, c=y_vals, cmap="bwr", norm=norm,
                         s=80, alpha=1.0, edgecolors="black", linewidths=0.5)
        cbar = plt.colorbar(sc)
        cbar.set_label("Target value", rotation=90)

    else:
        raise ValueError("Invalid task. Must be 'classification' or 'regression'.")

    # Common plot formatting
    plt.axhline(0, linestyle='--', color='gray')
    plt.axvline(0, linestyle='--', color='gray')
    plt.xlabel("Predictive Component (t)")
    plt.ylabel("Orthogonal Component (t₀)")
    plt.title(title)
    plt.tight_layout()

    # Handle save path and directory
    base_dir = "../results"
    sub_dir = "Dimension_reduction_plots"
    plot_save_dir = os.path.join(base_dir, sub_dir)
    os.makedirs(plot_save_dir, exist_ok=True)
    file_name = os.path.basename(save_path)
    full_save_path = os.path.join(plot_save_dir, file_name)

    if save_plot:
        plt.savefig(full_save_path, dpi=600, bbox_inches="tight")

    plt.show(block=False)

def plot_lightgbm_feature_importance(model, feature_names,title="LightGBM Feature Importance",save_path="results/pseudo_shap_feat_importance.png",
                                     save_plot=False, top_n=10, importance_type="gain"):
    """
    Plot and save a customized LightGBM feature importance chart.

    Args:
        model: Trained LightGBM model.
        feature_names: List of original feature names (in correct order).
        title: Plot title.
        save_path: Where to save the plot.
        save_plot: Whether to save.
        top_n: Number of features to plot.
        importance_type: "gain" or "split".

    Returns:
        Tuple: (list of top 2 feature names, list of their indices)
    """

    # Get importance scores and compute top indices
    importance_scores = model.booster_.feature_importance(importance_type=importance_type)
    top_feature_indices = np.argsort(importance_scores)[::-1][:2]
    top_features = [feature_names[i] for i in top_feature_indices]

    # Plot default importance chart
    ax = lgb.plot_importance(model,
                             importance_type=importance_type,
                             max_num_features=top_n,
                             figsize=(10, 6),
                             grid=False)

    # Replace y-tick labels with your custom feature names
    plotted_labels = [tick.get_text() for tick in ax.get_yticklabels()]
    new_labels = []

    for label in plotted_labels:
        if label.startswith("Column_"):
            try:
                idx = int(label.replace("Column_", ""))
                new_labels.append(feature_names[idx])
            except (ValueError, IndexError):
                new_labels.append(label)  # fallback
        else:
            new_labels.append(label)  # fallback if custom name already

    ax.set_yticklabels(new_labels)

    # Improve look
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel("Importance", fontsize=14)
    ax.set_ylabel("Feature", fontsize=14)
    ax.tick_params(axis='both', labelsize=12)
    plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    plt.tight_layout()

    # Save if needed
    if save_plot:
        base_dir = "../results"
        sub_dir = "SHAP_plots"
        plot_save_dir = os.path.join(base_dir, sub_dir)
        os.makedirs(plot_save_dir, exist_ok=True)

        file_name = os.path.basename(save_path)
        full_save_path = os.path.join(plot_save_dir, file_name)
        plt.savefig(full_save_path, dpi=600, bbox_inches="tight")

    plt.show(block=False)
    return top_features, top_feature_indices

def plot_prediction_CI(y_true, y_pred, title="Prediction vs True (with CI)", save_path="results/plot_prediction_CI.png", save_plot=False):
    """
    Plot prediction vs true values with confidence interval using seaborn's jointplot.


    Args:
    y_true (array-like): True target values.
    y_pred (array-like): Predicted target values.
    title (str): Title of the plot.
    save_path (str): Path to save the plot.
    save_plot (bool): Whether to save the plot.
    """
    sns.set(style="white", font="Calibri", font_scale=1.4)
    g = sns.jointplot(x=y_true, y=y_pred, kind="reg", height=6, line_kws={"color": "#B3348B"}, scatter_kws={"color": "#6AA0E1","edgecolor": "black","linewidth": 1,"alpha": 1.0, "s":80 },
                      marginal_kws={"color": "#6AA0E1","alpha": 1.0, "fill": True})
    g.set_axis_labels("True Values", "Predicted Values")
    plt.suptitle(title, fontsize=16)

    #plt.xlim(np.min([np.min(y_true),np.min(y_pred)]), np.max([np.max(y_true),np.max(y_pred)]))  # Lock x-axis to label range
    #plt.ylim(np.min([np.min(y_true),np.min(y_pred)]), np.max([np.max(y_true),np.max(y_pred)]))
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)


    if save_plot:
        base_dir = "../results"
        sub_dir = "Regression_plots"
        os.makedirs(os.path.join(base_dir, sub_dir), exist_ok=True)
        save_path = os.path.join(base_dir, sub_dir, os.path.basename(save_path))
        plt.savefig(save_path, dpi=600, bbox_inches="tight")


    plt.show(block=False)




def plot_residuals(y_true, y_pred, title="Residual Plot",save_path="results/residual_plot.png", save_plot=False):
    """
    Plot residuals (y_true - y_pred) vs predicted values.


    Args:
    y_true (array-like): True values.
    y_pred (array-like): Predicted values.
    title (str): Title of the plot.
    save_path (str): Path to save the plot.
    save_plot (bool): Whether to save the plot.
    """
    residuals = y_true - y_pred


    plt.figure(figsize=(6, 5))
    plt.scatter(y_pred, residuals, alpha=1,color='#6AA0E1', edgecolors='black',s=80)
    plt.axhline(0, color='#B3348B', linestyle='--', linewidth=2)
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title(title)
    plt.grid(True, linestyle='dotted', alpha=0.6)
    plt.tight_layout()


    if save_plot:
        base_dir = "../results"
        sub_dir = "Regression_error_plots"
        os.makedirs(os.path.join(base_dir, sub_dir), exist_ok=True)
        save_path = os.path.join(base_dir, sub_dir, os.path.basename(save_path))
        plt.savefig(save_path, dpi=600, bbox_inches="tight")


    plt.show(block=False)




def plot_error_distribution(y_true, y_pred, title="Error Distribution",
                            save_path="results/error_distribution.png", save_plot=False):
    """
    Plot the distribution of errors (residuals) as a histogram with KDE.

    Args:
        y_true (array-like): True values.
        y_pred (array-like): Predicted values.
        title (str): Title of the plot.
        save_path (str): Path to save the plot.
        save_plot (bool): Whether to save the plot.
    """
    errors = y_true - y_pred

    plt.figure(figsize=(6, 5))
    ax = sns.histplot(errors, kde=True, bins=30,alpha=1.0, color="#6AA0E1", edgecolor="black")

    # Change the color of the KDE line manually
    for line in ax.lines:
        line.set_color("#B3348B")
        line.set_linewidth(2)

    plt.axvline(0, color='#B3348B', linestyle='--', linewidth=2)
    plt.xlabel("Prediction Error")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.grid(True, linestyle='dotted', alpha=0.6)
    plt.tight_layout()

    if save_plot:
        base_dir = "../results"
        sub_dir = "Regression_error_plots"
        os.makedirs(os.path.join(base_dir, sub_dir), exist_ok=True)
        save_path = os.path.join(base_dir, sub_dir, os.path.basename(save_path))
        plt.savefig(save_path, dpi=600, bbox_inches="tight")

    plt.show(block=False)


def plot_permutation_distribution(score_rand,limit5,limit95, true_score, selected_metric="RMSE", title="Permutation Test - Null Distribution",save_path="results/permutation_test_distribution.png", save_plot=False):
    """
    Plot the permutation test null distribution as a histogram and mark the true score.


    Args:
    score_rand (array-like): Distribution of scores from label permutations.
    true_score (float): True model performance score.
    limit5 (float): 5th percentile
    limit95 (float): 95th percentile
    selected_metric (str): Metric name to display on axis.
    title (str): Title of the plot.
    save_path (str): Path to save the plot.
    save_plot (bool): Whether to save the plot.
    """


    plt.figure(figsize=(6, 5))
    ax = sns.histplot(score_rand, bins=30, color="#6AA0E1", edgecolor="black", alpha=1.0)


    # Line for true score
    plt.axvline(true_score, color='#B3348B', linewidth=3,label=f"True {selected_metric}: {true_score:.4f}")

    # Line for 5th score
    plt.axvline(limit5, color='#B59B87', linestyle='--', linewidth=2,label="95th percentile")

    # Line for 95th score
    plt.axvline(limit95, color='#B59B87', linestyle='--', linewidth=2,label="5th percentile")
    plt.xlabel(f"{selected_metric} Score")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='dotted', alpha=0.6)
    plt.tight_layout()


    if save_plot:
        base_dir = "../results"
        sub_dir = "Significance_test_plots"
        os.makedirs(os.path.join(base_dir, sub_dir), exist_ok=True)
        save_path = os.path.join(base_dir, sub_dir, os.path.basename(save_path))
        plt.savefig(save_path, dpi=600, bbox_inches="tight")


    plt.show(block=False)

def plot_metrics_boxplot(metric_dict, title="Outer Fold Metrics", save_path="results/metrics_boxplot.png", save_plot=False):
    """
    Plots a boxplot with each metric shown in a different color from a blue-to-pink gradient.

    Args:
        metric_dict (dict): Dictionary of lists. Keys = metric names (e.g., "B_ACC", "AUC"),
                            Values = list of scores (one per outer fold).
        title (str): Plot title.
        save_path (str): Path to save the plot.
        save_plot (bool): Whether to save the plot.
    """
    # Prepare DataFrame from dict
    data = []
    for metric_name, scores in metric_dict.items():
        for score in scores:
            data.append({"Metric": metric_name, "Score": score})
    df = pd.DataFrame(data)

    # Define gradient from blue to pink
    colors = interpolate_colors('#0062d4', '#ff0381', len(metric_dict))

    # Map metric names to colors
    metric_to_color = {metric: color for metric, color in zip(metric_dict.keys(), colors)}

    # Create boxplot
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="Metric", y="Score", ax=ax,
                palette=metric_to_color, showfliers=False, width=0.5, linewidth=2)

    # Optional swarmplot overlay for visibility
    sns.swarmplot(data=df, x="Metric", y="Score", ax=ax,
                  color="black", size=8, alpha=1)

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Metric Score")
    plt.xticks(rotation=30)
    ax.grid(True, linestyle='dotted', linewidth=0.5, alpha=0.7)

    # Save
    if save_plot:
        base_dir = "../results"
        sub_dir = "Metrics_plots"
        os.makedirs(os.path.join(base_dir, sub_dir), exist_ok=True)
        full_path = os.path.join(base_dir, sub_dir, os.path.basename(save_path))
        plt.savefig(full_path, dpi=600, bbox_inches="tight")
        print(f"[Saved] Metric boxplot at: {full_path}")

    plt.show(block=False)



def plot_calibration_curve(y_true, y_pred_proba, n_bins=10, strategy='quantile',
                           title="Calibration Curve", save_path="results/calibration_curve.png",
                           save_plot=False, legend_label="Model"):
    """
    Plots a calibration curve comparing predicted probabilities and observed frequencies.

    Args:
        y_true (array): Ground truth binary labels.
        y_pred_proba (array): Predicted probabilities for the positive class.
        n_bins (int): Number of bins for calibration.
        strategy (str): 'uniform' or 'quantile' binning.
        title (str): Plot title.
        save_path (str): Path to save the plot.
        save_plot (bool): If True, saves the plot.
        legend_label (str): Label for the legend.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=n_bins, strategy=strategy)
    # Calculate Brier score, 0 is good, 1 is bad, it represents both calibration and confidence of probabilistic predictions.
    brier_score = brier_score_loss(y_true, y_pred_proba)
    print(f"\n=== Brier Calibration score {brier_score:.3f} ===")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(prob_pred, prob_true, marker='o', linewidth=2, label=legend_label)
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("True Probability")
    ax.set_title(title)
    ax.grid(True, linestyle='dotted', alpha=0.7)
    ax.legend(loc="upper left")

    # Save
    if save_plot:
        base_dir = "../results"
        sub_dir = "Metrics_plots"
        os.makedirs(os.path.join(base_dir, sub_dir), exist_ok=True)
        full_path = os.path.join(base_dir, sub_dir, os.path.basename(save_path))
        plt.savefig(full_path, dpi=600, bbox_inches="tight")
        print(f"[Saved] Calibration curve at: {full_path}")

    plt.show(block=False)