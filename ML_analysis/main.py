import warnings
warnings.filterwarnings("ignore")  # Ignore all warnings

import config
import data_loader
import ML_models
import my_metrics
import graphs
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import LeaveOneOut
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, confusion_matrix
import time



# Prevent Joblib multiprocessing issues
os.environ["JOBLIB_MULTIPROCESSING"] = "0"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

# Define the elements to extract from dict, these are the main parameters of the run
# Load dataset
selected_dataset = "BIO02"  # Change this to switch datasets
# Select model easily by changing this variable
selected_model = "KNN"  # Change this to test different models (e.g., "AdaBoost", "KNN", etc.)
# Set parameters
n_components = 14  # Number of principal components
random_seed = 42  # Reproducibility
smote_k_neighbors = 4  # SMOTE setting

# parameters of the run
do_PCA = False

filename = config.DATA_PATH[selected_dataset]
X, y = data_loader.load_data_from_excel(filename)
print(f"Starting fold processing at {time.time()}")

# Define available models and their parameters
models = {
    #"QDA": {
    #    "train_function": ML_models.train_and_predict_qda,
    #    "params": {"reg_param": 0.4, "threshold": 0.5}
    #},
    "QDA": { # for bio 02
        "train_function": ML_models.train_and_predict_qda,
        "params": {"reg_param": 0.9815176760659183, "threshold": 0.8708189916685534}
    },
    "LDA": {
        "train_function": ML_models.train_and_predict_lda,
        "params": {"threshold": 0.5}
    },
    "GMM": {
        "train_function": ML_models.train_and_predict_gmm,
            "params": {"n_components": 2,"covariance_type":"full", "max_iter": 100}
    },
    "NB": {
        "train_function": ML_models.train_and_predict_naive_bayes,
        "params": {"var_smoothing": 1e-9,  "threshold": 0.5}
    },
    "SVM": { # for bio 3 without hyperopt
        "train_function": ML_models.train_and_predict_svm,
        "params": {"C": 10, "kernel":"rbf","gamma":"scale","threshold": 0.15} # rbf and sigmoid or poly can be interesting
    },
    #"SVM": { # for bio 03 best result with hyperopt
    #    "train_function": ML_models.train_and_predict_svm,
    #    "params": {"C":  7, "kernel": "rbf", "gamma": "scale", "threshold": 0.25}
    #},
   #"SVM": { #best result BIO02 without hyperopt
    #    "train_function": ML_models.train_and_predict_svm,
    #    "params": {"C": 1, "kernel": "rbf", "gamma": "scale", "threshold": 0.5}
   # },
    "Ridge": {
        "train_function": ML_models.train_and_predict_ridge,
        "params": {"alpha": 1, "threshold": 0.5}
    },
    "Logistic": {
        "train_function": ML_models.train_and_predict_logistic,
        "params": {"C": 1.5, "threshold": 0.5}
    },
    #"AdaBoost": {
    #    "train_function": ML_models.train_and_predict_adaboost,
     #   "params": {
     #       "n_estimators": 100,
     #       "learning_rate": 0.1,
     #       "tree_depth": 3,
     #       "threshold": 0.5
      #  }
    #},
    "AdaBoost": {
        "train_function": ML_models.train_and_predict_adaboost,
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.85,
            "tree_depth": 5,
            "threshold": 0.58
        }
    },
    "XGBoost": {
        "train_function": ML_models.train_and_predict_xgboost,
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.1,
            "max_depth": 5,
            "gamma": 0,
            "reg_alpha": 0,
            "reg_lambda": 0,
            "min_child_weight": 1.1,
            "eval_metric": "aucpr",  # others which could be interesting, auc, regloss
            "threshold": 0.5
        }
    },
    "KNN": {
        "train_function": ML_models.train_and_predict_KNN,
        "params": {"nearest_neighbor": 5}
    },
    "LinearRegression": {
        "train_function": ML_models.train_and_predict_linear_regression,
        "params": {}
    },
    "Dummy": {
        "train_function": ML_models.train_and_predict_dummy,
        "params": {"strategy": "most_frequent"}
    }
}

# Initialize storage for predictions and true labels
all_y_true = []
all_y_pred = []

# Leave-One-Out Cross-Validation (LOO-CV)
loo = LeaveOneOut()
splits = list(loo.split(X))
num_splits = len(splits)

# Compute a SMOTE instance
smote = SMOTE(sampling_strategy=1.0, random_state=random_seed, k_neighbors=smote_k_neighbors)

print(f"Total Expected Folds: {num_splits}")
print(f"Actual Generated Folds: {len(splits)}")

fold = 0
for train_index, test_index in splits:
    fold += 1
    print(f"Processing fold {fold}/{num_splits}...")

    # Split data
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Apply SMOTE
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    # Standardize & PCA
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)
    X_test_scaled = scaler.transform(X_test)
    if do_PCA == True:
        pca = PCA(n_components=n_components)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
    else:
        X_train_pca = X_train_scaled
        X_test_pca = X_test_scaled

    # Retrieve selected model function and parameters
    model_train_func = models[selected_model]["train_function"]
    model_params = models[selected_model]["params"]

    # Train and predict using the selected model
    model, y_train_pred, y_pred = model_train_func(X_train_pca, y_train_resampled, X_test_pca, model_params,do_threshold=False)

    # Store true and predicted labels
    all_y_true.append(y_test[0])
    all_y_pred.append(y_pred[0])

# some plots require proba instead of binary classification
threshold = models[selected_model]["params"].get("threshold", 0.5)
y_test_pred_binary = [1 if pred >= threshold else 0 for pred in all_y_pred]

# Compute final confusion matrix using all predictions
final_conf_matrix = confusion_matrix(all_y_true, y_test_pred_binary, labels=[0, 1])

# Compute final performance metrics
final_accuracy = accuracy_score(all_y_true, y_test_pred_binary)
final_auc = roc_auc_score(all_y_true, all_y_pred)
final_recall = recall_score(all_y_true, y_test_pred_binary, zero_division=0)
final_precision = precision_score(all_y_true, y_test_pred_binary, zero_division=0)
final_balanced_accuracy = (final_recall + final_precision) / 2
final_f1 = (2 * final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0
fnr_value, npv_value = my_metrics.compute_fnr_npv(all_y_true, y_test_pred_binary)

# Print Final Model Performance
print(f"\nFinal Model Performance with Leave-One-Out CV:")
print(f"Accuracy: {final_accuracy:.4f}")
print(f"Balanced Accuracy: {final_balanced_accuracy:.4f}")
print(f"AUC: {final_auc:.4f}")
print(f"Recall: {final_recall:.4f}")
print(f"Precision: {final_precision:.4f}")
print(f"NPV: {npv_value:.4f}")
print(f"FNR: {fnr_value:.4f}")
print(f"F1-score: {final_f1:.4f}")


# prepare name from dict
# Prepare name from dict : Convert parameters dictionary into a string-friendly format
params_str = "_".join(f"{key}_{value}" for key, value in model_params.items())
save_name =f" {selected_dataset}_{selected_model}_hyperparam_{params_str}"

if selected_dataset == "BIO02":
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO03":
    label_name = ["Arrested", "Developped"]

# display how every point was plotted as the test set,
graphs.plot_classification_results(X, all_y_true, y_test_pred_binary,title=f"Prediction Distribution ({selected_model})",
                             save_path=f"results/prediction_distribution_{save_name}.png")

# Display and save Final Confusion Matrix
graphs.plot_confusion_matrix(final_conf_matrix, labels=label_name, title=f" Confusion Matrix ({selected_model})",
                             save_path=f"results/confusion_matrix_{save_name}.png")

# Plot and save Final ROC Curve
graphs.plot_final_roc_curve(all_y_true, all_y_pred, title=f" ROC Curve ({selected_model})",
                            save_path=f"results/roc_curve_{save_name}.png")



# Keep plots open for 20 seconds
plt.pause(60)