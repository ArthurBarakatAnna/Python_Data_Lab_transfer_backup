import warnings
warnings.filterwarnings("ignore")  # Ignore all warnings

import config
import data_loader
from ML_models import *
from my_metrics import *
from graphs import *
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
selected_dataset = "BIO03"  # Change this to switch datasets
# Select model easily by changing this variable
selected_model = "SVM"  # Change this to test different models (e.g., "AdaBoost", "KNN", etc.)
# Set parameters
n_components = 14  # Number of principal components
random_seed = 42  # Reproducibility
smote_k_neighbors = 4  # SMOTE setting
task = "classification" # define if you want a classification or regression
# parameters of the run
do_PCA = True

filename = config.DATA_PATH[selected_dataset]
X, y , feature_names = data_loader.load_data_from_excel(filename)
print(f"Starting fold processing at {time.time()}")

# Define available models and their parameters
models = {
    #"QDA": {
    #    "train_function": train_and_predict_qda,
    #    "params": {"reg_param": 0.4, "threshold": 0.5}
    #},
    "QDA": { # for bio 03
        "params": {"reg_param": 0.5670920043945082, "threshold": 0.5886834300983982}
    },
    "LDA": {
        "params": {"threshold": 0.5}
    },
    "GMM": {
            "params": {"n_components": 3,"covariance_type":"spherical", "max_iter": 100}
    },
    "NB": {
        "params": {"var_smoothing": 0.05,  "threshold": 0.5}
    },
    #"SVM": { # for bio 3 without hyperopt
    #    "params": {"C": 10, "kernel":"rbf","gamma":"scale","threshold": 0.15} # rbf and sigmoid or poly can be interesting
    #},
    "SVM": { # for bio 03 best result with hyperopt
        "params": {"C":  7, "kernel": "rbf", "gamma": "scale", "threshold": 0.25}
    },
   #"SVM": { #best result BIO02 without hyperopt
    #    "params": {"C": 1, "kernel": "rbf", "gamma": "scale", "threshold": 0.5}
   # },
    "Ridge": {
        "params": {"alpha": 1, "threshold": 0.5}
    },
    "Logistic": {
        "params": {"C": 1.5, "threshold": 0.5}
    },
    #"AdaBoost": {
     #   "params": {
     #       "n_estimators": 100,
     #       "learning_rate": 0.1,
     #       "tree_depth": 3,
     #       "threshold": 0.5
      #  }
    #},
    "AdaBoost": {
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.928610632403142,
            "tree_depth": 3,
            "threshold": 0.6391109860989143
        }
    },
    "XGBoost": {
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
        "params": {"nearest_neighbor": 5}
    },
    "LinearRegression": {
        "params": {}
    },
    "Dummy": {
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
    model_params = models[selected_model]["params"]

    # Train and predict using the selected model
    #model, y_train_pred, y_pred = model_train_func(X_train_pca, y_train_resampled, X_test_pca, model_params,do_threshold=False)

    # Train and predict using the selected model
    #model = train_model(selected_model, X_train_pca, y_train_resampled, task, model_params)
    #y_train_pred, y_pred = predict_model(model, X_train_pca, X_test_pca, y_train_resampled, task, apply_threshold=True)
    threshold = model_params.get("threshold", 0.5)
    model = train_model(selected_model, X_train_pca, y_train_resampled, task="classification", model_params=model_params, threshold=threshold)
    # train model and do validation prediction
    y_pred = make_prediction(model, X_test_pca, task="classification")
    # Store true and predicted labels
    all_y_true.append(y_test[0])
    all_y_pred.append(y_pred[0])

# some plots require proba instead of binary classification
threshold = models[selected_model]["params"].get("threshold", 0.5)
y_test_pred_binary = [1 if pred >= threshold else 0 for pred in all_y_pred]

# Compute final confusion matrix using all predictions
final_conf_matrix = confusion_matrix(all_y_true, y_test_pred_binary, labels=[0, 1])

# Compute final performance metrics
metrics = compute_and_print_classification_metrics(all_y_true, all_y_pred,threshold)


# prepare name from dict
# Prepare name from dict : Convert parameters dictionary into a string-friendly format
params_str = "_".join(f"{key}_{value}" for key, value in model_params.items())
save_name =f" {selected_dataset}_{selected_model}_hyperparam_{params_str}"

if selected_dataset == "BIO02":
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO03":
    label_name = ["Arrested", "Developped"]


# Display and save Final Confusion Matrix
plot_confusion_matrix(final_conf_matrix, labels=label_name, title=f" Confusion Matrix ({selected_model})",
                             save_path=f"results/confusion_matrix_{save_name}.png")
# Plot the feature loadings on the PC
plot_pca_feature_matrix(X, n_components=n_components, feature_names=feature_names, title=f" PC Loadings Heatmap ({selected_model})",
                            save_path=f"results/PC_loadings_heatmap{save_name}.png")
if do_PCA == True:
    feature_names = [f"PC{i}" for i in range(1, n_components + 1)]

# display how every point was plotted as the test set,
plot_classification_results(X, all_y_true, y_test_pred_binary,feature_names=feature_names,title=f"Prediction Distribution ({selected_model})",
                             save_path=f"results/prediction_distribution_{save_name}.png")

# Plot and save Final ROC Curve
plot_final_roc_curve(all_y_true, all_y_pred, title=f" ROC Curve ({selected_model})",
                            save_path=f"results/roc_curve_{save_name}.png")

# retrain the model on the whole dataset for SHAP
# Standardize & PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

if do_PCA == True:
    pca = PCA(n_components=n_components)
    X_scaled = pca.fit_transform(X_scaled)
else:
    X_scaled = X_scaled[:,0:n_components]

# Determine model type for

if selected_model in ["XGBoost"]:
    model_type = "tree"
elif selected_model in ["Logistic", "Ridge","LDA"]:
    model_type = "linear"
else:
    model_type = "kernel"  # Generic fallback


# Train and predict using the selected model
model = train_model(selected_model, X_scaled, y, task="classification", model_params=model_params)

#"""
# Run SHAP on the final trained model
feature_ranking = plot_shap_summary(model, X_scaled, feat_names =feature_names,model_type=model_type, save_path=f"results/shap_summary_{save_name}.png")
feature_ranking = plot_shap_bar(model, X_scaled, feat_names =feature_names, model_type=model_type, save_path=f"results/shap_bar_{save_name}.png")
#plot_shap_dependence(model, X, feature_idx=0, model_type=model_type, save_path=f"results/shap_dependence_{save_name}.png")

# display the classification but on the two most important features according to SHAP
top_features = [feature_ranking[i][0] for i in range(2)]
top_feature_indices = [feature_names.index(feat) for feat in top_features]
plot_classification_results(X, all_y_true, y_test_pred_binary,feature_names=feature_names,feat_to_plot = top_feature_indices,title=f"Prediction Distribution ({selected_model})",
                             save_path=f"results/prediction_distribution_{save_name}.png")

# Keep plots open for 20 seconds
plt.pause(180)
