import warnings

warnings.filterwarnings("ignore")

from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, space_eval
import config
import data_loader
from ML_models import *
import my_metrics
from graphs import *
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import LeaveOneOut
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, confusion_matrix

# Prevent Joblib multiprocessing issues
os.environ["JOBLIB_MULTIPROCESSING"] = "0"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

# Load dataset
selected_dataset = "BIO03"
selected_model = "SVM"
do_PCA = True
# Set parameters
nb_PC = 14  # Number of principal components
random_seed = 42  # Reproducibility
smote_k_neighbors = 4  # SMOTE setting
max_evals = 10 # number of evaluation round in hyperopt
task = "classification" # define if you want a classification or regression

filename = config.DATA_PATH[selected_dataset]
X, y , feature_names = data_loader.load_data_from_excel(filename)

# Define available models, training functions, and hyperparameter spaces
models = {
    "QDA": {
        "train_function": train_and_predict_qda,
        "hyperopt_space": {
            "reg_param": hp.uniform("reg_param", 0.01, 1.0),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "LDA": {
        "train_function": train_and_predict_lda,
        "hyperopt_space": {
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "GMM": {
        "train_function": train_and_predict_gmm,
        "hyperopt_space": {
            "n_components": hp.choice("n_components", [2, 3, 4, 5]),  # Allow multiple components
            "covariance_type": hp.choice("covariance_type", ["full", "tied", "diag", "spherical"]),
            "max_iter": hp.choice("max_iter", [200, 500, 1000])
        }
    },
    "NB": {
        "train_function": train_and_predict_naive_bayes,
        "hyperopt_space": {
            "var_smoothing": hp.loguniform("var_smoothing", -9, -3),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "SVM": {
        "train_function": train_and_predict_svm,
        "hyperopt_space": {
            "C": hp.uniform("C", 0.1, 10),
            "kernel": hp.choice("kernel", ["linear", "rbf", "sigmoid"]),
            "gamma": hp.choice("gamma", ["scale", "auto"]),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "Ridge": {
        "train_function": train_and_predict_ridge,
        "hyperopt_space": {
            "alpha": hp.uniform("alpha", 0.00, 10),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "Logistic": {
        "train_function": train_and_predict_logistic,
        "hyperopt_space": {
            "C": hp.uniform("C", 0.01, 5),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "AdaBoost": {
        "train_function": train_and_predict_adaboost,
        "hyperopt_space": {
            "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
            "learning_rate": hp.uniform("learning_rate", 0.01, 1.0),
            "tree_depth": hp.choice("tree_depth", [1, 3, 5,10]),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "XGBoost": {
        "train_function": train_and_predict_xgboost,
        "hyperopt_space": {
            "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
            "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
            "max_depth": hp.choice("max_depth", [3, 5, 7]),
            "gamma": hp.uniform("gamma", 0, 0.5),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "KNN": {
        "train_function": train_and_predict_KNN,
        "hyperopt_space": {
            "nearest_neighbor": hp.choice("nearest_neighbor", range(1, 20))
        }
    }
}

# Leave-One-Out Cross-Validation (LOO-CV)
total_folds = len(X)
loo = LeaveOneOut()
splits = list(loo.split(X))


def hyperopt_train(params):
    """ Function to optimize hyperparameters using LOO-CV """
    global X, y
    smote = SMOTE(sampling_strategy=1.0, random_state=random_seed, k_neighbors=smote_k_neighbors)
    scores = []

    for train_idx, valid_idx in splits:
        X_train, X_valid = X[train_idx], X[valid_idx]
        y_train, y_valid = y[train_idx], y[valid_idx]

        # Apply SMOTE
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        # Standardization & PCA
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_res)
        X_valid_scaled = scaler.transform(X_valid)

        if do_PCA:
            pca = PCA(n_components=nb_PC)
            X_train_pca = pca.fit_transform(X_train_scaled)
            X_valid_pca = pca.transform(X_valid_scaled)
        else:
            X_train_pca, X_valid_pca = X_train_scaled, X_valid_scaled

        # Train model with the given parameters
        #model_train_func = models[selected_model]["train_function"]
        #model, _, y_valid_pred = model_train_func(X_train_pca, y_train_res, X_valid_pca, params,do_threshold=True)

        # Train and predict using the selected model
        model = train_model(selected_model, X_train_pca, y_train_res, task, params)
        y_train_pred, y_valid_pred = predict_model(model, X_train_pca, X_valid_pca, y_train_res, task,
                                             apply_threshold=True)

        # some plots require proba instead of binary classification
        threshold = params.get("threshold", 0.5)
        y_valid_pred_binary = [1 if pred >= threshold else 0 for pred in y_valid_pred]
        scores.append(accuracy_score(y_valid, y_valid_pred_binary))

    return {"loss": -np.mean(scores), "status": STATUS_OK}


# Run Hyperparameter Optimization using LOO-CV
trials = Trials()
best_params = fmin(fn=hyperopt_train, space=models[selected_model]["hyperopt_space"], algo=tpe.suggest, max_evals=max_evals,
                   trials=trials,rstate=np.random.default_rng(random_seed))


# Extract best kernel as best_params has indexes for hp.choice lists
best_params=space_eval(models[selected_model], best_params)

print("Best Hyperparameters:", best_params)
#best_params = {"train_function": ML_models.train_and_predict_svm,
#        "hyperopt_space": {"C":  10, "kernel": "rbf", "gamma": "scale", "threshold": 0.15}}
"""best_params = {
    "hyperopt_space": {
        "C": 10,
        "gamma": "scale",
        "kernel": "rbf",
        "threshold": 0.15
    },
    "train_function": ML_models.train_and_predict_svm  # No parentheses, just the function reference
}"""
print("Best Hyperparameters:", best_params)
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
        pca = PCA(n_components=nb_PC)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
    else:
        X_train_pca = X_train_scaled
        X_test_pca = X_test_scaled

    # Retrieve selected model function and parameters
    model_train_func = models[selected_model]["train_function"]
    model_params = best_params

    # Train and predict using the selected model
    model, y_train_pred, y_pred = model_train_func(X_train_pca, y_train_resampled, X_test_pca, model_params["hyperopt_space"])

    # Store true and predicted labels
    all_y_true.append(y_test[0])
    all_y_pred.append(y_pred[0])

# some plots require proba instead of binary classification
threshold = model_params["hyperopt_space"].get("threshold", 0.5)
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
# Filter only numerical and string hyperparameters
filtered_params = {k: v for k, v in model_params.items() if isinstance(v, (int, float, str))}

# Convert dictionary to a string-friendly format
params_str = "_".join(f"{key}_{value}" for key, value in filtered_params.items())

# Ensure the filename has no spaces or special characters
params_str = params_str.replace(" ", "_").replace("{", "").replace("}", "").replace(":", "").replace(",", "_")

# Create a valid filename
save_name = f"{selected_dataset}_{selected_model}_hyperparam_{params_str}"

# Check for filename length limit (Windows has a 255 character limit)
if len(save_name) > 200:
    save_name = save_name[:200]  # Truncate if too long

print("Final Save Name:", save_name)  # Debugging



if selected_dataset == "BIO02":
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO03":
    label_name = ["Arrested", "Developped"]

# Display and save Final Confusion Matrix
plot_confusion_matrix(final_conf_matrix, labels=label_name, title=f" Confusion Matrix ({selected_model})",
                             save_path=f"results/confusion_matrix_{save_name}.png")

# Plot the feature loadings on the PC
plot_pca_feature_matrix(X, n_components=nb_PC, feature_names=feature_names, title=f" PC Loadings Heatmap ({selected_model})",
                            save_path=f"results/PC_loadings_heatmap{save_name}.png")
if do_PCA == True:
    feature_names = [f"PC{i}" for i in range(1, nb_PC + 1)]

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
    pca = PCA(n_components=nb_PC)
    X_scaled = pca.fit_transform(X_scaled)
else:
    X_scaled = X_scaled[:,0:nb_PC]

# Determine model type for

if selected_model in ["XGBoost"]:
    model_type = "tree"
elif selected_model in ["Logistic", "Ridge","LDA"]:
    model_type = "linear"
else:
    model_type = "kernel"  # Generic fallback


# Train and predict using the selected model
model = train_model(selected_model, X_scaled, y, task="classification", model_params=best_params)

#"""
# Run SHAP on the final trained model
plot_shap_summary(model, X_scaled, feat_names =feature_names,model_type=model_type, save_path=f"results/shap_summary_{save_name}.png")
plot_shap_bar(model, X_scaled, feat_names =feature_names, model_type=model_type, save_path=f"results/shap_bar_{save_name}.png")
#plot_shap_dependence(model, X, feature_idx=0, model_type=model_type, save_path=f"results/shap_dependence_{save_name}.png")


# Keep plots open for 20 seconds
plt.pause(180)
