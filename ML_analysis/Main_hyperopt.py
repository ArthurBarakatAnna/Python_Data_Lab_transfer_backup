# %% IMPORT DEPENDENCIES
import warnings

warnings.filterwarnings("ignore")

from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, space_eval
import config
import data_loader
from ML_models import *
from my_metrics import *
from graphs import *
from ML_tools import *
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import LeaveOneOut
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, precision_score, confusion_matrix
from functools import partial

# Prevent Joblib multiprocessing issues, it depends on your computer, and only important for large datasets or heavy computation
# note that hyperopt isn't multiprocessing so far
#os.environ["LOKY_MAX_CPU_COUNT"] = "32"  # Limits Joblib
os.environ["OMP_NUM_THREADS"] = "24"  # Limits OpenMP (XGBoost, numpy, etc.)
#os.environ["MKL_NUM_THREADS"] = "32"  # Limits MKL (Scikit-learn)
#os.environ["OPENBLAS_NUM_THREADS"] = "32"  # Limits OpenBLAS (numpy)

# %% SETUP PARAMETERS AND DATA
# Load dataset
selected_dataset = "BIO03"
selected_model = "SVM"
# Set parameters
seed = 42  # Reproducibility
max_evals = 100 # number of evaluation round in hyperopt
task = "classification" # define if you want a classification or regression
preprocessing_param = {
    "SMOTE": {"do_SMOTE" : True,
              "smote_k_neighbors": 4},
    "PCA" : {"do_PCA": True,
             "nb_PC": 14},
    "STAND": {"do_standardize": True},
}

# load data and it's path
filename = config.DATA_PATH[selected_dataset]
X, y , feature_names = data_loader.load_data_from_excel(filename)

# Define available models, training functions, and hyperparameter spaces
models = {
    "QDA": {
        "hyperopt_space": {
            "reg_param": hp.uniform("reg_param", 0.01, 1.0),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "LDA": {
        "hyperopt_space": {
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "GMM": {
        "hyperopt_space": {
            "n_components": hp.choice("n_components", [2, 3, 4, 5]),  # Allow multiple components
            "covariance_type": hp.choice("covariance_type", ["full", "tied", "diag", "spherical"]),
            "max_iter": hp.choice("max_iter", [200, 500, 1000])
        }
    },
    "NB": {
        "hyperopt_space": {
            "var_smoothing": hp.loguniform("var_smoothing", -9, -3),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "SVM": {
        "hyperopt_space": {
            "C": hp.uniform("C", 0.1, 10),
            "kernel": hp.choice("kernel", ["linear", "rbf", "sigmoid"]),
            "gamma": hp.choice("gamma", ["scale", "auto"]),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "Ridge": {
        "hyperopt_space": {
            "alpha": hp.uniform("alpha", 0.00, 10),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "Logistic": {
        "hyperopt_space": {
            "C": hp.uniform("C", 0.01, 5),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "AdaBoost": {
        "hyperopt_space": {
            "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
            "learning_rate": hp.uniform("learning_rate", 0.01, 1.0),
            "tree_depth": hp.choice("tree_depth", [1, 3, 5,10]),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "XGBoost": {
        "hyperopt_space": {
            "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
            "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
            "max_depth": hp.choice("max_depth", [3, 5, 7]),
            "gamma": hp.uniform("gamma", 0, 0.5),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "KNN": {
        "hyperopt_space": {
            "nearest_neighbor": hp.choice("nearest_neighbor", range(1, 20))
        }
    }
}

# %% DESIGN CV
# Leave-One-Out Cross-Validation (LOO-CV)
total_folds = len(X)
loo = LeaveOneOut()
splits = list(loo.split(X))

# %% RUN HYPEROPT
trials = Trials()
best_params = fmin(fn=partial(hyperopt_train, X=X, y=y,splits=splits,seed=seed,task=task,selected_model=selected_model,
                              preprocessing_param=preprocessing_param), space=models[selected_model]["hyperopt_space"],
                              algo=tpe.suggest, max_evals=max_evals,trials=trials,rstate=np.random.default_rng(seed))
# Extract best kernel as best_params has indexes for hp.choice lists
best_params=space_eval(models[selected_model], best_params)["hyperopt_space"]
print("Best Hyperparameters:", best_params)

# %% MODEL TRAINING WITH CV
# Initialize storage for predictions and true labels
all_y_true = []
all_y_pred = []

# Leave-One-Out Cross-Validation (LOO-CV)
loo = LeaveOneOut()
splits = list(loo.split(X))
num_splits = len(splits)

# Compute a SMOTE instance
smote = SMOTE(sampling_strategy=1.0, random_state=seed, k_neighbors=preprocessing_param["SMOTE"]["smote_k_neighbors"])

print(f"Total Expected Folds: {num_splits}")
print(f"Actual Generated Folds: {len(splits)}")

# Retrieve selected model function and parameters
threshold = best_params.get("threshold", 0.5)

fold = 0
for train_index, test_index in splits:
    fold += 1
    print(f"Processing fold {fold}/{num_splits}...")

    # Split data
    X_train, X_valid = X[train_index], X[test_index]
    y_train, y_valid = y[train_index], y[test_index]

    # Apply SMOTE
    X_train, y_train = smote.fit_resample(X_train, y_train)

    # Standardize & PCA
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_valid = scaler.transform(X_valid)
    if preprocessing_param["PCA"]["do_PCA"]:
        pca = PCA(n_components=preprocessing_param["PCA"]["nb_PC"])
        X_train = pca.fit_transform(X_train)
        X_valid = pca.transform(X_valid)
    else:
        X_train = X_train
        X_valid = X_valid

    model = train_model(selected_model, X_train, y_train, task="classification", model_params=best_params,
                        threshold=threshold)
    # train model and do validation prediction
    y_pred = make_prediction(model, X_valid, task="classification")

    # Store true and predicted labels
    all_y_true.append(y_valid[0])
    all_y_pred.append(y_pred[0])

# some metrics requires proba instead of binary classification
y_test_pred_binary = [1 if pred >= threshold else 0 for pred in all_y_pred]
# %% PLOT MODEL CV RESULT
# Compute final confusion matrix using all predictions
final_conf_matrix = confusion_matrix(all_y_true, y_test_pred_binary, labels=[0, 1])

# Compute final performance metrics
metrics = compute_and_print_classification_metrics(all_y_true, all_y_pred,threshold)

### DISPLAY Model Performance
save_name = generate_save_name(selected_dataset, selected_model, best_params)

label_name=[]
if selected_dataset == "BIO02":
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO03":
    label_name = ["Arrested", "Developped"]

# Display and save Final Confusion Matrix
plot_confusion_matrix(final_conf_matrix, labels=label_name, title=f" Confusion Matrix ({selected_model})",
                             save_path=f"results/confusion_matrix_{save_name}.png")

# Plot the feature loadings on the PC
plot_pca_feature_matrix(X, n_components=preprocessing_param["PCA"]["nb_PC"], feature_names=feature_names, title=f" PC Loadings Heatmap ({selected_model})",
                            save_path=f"results/PC_loadings_heatmap{save_name}.png")
if preprocessing_param["PCA"]["do_PCA"] == True:
    feature_names = [f"PC{i}" for i in range(1, preprocessing_param["PCA"]["nb_PC"] + 1)]

# display how every point was plotted as the test set,
plot_classification_results(X, all_y_true, y_test_pred_binary,feature_names=feature_names,feat_to_plot=[0,1],title=f"Prediction Distribution ({selected_model})",
                             save_path=f"results/prediction_distribution_{save_name}.png")

# Plot and save Final ROC Curve
plot_final_roc_curve(all_y_true, all_y_pred, title=f" ROC Curve ({selected_model})",
                            save_path=f"results/roc_curve_{save_name}.png")

# %% DISPLAY AND COMPUTE SHAP PLOT
### DISPLAY SHAP plots
# retrain the model on the whole dataset for SHAP
# Standardize & PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

if preprocessing_param["PCA"]["do_PCA"] == True:
    pca = PCA(n_components=preprocessing_param["PCA"]["nb_PC"])
    X_scaled = pca.fit_transform(X_scaled)
else:
    X_scaled = X_scaled[:,0:preprocessing_param["PCA"]["nb_PC"]]

# Determine model type for

if selected_model in ["XGBoost"]:
    model_type = "tree"
elif selected_model in ["Logistic", "Ridge","LDA"]:
    model_type = "linear"
else:
    model_type = "kernel"  # Generic fallback


# Train and predict using the selected model
model = train_model(selected_model, X_scaled, y, task="classification", model_params=best_params)

# Run SHAP on the final trained model
plot_shap_summary(model, X_scaled, feat_names =feature_names,model_type=model_type, save_path=f"results/shap_summary_{save_name}.png")
feature_ranking = plot_shap_bar(model, X_scaled, feat_names =feature_names, model_type=model_type, save_path=f"results/shap_bar_{save_name}.png")
#plot_shap_dependence(model, X, feature_idx=0, model_type=model_type, save_path=f"results/shap_dependence_{save_name}.png")


# display the classification but on the two most important features according to SHAP
top_features = [feature_ranking[i][0] for i in range(2)]
top_feature_indices = [feature_names.index(feat) for feat in top_features]
plot_classification_results(X, all_y_true, y_test_pred_binary,feature_names=feature_names,feat_to_plot = top_feature_indices,title=f"Prediction Distribution ({selected_model})",
                             save_path=f"results/prediction_distribution_{save_name}.png")

# Keep plots open for 20 seconds
plt.pause(180)
