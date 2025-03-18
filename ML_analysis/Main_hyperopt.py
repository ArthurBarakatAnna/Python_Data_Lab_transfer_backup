# %% IMPORT DEPENDENCIES
import warnings

warnings.filterwarnings("ignore")

from hyperopt import fmin, tpe, hp, Trials, space_eval
import config
import data_loader
from my_metrics import *
from graphs import *
from ML_tools import *
from model_pipeline import *
import matplotlib.pyplot as plt
import os
from sklearn.metrics import  confusion_matrix
from functools import partial

# Prevent Joblib multiprocessing issues, it depends on your computer, and only important for large datasets or heavy computation
# note that hyperopt isn't multiprocessing so far
#os.environ["LOKY_MAX_CPU_COUNT"] = "32"  # Limits Joblib
os.environ["OMP_NUM_THREADS"] = "24"  # Limits OpenMP (XGBoost, numpy, etc.)
#os.environ["MKL_NUM_THREADS"] = "32"  # Limits MKL (Scikit-learn)
#os.environ["OPENBLAS_NUM_THREADS"] = "32"  # Limits OpenBLAS (numpy)

# %% SETUP PARAMETERS AND DATA
# Load dataset
selected_dataset = "BIO02"
selected_model = "SVM"
# Set parameters
seed = 42  # Reproducibility
save_plot = False
max_evals = 100 # number of evaluation round in hyperopt
task = "classification" # define if you want a classification or regression
mlflow_active = True  # Set to False to disable MLflow logging

preprocessing_param = {
    "SMOTE": {"do_SMOTE" : True,
              "smote_k_neighbors": 4},
    "PCA" : {"do_PCA": True,
             "nb_PC": 14},
    "STAND": {"do_standardize": True},
    "SEED" : seed
}

# split and cv parameters
split_cv_param = {
    "split_type" : "stratified", # can be None for no split, stratified, classic, or custom_imbalanced
    "test_size": 0.2,
    "cv_type" :"LOO",# cy_type can be LOO, STRAT, KFOLD
    "n_folds" : 4,
    "shuffle":False,
    "seed":seed}

if selected_model in ["XGBoost"]:
    SHAP_model_type = "tree"
elif selected_model in ["Logistic", "Ridge","LDA"]:
    SHAP_model_type = "linear"
else:
    SHAP_model_type = "kernel"  # Generic fallback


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
all_y_true,all_y_pred, y_test_pred_binary = perform_cv(X, y, selected_model, best_params, preprocessing_param, split_cv_param)

# %% PLOT MODEL CV RESULT
threshold = best_params.get("threshold", 0.5)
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
                             save_path=f"results/confusion_matrix_{save_name}.png",save_plot=save_plot)

# Plot the feature loadings on the PC
plot_pca_feature_matrix(X, n_components=preprocessing_param["PCA"]["nb_PC"], feature_names=feature_names, title=f" PC Loadings Heatmap ({selected_model})",
                            save_path=f"results/PC_loadings_heatmap{save_name}.png",save_plot=save_plot)
if preprocessing_param["PCA"]["do_PCA"] == True:
    feature_names = [f"PC{i}" for i in range(1, preprocessing_param["PCA"]["nb_PC"] + 1)]

# display how every point was plotted as the test set,
plot_classification_results(X, all_y_true, y_test_pred_binary,feature_names=feature_names,feat_to_plot=[0,1],title=f"Prediction Distribution ({selected_model})",
                             save_path=f"results/prediction_distribution_{save_name}.png",save_plot=save_plot)

# Plot and save Final ROC Curve
plot_final_roc_curve(all_y_true, all_y_pred, title=f" ROC Curve ({selected_model})",
                            save_path=f"results/roc_curve_{save_name}.png",save_plot=save_plot)

# %% DISPLAY AND COMPUTE SHAP PLOTS
### DISPLAY SHAP plots
# retrain the model on the whole dataset for SHAP
# use only standardise and PCA
preprocessing_param["SMOTE"]["do_SMOTE"] = False
X, y, _ = preprocess_data(X,y,preprocessing_param)

# Train and predict using the selected model
model = train_model(selected_model, X, y, task="classification", model_params=best_params)

# Run SHAP on the final trained model
plot_shap_summary(model, X, feat_names =feature_names,model_type=SHAP_model_type, save_path=f"results/shap_summary_{save_name}.png",save_plot=save_plot)
feature_ranking = plot_shap_bar(model, X, feat_names =feature_names, model_type=SHAP_model_type, save_path=f"results/shap_bar_{save_name}.png",save_plot=save_plot)
#plot_shap_dependence(model, X, feature_idx=0, model_type=SHAP_model_type, save_path=f"results/shap_dependence_{save_name}.png",save_plot=save_plot)

# display the classification but on the two most important features according to SHAP
top_features = [feature_ranking[i][0] for i in range(2)]
top_feature_indices = [feature_names.index(feat) for feat in top_features]
plot_classification_results(X, all_y_true, y_test_pred_binary,feature_names=feature_names,feat_to_plot = top_feature_indices,title=f"Prediction Distribution ({selected_model})",
                             save_path=f"results/prediction_distribution_{save_name}.png",save_plot=save_plot)

# warning, this plot prevents others to open for an unkown reason, so make it the last one
plot_shap_decision_for_binary(model, X, model_type=SHAP_model_type, feat_names=feature_names, save_path=f"results/shap_decision_all_{save_name}.png",save_plot=save_plot)


# Keep plots open for 20 seconds
plt.pause(180)
