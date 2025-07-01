# %% IMPORT DEPENDENCIES
import warnings
warnings.filterwarnings("ignore")  # Ignore all warnings

import config
import data_loader
from my_metrics import *
from graphs import *
from preprocessing import *
import matplotlib.pyplot as plt
import os
from sklearn.metrics import  confusion_matrix



# %%LOAD DATA
# load the data
selected_dataset = "BIO03"  # Change this to switch datasets
filename = config.DATA_PATH[selected_dataset]
X_original, y_original , feature_names = data_loader.load_data_from_excel(filename)

#X_original, y_original , feature_names = data_loader.load_ML_test_data_from_excel(filename)
#X_original = X_original[:, 2:];feature_names = feature_names[2:]
# %% SETUP PARAMETERS
# Prevent Joblib multiprocessing issues, it depends on your computer, and only important for large datasets or heavy computation
# note that hyperopt isn't multiprocessing so far
#os.environ["LOKY_MAX_CPU_COUNT"] = "32"  # Limits Joblib
os.environ["OMP_NUM_THREADS"] = "24"  # Limits OpenMP (XGBoost, numpy, etc.)
#os.environ["MKL_NUM_THREADS"] = "32"  # Limits MKL (Scikit-learn)
#os.environ["OPENBLAS_NUM_THREADS"] = "32"  # Limits OpenBLAS (numpy)

# Define whether to use MLflow
USE_MLFLOW = True  # Set to False to disable tracking

# Define the elements to extract from dict, these are the main parameters of the run
# Select model easily by changing this variable
selected_model = "SVM"  # Change this to test different models (e.g., "AdaBoost", "KNN", etc.)
# Set parameters
seed = 42  # Reproducibility
nb_PC = 14
# Ensure nb_PC doesn't exceed the number of features in X_original
nb_PC = min(nb_PC, X_original.shape[1])
save_plot = False
task = "classification" # define if you want a classification or regression

preprocessing_param = {
    "SMOTE": {"do_SMOTE" : True,
              "smote_k_neighbors": 4},
    "PCA" : {"do_PCA": True,
             "nb_PC": nb_PC},
    "STAND": {"do_standardize": True},
    "SEED" : seed
}

# split and cv parameters
split_cv_param = {
    #"split_type" : "stratified", # comment this line for no split, stratified, classic, or custom_imbalanced
    "test_size" : 0.2,
    "cv_type" :"LOO",# cy_type can be LOO, STRAT, KFOLD
    "n_folds" : 4,
    "shuffle":False,
    "seed":seed}

# Determine model type for SHAP
if selected_model in ["XGBoost"]:
    model_type = "tree"
elif selected_model in ["Logistic", "Ridge","LDA"]:
    model_type = "linear"
else:
    model_type = "kernel"  # Generic fallback

# create a label name for plot saving
if selected_dataset == "BIO02":
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO03":
    label_name = ["Arrested", "Developed"]
else:
    label_name = ["test0", "test1"]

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
            "params": {"nb_PC": 3,"covariance_type":"spherical", "max_iter": 100}
    },
    "NB": {
        "params": {"var_smoothing": 0.05,  "threshold": 0.5}
    },
    "SVM": { # for bio 3 without hyperopt
        "params": {"C": 10, "kernel":"rbf","gamma":"scale","threshold": 0.15} # rbf and sigmoid or poly can be interesting
    },
    #"SVM": { # for bio 03 best result with hyperopt
    #    "params": {"C":  7, "kernel": "rbf", "gamma": "scale", "threshold": 0.25}
    #},
    #"SVM": {
    #    "params": {"C": 1, "linear": "rbf", "gamma": "scale", "threshold": 0.5}
    #},
    #"SVM": { #best result BIO02 without hyperopt
    #    "params": {"C": 10, "kernel": "rbf", "gamma": "scale", "threshold": 0.5}
    #},
    #"SVM": { #best result BIO02 with hyperopt
    #    "params": {"C": 7, "kernel": "rbf", "gamma": "scale", "threshold": 0.6}
    #},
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


# %% MODEL TRAINING WITH CV
# Retrieve selected model function and parameters
model_params = models[selected_model]["params"]
if split_cv_param.get("split_type") is not None:
    X_train_val, X_test, y_train_val, y_test_true = get_train_test_splits(X_original, y_original, split_cv_param)
    y_train_val_true, y_train_val_pred, y_train_val_binary = perform_cv(X_train_val, y_train_val, selected_model, model_params, preprocessing_param, split_cv_param)
else:
    y_train_val_true, y_train_val_pred, y_train_val_binary = perform_cv(X_original, y_original, selected_model, model_params, preprocessing_param, split_cv_param)
    X_train_val = X_original; y_train_val = y_original
# %% PLOT MODEL CV RESULT
# some plots require proba instead of binary classification
threshold = models[selected_model]["params"].get("threshold", 0.5)

# Compute final confusion matrix using all predictions
final_conf_matrix = confusion_matrix(y_train_val_true, y_train_val_binary, labels=[0, 1])

# Compute final performance metrics
metrics = compute_and_print_classification_metrics(y_train_val_true, y_train_val_pred,threshold,print_metrics=True)

# Prepare name from dict : Convert parameters dictionary into a string-friendly format
params_str = "_".join(f"{key}_{value}" for key, value in model_params.items())
save_name =f" {selected_dataset}_{selected_model}_hyperparam_{params_str}"

# Display and save Final Confusion Matrix
plot_confusion_matrix(final_conf_matrix, labels=label_name, title=f" Confusion Matrix ({selected_model})",
                             save_path=f"results/confusion_matrix_{save_name}.svg",save_plot=save_plot)

if preprocessing_param["PCA"]["do_PCA"]:
    # Plot the feature loadings on the PC
    plot_pca_feature_matrix(X_train_val, n_components=preprocessing_param["PCA"]["nb_PC"], feature_names=feature_names,
                            title=f" PC Loadings Heatmap ({selected_model})",
                            save_path=f"results/PC_loadings_heatmap{save_name}.svg", save_plot=save_plot)
    feature_names = [f"PC{i}" for i in range(1, preprocessing_param["PCA"]["nb_PC"] + 1)]

# display how every point was plotted as the test set,
plot_classification_results(X_train_val, y_train_val_true, y_train_val_binary,preprocessing_param=preprocessing_param,feature_names=feature_names,title=f"Prediction Distribution Train Validation Set ({selected_model})",
                             save_path=f"results/prediction_distribution_train_set_{save_name}.svg",save_plot=save_plot,legend_labels=label_name)

# Plot and save Final ROC Curve
plot_final_roc_curve(y_train_val_true, y_train_val_pred, title=f" ROC Curve ({selected_model})",
                            save_path=f"results/roc_curve_{save_name}.svg",save_plot=save_plot)

# %% DISPLAY AND COMPUTE SHAP PLOTS
# retrain the model on the whole dataset for SHAP
# use only standardise and PCA
preprocessing_param["SMOTE"]["do_SMOTE"] = False

if split_cv_param.get("split_type") is not None:
    X_train, y_train, X_test = preprocess_data(X_train_val,y_train_val,preprocessing_param,X_test=X_test)
    # Train and predict using the selected model
    model = train_model(selected_model, X_train, y_train, task="classification", model_params=model_params)
    y_test_pred = make_prediction(model, X_test, task="classification")
else:
    X_train, y_train, _,_ = preprocess_data(X_train_val, y_train_val, preprocessing_param)
    # Train and predict using the selected model
    model = train_model(selected_model, X_train, y_train, task="classification", model_params=model_params)


#"""
# Run SHAP on the final trained model
feature_ranking = plot_shap_summary(model, X_train, feat_names =feature_names[0:8],model_type=model_type, save_path=f"results/shap_summary_{save_name}.svg",save_plot=save_plot)
_= plot_shap_bar(model, X_train, feat_names =feature_names[0:8], model_type=model_type, save_path=f"results/shap_bar_{save_name}.svg",save_plot=save_plot)
#plot_shap_dependence(model, X_train, feature_idx=0, model_type=model_type, save_path=f"results/shap_dependence_{save_name}.svg",save_plot=save_plot)
# warning, this plot prevents others to open for an unkown reason, so make it the last one
#plot_shap_decision_for_binary(model, X_train, model_type=model_type, feat_names=feature_names, save_path=f"results/shap_decision_all_{save_name}.svg",save_plot=save_plot)

# display the classification but on the two most important features according to SHAP
top_features = [feature_ranking[i][0] for i in range(2)]
top_feature_indices = [feature_names.index(feat) for feat in top_features]
plot_classification_results(X_train, y_train_val_true, y_train_val_binary,preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot = top_feature_indices,title=f"Prediction Distribution Train Validation Set ({selected_model})",
                             save_path=f"results/prediction_distribution_top_features_train_val_set_{save_name}.svg",save_plot=save_plot,legend_labels=label_name)


# %% COMPUTE FINAL TEST RESULTS
if split_cv_param.get("split_type") is not None:
    metrics_dict = compute_and_print_classification_metrics(y_test_true, y_test_pred,threshold,print_metrics=True)

    # Convert predictions to binary based on threshold
    y_test_pred_binary = [1 if pred >= threshold else 0 for pred in y_test_pred]

    plot_classification_results(X_test, y_test_true, y_test_pred_binary,preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot = top_feature_indices,title=f"Prediction Distribution Test Set ({selected_model})",
                             save_path=f"results/prediction_distribution_top_features_test_set_{save_name}.svg",save_plot=save_plot,legend_labels=label_name)
    # Call the plot function
    score_rand = significance_permutation_test(model=model,X_test=X_test,y_test=y_test_true,true_score=metrics_dict["AUC"],
                                               seed=seed, nb_of_permutation=5000,selected_metric="Accuracy", task=task, threshold=threshold)
    plot_permutation_results(score_rand, metrics_dict["Accuracy"], task, title=f"Permutation Test ({selected_model})", save_path=f"results/permutation_test_{save_name}.svg", save_plot=save_plot)
# %% TIME BEFORE PLOT CLOSE
# Keep plots open for a time in seconds
plt.pause(180)
