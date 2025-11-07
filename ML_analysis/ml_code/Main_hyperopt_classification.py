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
from feature_distinctiveness_analysis import *
from feature_engineering import *
import matplotlib.pyplot as plt
import os
from sklearn.metrics import  confusion_matrix
from functools import partial
import time
import shutil
from datetime import datetime

# Prevent Joblib multiprocessing issues, it depends on your computer, and only important for large datasets or heavy computation
# note that hyperopt isn't multiprocessing so far
#os.environ["LOKY_MAX_CPU_COUNT"] = "32"  # Limits Joblib
os.environ["OMP_NUM_THREADS"] = "24"  # Limits OpenMP (XGBoost, numpy, etc.)
#os.environ["MKL_NUM_THREADS"] = "32"  # Limits MKL (Scikit-learn)
#os.environ["OPENBLAS_NUM_THREADS"] = "32"  # Limits OpenBLAS (numpy)

# %% SETUP PARAMETERS AND DATA
# Load dataset
selected_dataset = "BIO03_EXP08_ORTHO"
selected_model = "XGBoost" # choose from: LDA,QDA,GMM,NB,Ridge,Logistic,SVM, AdaBoost, XGBoost, KNN
selected_optim_param = "B_ACC" # choose from: ACC,AUC,B_ACC,SENS,PREC,F1, MCC
# load the data
filename = config.DATA_PATH[selected_dataset]
X_original, y_original , feature_names = data_loader.load_data_from_excel(filename)
# if you need to test the test dataset
#X_original = X_original[:, 2:];feature_names = feature_names[2:]
print(f"Starting fold processing at {time.time()}")

# %% SETUP PARAMETERS
# Set parameters
seed = 42  # Reproducibility
save_plot = False
max_evals = 100 # number of evaluation round in hyperopt
task = "classification" # define if you want a classification or regression
mlflow_active = False  # Set to False to disable MLflow logging
nb_feat_max = 15
nb_PC = nb_feat_max
# Ensure nb_PC doesn't exceed the number of features in X_original
nb_PC = min(nb_PC, X_original.shape[1])
nb_datapoints = X_original.shape[0]

preprocessing_param = {
    "SMOTE": {"do_SMOTE" : True,
              "smote_k_neighbors":5}, # warning, if we apply SMOTE, SHAP will not see the same data and can differ from original results
    "PCA" : {"do_PCA": False,
             "nb_PC": nb_PC},
    "UMAP": {"do_UMAP": False,
            "nb_components": 3},
    "STAND": {"do_standardize": True},
    "OPLS": {
        "do_OPLS": True, # Warning, needs standardization to work properly, as it is sensitive to noise
        "n_components": 2,
        "plot_OPLS": True},  # total T0 to remove, default 5 (cuts some feature variance by half already)
    "check_transform": True,
    "SEED" : seed
}


feat_select_param = {
    "method": "MSURF", # can be MI (mutual info), REL (reliefF), SURF, MSURF (multisurf), MRMR
    "nb_feat": nb_feat_max,
    "verbose": False,
    "seed": seed
}
# creating new features from existing data
feature_eng_param = {
    "do_feat_ENG": False,  # clearer name than do_feature_eng
    "nb_feat_to_keep": 100,  # how many engineered features to keep globally
    "method": "classic", # can be classic, gp, or none
    "gp": {
        "do_GP": False,
        "function_set": ['add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv'], # can be 'add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv','sin', 'cos', 'tan', 'max', 'min'
        "generations": 20,
        "population_size": 10000,
        "parsimony_coefficient":0.01, #penalize too large feature name with too many effects. bigger is more restrictive
        "metric": "pearson",
        "hall_of_fame": 100,
        "SEED": seed,
    },
    "classic": {
        "do_CLASSIC": True,
        "function_set": ['sqrt', 'log','exp','square','cube', 'abs', 'inv','inv_square'],# can be 'sqrt', 'log','exp','square','cube', 'abs', 'inv','inv_square'
        "function_set_pairs": ['mul','ratio','sum','diff']# can be 'mul','ratio','sum','diff'
        }
}

# split and cv parameters
split_cv_param = {
    "split_type" : "stratified", # comment this line for no split, stratified, classic, or custom_imbalanced
    "test_size" : 0.3,
    "cv_type" :"STRAT",# cy_type can be LOO, STRAT, KFOLD
    "n_folds" : 4,
    "shuffle":True,
    "seed":seed}

# Determine model type for SHAP
if selected_model in ["XGBoost","Lightgbm","CatBoost"]:
    model_type = "tree"
elif selected_model in ["Logistic", "Ridge","LDA"]:
    model_type = "linear"
else:
    model_type = "kernel"  # Generic fallback

label_name=[]
if selected_dataset == "BIO02":
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO02_EXP06":
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO03" or selected_dataset == "BIO03_EXP07_D8" or selected_dataset == "BIO03_EXP07_D3" or selected_dataset == "BIO03_EXP07_D8_D3"\
        or selected_dataset == "BIO03_EXP09_D3"or selected_dataset == "BIO03_EXP09_D5":
    label_name = ["Arrested", "Developped"]
elif selected_dataset == "EXP06_07" :
    label_name = ["Immature", "Mature"]
elif selected_dataset == "BIO03_EXP08_H" or selected_dataset == "BIO03_EXP09_D5_EB_HT":
    label_name = ["Not hatched", "Hatched"]
elif selected_dataset == "BIO03_EXP09_D5_HA" or selected_dataset == "BIO03_EXP09_D5_HAT"or selected_dataset == "BIO03_EXP08_ORTHO":
    label_name = ["Not EXPBL/HA", "EXPBL/HA"]
elif selected_dataset == "BIO03_EXP08_FE"or selected_dataset == "BIO03_EXP08_ORTHO":
    label_name = ["Not Implantable", "Implantable"]
elif selected_dataset == "ML_test_cla":
    label_name = ["Class0", "Class1"]
else:
    raise ValueError("Invalid dataset name")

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
            "n_components": hp.choice("n_components", [2, 3, 4, 5, 10]),  # Allow multiple components
            "covariance_type": hp.choice("covariance_type", ["full", "tied", "diag", "spherical"]),
            "max_iter": hp.choice("max_iter", [200, 500, 1000,2000])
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
    "Lightgbm": {
        "hyperopt_space": {
            "n_estimators": hp.choice("n_estimators", [50, 100, 200]),
            "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
            "max_depth": hp.choice("max_depth", [-1, 3, 5, 7]),
            "num_leaves": hp.choice("num_leaves", [15, 25, 51]),
            "threshold": hp.uniform("threshold", 0.1, 0.9)
        }
    },
    "CatBoost": {
        "hyperopt_space": {
            "iterations": hp.choice("iterations", [50, 100, 200]),
            "learning_rate": hp.uniform("learning_rate", 0.01, 0.3),
            "depth": hp.choice("depth", [3, 4, 5, 7,10]),
            "l2_leaf_reg": hp.uniform("l2_leaf_reg", 1, 10),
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
if split_cv_param.get("split_type") is not None:
    X_train_val, X_test, y_train_val, y_test_true = get_train_test_splits(X_original, y_original, split_cv_param)
else:
    X_train_val = X_original; y_train_val = y_original
nb_train_val_datapoints = np.shape(X_train_val)[0]


# %% FEATURE ENGINEERING

if feature_eng_param.get("do_feat_ENG") is not False:
    if feature_eng_param["gp"].get("do_GP") is True:
        X_eng,eng_feature_names =  gp_feature_engineering(X_original, X_train_val, y_train_val,feature_names, feature_eng_param)
        X_original = np.hstack([X_original, X_eng])
        feature_names = feature_names+eng_feature_names
    elif feature_eng_param["classic"].get("do_CLASSIC") is True:
        X_eng,eng_feature_names = classic_feature_engineering(X_original, feature_names, feature_eng_param)
        X_original = np.hstack([X_original, X_eng])
        feature_names = feature_names+eng_feature_names
    else:
        raise ValueError(f"Unsupported feature engineeering process, not existing yet")
if preprocessing_param["OPLS"]["do_OPLS"] is True:
    # redo the split, as this is a supervised method like a bit GP.
    X_train_val, X_test, y_train_val, y_test_true = get_train_test_splits(X_original, y_original, split_cv_param)
    _, _, _, preprocessing_param = preprocess_data(X_train_val, y_train_val, X_test=X_test, preprocessing_param=preprocessing_param,task=task)

# %% check feature-label relationship and how distinguishable classes are
corr,_ = computed_biserial_correlation(X_original,y_original,feature_names)
_,y_train_val,_,preprocessing_param= preprocess_data(X_train_val,y_train_val,X_test = X_test, preprocessing_param=preprocessing_param,task=task)
#print(np.std(x_original_pre, axis=0),np.std(X_original, axis=0),np.std(y_original),np.std(y_original_pre))
#computed_biserial_correlation(x_original_pre,y_original_pre,feature_names)

# create a name for these plots
save_name = generate_save_name(selected_dataset,task=task)
if preprocessing_param["OPLS"]["do_OPLS"] and preprocessing_param["OPLS"]["plot_OPLS"]:
    plot_OPLS(preprocessing_param,y_train_val,label_name=label_name ,title="OPLS-DA score plot", save_path="results/OPLS_dimension_reduction.png",save_plot=False)

# if we want to see the effect of the data transformation
if preprocessing_param["check_transform"] is True:
    x_trans, y_trans, _, _ = preprocess_data(X_original, y_original,preprocessing_param=preprocessing_param,task=task)
    plot_UMAP(x_trans, y_trans, label_name=label_name, seed=seed,save_path=f"results/UMAP_full_data_{save_name}.png",save_plot=save_plot)
    plot_PCA(x_trans, y_trans, label_name=label_name,save_path=f"results/PCA_first_two_PC_full_data_{save_name}.png", save_plot=save_plot)
    plot_TSNE(x_trans, y_trans, label_name=label_name, seed=seed, save_path=f"results/t-sne_full_data_{save_name}.png", save_plot=save_plot)
# then plot the train only figures
    X_train_val, X_test, y_train_val, y_test_true = get_train_test_splits(X_original, y_original, split_cv_param)
    x_trans_train_val, y_trans_train_val, X_trans_test, _ = preprocess_data(X_train_val, y_train_val,preprocessing_param=preprocessing_param, X_test=X_test,task = task)
    X_con = np.concatenate((x_trans_train_val, X_trans_test))
    Y_con = np.concatenate((y_trans_train_val,y_test_true))
    #plot_UMAP(x_trans_train_val, y_trans_train_val, label_name=label_name, seed=seed,save_path=f"results/UMAP_train_val_data_{save_name}.png",save_plot=save_plot)
    # check the difference between train PCA and then test modified to PC. This plot illustrate how the test set actually right in the middle of the prediction, and thus fails to work
    #plot_PCA(x_trans_train_val, y_trans_train_val, label_name=label_name,save_path=f"results/PCA_first_two_PC_trans_train_val_data_{save_name}.png", save_plot=False)
    #plot_PCA(X_con, Y_con, label_name=label_name,save_path=f"results/PCA_first_two_PC_trans_train_val_data_{save_name}.png", save_plot=False)
    #plot_TSNE(x_trans_train_val, y_trans_train_val, label_name=label_name, seed=seed, save_path=f"results/t-sne_train_val_data_{save_name}.png", save_plot=save_plot)
else:
    plot_UMAP(X_original,y_original,label_name=label_name,seed=seed,save_path=f"results/UMAP_data_{save_name}.png", save_plot=save_plot)
    plot_PCA(X_original,y_original,label_name=label_name,save_path=f"results/PCA_first_two_PC_full_data_{save_name}.png", save_plot=save_plot)
    plot_TSNE(X_original,y_original,label_name=label_name,seed=seed,save_path=f"results/t-sne_data_{save_name}.png", save_plot=save_plot)
#KEEP ONLY N FEATURES, order them first
#X_original = X_original[:, sorted_idx];feature_names = [feature_names[i] for i in sorted_idx]
# then keep only the first nb_feat_max
#X_original = X_original[:,:nb_feat_max];feature_names = feature_names[:nb_feat_max]

# now that you have less feature, check the autocorrelation matrix
#plot_feature_autocorr_matrix(X_original, feature_names=feature_names,save_path=f"results/Autocorr_matrix_data_{save_name}.png", save_plot=save_plot)

# %%
# Now that we have the full original dataset with potential data augmentation, we have to redo the CV design
if split_cv_param.get("split_type") is not None:
    X_train_val, X_test, y_train_val, y_test_true = get_train_test_splits(X_original, y_original, split_cv_param)
    # as OPLS results cannot be applied back to the original version due to the split, we have to fuse it back after final split of test set.
    if feature_eng_param["do_feat_ENG"] and preprocessing_param["OPLS"]["do_OPLS"]:
        # if you applied smote, t is longer, as it has a score also for synthetic, we want to keep only the true values.
        if preprocessing_param["SMOTE"]["do_SMOTE"]:
            X_train_val = np.hstack([X_train_val, preprocessing_param["OPLS"]["t"][:nb_train_val_datapoints].reshape(-1, 1)])
        #else:
            #X_train_val = np.hstack([X_train_val, preprocessing_param["OPLS"]["t"].reshape(-1, 1)])
        X_test = np.hstack([X_test, preprocessing_param["OPLS"]["t_test"].reshape(-1, 1)])
        feature_names.append('t')
else:
    X_train_val = X_original; y_train_val = y_original

# add y in case you do strat cv split.
splits = get_cv_splits(X=X_train_val,y=y_train_val, cv_param=split_cv_param,task=task)


# %% RUN HYPEROPT
trials = Trials()
best_params = fmin(fn=partial(hyperopt_train, X=X_train_val, y=y_train_val,splits=splits,task=task,selected_model=selected_model,
                              preprocessing_param=preprocessing_param, selected_optim_param = selected_optim_param,
                              feat_select_param=feat_select_param, feature_eng_param=feature_eng_param), space=models[selected_model]["hyperopt_space"],
                              algo=tpe.suggest, max_evals=max_evals,trials=trials,rstate=np.random.default_rng(seed))
# Extract best kernel as best_params has indexes for hp.choice lists
best_params=space_eval(models[selected_model], best_params)["hyperopt_space"]
print("Best Hyperparameters:", best_params)
# this line is to remove/add if you remove threshold from hyperparam selection
#best_params["threshold"] = 0.3

# %% MODEL TRAINING WITH CV
y_train_val_true, y_train_val_pred, y_train_val_binary = perform_cv(X_train_val, y_train_val, selected_model, best_params, preprocessing_param, split_cv_param,task=task,feat_select_param=feat_select_param)


# %% PLOT MODEL CV RESULT
threshold = best_params.get("threshold", 0.5)
# Compute final confusion matrix using all predictions
final_conf_matrix = confusion_matrix(y_train_val_true, y_train_val_binary, labels=[0, 1])

# Compute final performance metrics
metrics = compute_and_print_classification_metrics(y_train_val_true, y_train_val_pred, threshold,print_boostrap=True,seed=seed)

### DISPLAY Model Performance
save_name = generate_save_name(selected_dataset, selected_model, best_params,task=task)


# Display and save Final Confusion Matrix
plot_confusion_matrix(final_conf_matrix, labels=label_name, title=f" Confusion Matrix On Train+Validation Set Using {selected_model}",
                             save_path=f"results/confusion_matrix_{save_name}.png",save_plot=save_plot)

if preprocessing_param["PCA"]["do_PCA"] == True:
    # Plot the feature loadings on the PC
    plot_pca_feature_matrix(X_train_val, n_components=preprocessing_param["PCA"]["nb_PC"], feature_names=feature_names,
                            title=f" PC Loadings Heatmap On Train+Validation Set Using {selected_model}",
                            save_path=f"results/PC_loadings_heatmap{save_name}.png", save_plot=save_plot)
    #feature_names = [f"PC{i}" for i in range(1, preprocessing_param["PCA"]["nb_PC"] + 1)]


# display how every point was plotted as the test set,
#plot_classification_results(X_train_val, y_train_val_true, y_train_val_binary,preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot=[0,1],title=f"Prediction Distribution On Train Validation Set Using ({selected_model})",
#                             save_path=f"results/prediction_distribution_train_val_set{save_name}.png",save_plot=save_plot,legend_labels=label_name)




# Plot and save Final ROC Curve
plot_final_roc_curve(y_train_val_true, y_train_val_pred, title=f" ROC Curve On Train+Validation Set Using {selected_model}",
                            save_path=f"results/roc_curve_{save_name}.png",save_plot=save_plot)
# %% FEATURE SELECTION
X_train_val, selected_idx,feature_names, _ = feature_selection_method(X_train_val,y_train_val,feat_select_param,feature_names=feature_names)
X_test = X_test[:,selected_idx]
if preprocessing_param["PCA"]["do_PCA"] == True:
    feature_names = [f"PC{i}" for i in range(1, preprocessing_param["PCA"]["nb_PC"] + 1)]
# %% DISPLAY AND COMPUTE SHAP PLOTS

# retrain the model on the whole dataset for SHAP
# use only standardise and PCA
#preprocessing_param["SMOTE"]["do_SMOTE"] = True

if split_cv_param.get("split_type") is not None:
    X_train, y_train, X_test_prepro,_ = preprocess_data(X_train_val,y_train_val,preprocessing_param,X_test=X_test,task=task)
    # Train and predict using the selected model
    model = train_model(selected_model, X_train, y_train, task="classification", model_params=best_params)
    y_test_pred = make_prediction(model, X_test_prepro, task="classification")
else:
    X_train, y_train, _ ,_= preprocess_data(X_train_val, y_train_val, preprocessing_param,task=task)
    # Train and predict using the selected model
    model = train_model(selected_model, X_train, y_train, task="classification", model_params=best_params)

# Run SHAP on the final trained model
if selected_model != "Lightgbm":
    if preprocessing_param["SMOTE"]["do_SMOTE"] == True:
        preprocessing_param["SMOTE"]["do_SMOTE"] = False
        X_train_real, _, _, _ = preprocess_data(X_train_val, y_train_val, preprocessing_param,task=task)
        feature_ranking = plot_shap_summary(model, X_train_real, feat_names=feature_names, model_type=model_type,
                                            save_path=f"results/shap_summary_{save_name}.png", save_plot=save_plot)
       # _ = plot_shap_bar(model, X_train_real, feat_names=feature_names, model_type=model_type,
       #                   save_path=f"results/shap_bar_{save_name}.png", save_plot=save_plot)
    else:
        feature_ranking = plot_shap_summary(model, X_train, feat_names =feature_names,model_type=model_type, save_path=f"results/shap_summary_{save_name}.png",save_plot=save_plot)
        #_= plot_shap_bar(model, X_train, feat_names =feature_names, model_type=model_type, save_path=f"results/shap_bar_{save_name}.png")
#plot_shap_dependence(model, X_train, feature_idx=0, model_type=model_type, save_path=f"results/shap_dependence_{save_name}.png",save_plot=save_plot)
# warning, this plot prevents others to open for an unkown reason, so make it the last one
#plot_shap_decision_for_binary(model, X_train, model_type=model_type, feat_names=feature_names, save_path=f"results/shap_decision_all_{save_name}.png",save_plot=save_plot)

# display the classification but on the two most important features according to SHAP
    top_features = [feature_ranking[i][0] for i in range(2)]
    top_feature_indices = [feature_names.index(feat) for feat in top_features]
    # use the data version without preprocessing, as the plot computes it too
    plot_classification_results(X_train_val, y_train_val_true, y_train_val_binary,preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot = top_feature_indices,title=f"Prediction Distribution On Train+Validation Set Using {selected_model}",
                             save_path=f"results/prediction_distribution_top_features_train_val_set_{save_name}.png",save_plot=save_plot,legend_labels=label_name)
else:
    top_features,top_feature_indices = plot_lightgbm_feature_importance(model, feature_names,title="LightGBM Feature Importance",save_path="results/pseudo_shap_feat_importance.png",
                                     top_n=nb_feat_max,save_plot=save_plot,importance_type="gain")


# %% COMPUTE FINAL TEST RESULTS
if split_cv_param.get("split_type") is not None:
    compute_and_print_classification_metrics(y_test_true, y_test_pred,threshold,print_boostrap=True,seed=seed)

    # Convert predictions to binary based on threshold
    y_test_pred_binary = [1 if pred >= threshold else 0 for pred in y_test_pred]

    plot_classification_results(X_test, y_test_true, y_test_pred_binary,preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot = top_feature_indices,title=f"Prediction Distribution On Test Set Using {selected_model}",
                             save_path=f"results/prediction_distribution_top_features_test_set_{save_name}.png",save_plot=save_plot,legend_labels=label_name)
    # Compute final confusion matrix using all predictions
    test_conf_matrix = confusion_matrix(y_test_true, y_test_pred_binary, labels=[0, 1])

    # Display and save Test Confusion Matrix
    plot_confusion_matrix(test_conf_matrix, labels=label_name, title=f" Confusion Matrix On Test Set Using {selected_model}",
                          save_path=f"results/confusion_matrix_test_{save_name}.png", save_plot=save_plot)
    # Plot and save Final ROC Curve
    plot_final_roc_curve(y_test_true, y_test_pred, title=f" ROC Curve On Test Set Using {selected_model}",
                         save_path=f"results/roc_curve_test_{save_name}.png", save_plot=save_plot)
# %% SAVE CODE SNAPSHOT
# ---- Save snapshot of this script ----
if save_plot:
    snapshot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ML_script_snapshot"))
    os.makedirs(snapshot_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M")
    snapshot_name = f"{selected_dataset}_{selected_model}_{selected_optim_param}_{timestamp}.py"
    snapshot_path = os.path.join(snapshot_dir, snapshot_name)
    shutil.copy(__file__, snapshot_path)
    print(f"Script saved to: {snapshot_path}")
# %% TIME BEFORE PLOT CLOSE
# Keep plots open for a time in seconds
plt.pause(180)
