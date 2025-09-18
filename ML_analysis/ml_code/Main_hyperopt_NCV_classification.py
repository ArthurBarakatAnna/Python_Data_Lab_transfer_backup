# %% IMPORT DEPENDENCIES
import warnings

warnings.filterwarnings("ignore")

import config
import data_loader
from my_metrics import *
from ML_tools import *
from ML_models import *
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
from hyperopt import fmin, tpe, space_eval, Trials
from graphs import *
from collections import defaultdict
# Prevent Joblib multiprocessing issues, it depends on your computer, and only important for large datasets or heavy computation
# note that hyperopt isn't multiprocessing so far
#os.environ["LOKY_MAX_CPU_COUNT"] = "32"  # Limits Joblib
os.environ["OMP_NUM_THREADS"] = "24"  # Limits OpenMP (XGBoost, numpy, etc.)
#os.environ["MKL_NUM_THREADS"] = "32"  # Limits MKL (Scikit-learn)
#os.environ["OPENBLAS_NUM_THREADS"] = "32"  # Limits OpenBLAS (numpy)

# %% SETUP PARAMETERS AND DATA
# Load dataset
selected_dataset = "BIO03_EXP09_D5_HAT"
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
nb_PC = 10
nb_feat_max = 15
# Ensure nb_PC doesn't exceed the number of features in X_original
nb_PC = min(nb_PC, X_original.shape[1])
nb_datapoints = X_original.shape[0]

preprocessing_param = {
    "SMOTE": {"do_SMOTE" : True,
              "smote_k_neighbors":4}, # warning, if we apply SMOTE, SHAP will not see the same data and can differ from original results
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

# CV params
outer_cv_param = {
    "cv_type": "STRAT",
    "n_folds": 2,
    "shuffle": True,
    "seed": seed}
inner_cv_param = {
    "cv_type": "STRAT",
    "n_folds": 4,
    "shuffle": True,
    "seed": seed}

# creating new features from existing data
feature_eng_param = {
    "do_feat_ENG": False,  # clearer name than do_feature_eng
    "nb_feat_to_keep": 100,  # how many engineered features to keep globally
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
elif selected_dataset == "BIO03_EXP08_FE":
    label_name = ["Early Blasto", "Fully Exp Blasto"]
elif selected_dataset == "BIO03_EXP08_H":
    label_name = ["Not hatched", "Hatched"]
elif selected_dataset == "BIO03_EXP09_D5_HA" or selected_dataset == "BIO03_EXP09_D5_HAT":
    label_name = ["Not EXPBL/HA", "EXPBL/HA"]
elif selected_dataset == "ML_test_cla":
    label_name = ["Class0", "Class1"]

# %% check feature-label relationship and how distinguishable classes are
corr,sorted_idx = computed_biserial_correlation(X_original,y_original,feature_names)

#KEEP ONLY N FEATURES, order them first
X_original = X_original[:, sorted_idx];feature_names = [feature_names[i] for i in sorted_idx]
# then keep only the first nb_feat_max
X_original = X_original[:,:nb_feat_max];feature_names = feature_names[:nb_feat_max]

# %% HYPEROPT SEARCH SPACE
# (fourni par ML_models.get_hyperopt_space pour le modèle choisi)
space = get_hyperopt_space(selected_model, task=task)

# %% OUTER SPLITS
outer_splits = get_cv_splits(X_original, y=y_original, cv_param=outer_cv_param, task=task)

# Stockage des résultats OUTER (agrégation finale)
all_outer_true = []
all_outer_pred = []
all_outer_pred_binarized = []
inner_metrics = defaultdict(list)
outer_metrics = defaultdict(list)
outer_thresholds = []  # pour agréger un seuil global simple (ex: médiane)

# Optionnel : suivre ce que fait Hyperopt dans chaque fold
outer_trials = []

# %% NESTED CV LOOP
fold_id = 0
for train_idx, test_idx in outer_splits:
    fold_id += 1
    print(f"\n=== OUTER FOLD {fold_id} / {len(outer_splits)} ===")

    X_train_outer, X_test_outer = X_original[train_idx], X_original[test_idx]
    y_train_outer, y_test_outer = y_original[train_idx], y_original[test_idx]

    # -- INNER SPLITS (uniquement sur le train outer)
    inner_splits = get_cv_splits(X_train_outer, y=y_train_outer, cv_param=inner_cv_param, task=task)

    # -- HYPEROPT sur les inner splits (préprocessing refitté dans hyperopt_train)
    trials = Trials()
    best_params = run_hyperopt_on_inner(X_train_outer, y_train_outer,inner_splits=inner_splits,space=space,task=task,selected_model=selected_model,
        preprocessing_param=preprocessing_param,selected_optim_param=selected_optim_param,max_evals=max_evals,trials=trials,seed=seed)
    outer_trials.append(trials)

    # Récup du seuil (si inclus dans l’espace), sinon fallback à 0.5
    threshold = best_params.get("threshold", 0.5)

    # -- (Option demandé) Rejouer la CV interne avec les best_params pour stats/plots "inner"
    y_true_inner, y_pred_inner, y_pred_bin_inner = perform_cv(X_train_outer, y_train_outer,selected_model=selected_model,best_params=best_params,
        preprocessing_param=preprocessing_param,cv_param=inner_cv_param,task=task
                                                              )
    # Affiche/stocke des stats "inner" si tu veux (ici on reste concis)
    # don't want boostrap computation every single time.
    metric_dict,_ = compute_and_print_classification_metrics(all_y_true=y_true_inner,all_y_pred=y_pred_inner,threshold=threshold,print_boostrap=False,seed=seed)

    for key, value in metric_dict.items():
        inner_metrics[key].append(value)

    # -- REFIT sur tout le train outer avec best_params
    Xtr_fit, ytr_fit, Xte_fit, _ = preprocess_data(
        X_train_outer, y_train_outer,
        preprocessing_param=preprocessing_param,
        X_test=X_test_outer,
        task=task
    )
    model = train_model(
        selected_model,
        Xtr_fit,
        ytr_fit,
        task=task,
        model_params=best_params,
        threshold=threshold
    )

    # -- PRED sur le test outer
    y_pred_outer = make_prediction(model, Xte_fit, task=task).ravel()

    # compute outer fold metrics
    metric_dict,_ = compute_and_print_classification_metrics(all_y_true=y_test_outer,all_y_pred=y_pred_outer,threshold=threshold,print_boostrap=False,seed=seed)

    for key, value in metric_dict.items():
        outer_metrics[key].append(value)


    # -- Stockage agrégé
    all_outer_true.append(y_test_outer)
    all_outer_pred.append(y_pred_outer)
    outer_thresholds.append(threshold)

# %% AGRÉGATION & MÉTRIQUES FINALES (OFFICIELLES)

for preds_fold, threshold in zip(all_outer_pred, outer_thresholds):
    binarized = (preds_fold > threshold).astype(int)
    all_outer_pred_binarized.append(binarized)  # On empile les blocs

# Fusion propre à la fin
all_outer_true_conc = np.concatenate(all_outer_true)
all_outer_pred_conc = np.concatenate(all_outer_pred)
all_outer_pred_binarized_conc = np.concatenate(all_outer_pred_binarized)
# %% PLOT figures
save_name = generate_save_name(selected_dataset,task=task)

plot_metrics_boxplot(outer_metrics, save_path=f"results/ncv_outer_fold_prediction_distribution_{save_name}.png",save_plot=save_plot)

mean_auc = plot_mean_roc_curve(list_y_true=all_outer_true,list_y_pred=all_outer_pred,save_path=f"results/roc_curve_test_{save_name}.png",save_plot=save_plot)
plot_outer_fold_predictions(X=X_original,y=y_original,outer_splits=outer_splits,outer_true_labels=all_outer_true,outer_predictions=all_outer_pred,
    preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot=[0, 1],title=f"Prediction Distribution Nested CV Using ({selected_model})",
    save_path=f"results/ncv_outer_fold_prediction_distribution_{save_name}.png",save_plot=save_plot,legend_labels=label_name)

plot_calibration_curve(y_true=all_outer_true_conc,y_pred_proba=all_outer_pred_conc,n_bins=10,title=f"Calibration Curve Nested CV - {selected_model}",
                       save_path=f"results/calibration_curve_{save_name}.png",save_plot=save_plot,legend_label=selected_model)

cm = confusion_matrix(all_outer_true_conc, all_outer_pred_binarized_conc)
plot_confusion_matrix(conf_matrix=cm,labels=label_name,title=f" Confusion Matrix Nested CV Using {selected_model}",
    save_path=f"results/confusion_matrix_NCV_{save_name}.png",save_plot=save_plot,normalize=True)


# Seuil global simple = médiane des seuils inner (tu peux changer la règle si besoin)
global_threshold = float(np.median(outer_thresholds)) if len(outer_thresholds) > 0 else 0.5

print("\n=== Résumé final (Outer Aggregation) ===")
outer_metrics, outer_metrics_ci = compute_and_print_classification_metrics(all_y_true=all_outer_true_conc,all_y_pred=all_outer_pred_conc,
        all_y_pred_binary=all_outer_pred_binarized_conc,threshold=global_threshold,print_boostrap=True,seed=seed)

print("\n=== Résumé final (Inner folds) ===")
for key,value in inner_metrics.items():
    values_str = ", ".join([f"{val:.2f}" for val in value])
    mean_v = np.mean(value)
    std_v = np.std(value)
    print(f"{key}: [{values_str}]")
    print(f"{key} (moyenne ± std): {mean_v:.2f} ± {std_v:.2f}")
# %% TRAIN PRODUCTION MODEL AND COMPUTE SHAP PLOTS

# retrain the model on the whole dataset for SHAP
X_final, y_final, X_test_prepro,_ = preprocess_data(X_original,y_original,preprocessing_param,task=task)
# Train and predict using the selected model
model = train_model(selected_model, X_final, y_final, task="classification", model_params=best_params)

# Run SHAP on the final trained model, but skip SMOTE fake points
if preprocessing_param["SMOTE"]["do_SMOTE"] == True:
    preprocessing_param["SMOTE"]["do_SMOTE"] = False
X_final_no_smote, _, _, _ = preprocess_data(X_original, y_original, preprocessing_param,task=task)
feature_ranking = plot_shap_summary(model, X_final_no_smote, feat_names=feature_names, model_type=model_type,
                                    save_path=f"results/shap_summary_NCV_{save_name}.png", save_plot=save_plot)

# _ = plot_shap_bar(model, X_final_no_smote, feat_names=feature_names, model_type=model_type,save_path=f"results/shap_bar_NCV_{save_name}.png", save_plot=save_plot)
top_features = [feature_ranking[i][0] for i in range(2)]
top_feature_indices = [feature_names.index(feat) for feat in top_features]
plot_outer_fold_predictions(X=X_original,y=y_original,outer_splits=outer_splits,outer_true_labels=all_outer_true,outer_predictions=all_outer_pred,
    preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot=top_feature_indices,title=f"Prediction Distribution Nested CV Using ({selected_model})",
    save_path=f"results/ncv_outer_fold_prediction_distribution_top_feat_{save_name}.png",save_plot=save_plot,legend_labels=label_name)
# %% TIME BEFORE PLOT CLOSE
# Keep plots open for a time in seconds
plt.pause(180)






















"""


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
corr,sorted_idx = computed_biserial_correlation(X_original,y_original,feature_names)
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
X_original = X_original[:, sorted_idx];feature_names = [feature_names[i] for i in sorted_idx]
# then keep only the first nb_feat_max
X_original = X_original[:,:nb_feat_max];feature_names = feature_names[:nb_feat_max]

# now that you have less feature, check the autocorrelation matrix
plot_feature_autocorr_matrix(X_original, feature_names=feature_names,save_path=f"results/Autocorr_matrix_data_{save_name}.png", save_plot=save_plot)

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
                              preprocessing_param=preprocessing_param, selected_optim_param = selected_optim_param), space=models[selected_model]["hyperopt_space"],
                              algo=tpe.suggest, max_evals=max_evals,trials=trials,rstate=np.random.default_rng(seed))
# Extract best kernel as best_params has indexes for hp.choice lists
best_params=space_eval(models[selected_model], best_params)["hyperopt_space"]
print("Best Hyperparameters:", best_params)
# this line is to remove/add if you remove threshold from hyperparam selection
#best_params["threshold"] = 0.3
# %% MODEL TRAINING WITH CV
y_train_val_true, y_train_val_pred, y_train_val_binary = perform_cv(X_train_val, y_train_val, selected_model, best_params, preprocessing_param, split_cv_param,task=task)


# %% PLOT MODEL CV RESULT
threshold = best_params.get("threshold", 0.5)
# Compute final confusion matrix using all predictions
final_conf_matrix = confusion_matrix(y_train_val_true, y_train_val_binary, labels=[0, 1])

# Compute final performance metrics
metrics = compute_and_print_classification_metrics(y_train_val_true, y_train_val_pred, threshold,print_metrics=True,seed=seed)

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
    feature_names = [f"PC{i}" for i in range(1, preprocessing_param["PCA"]["nb_PC"] + 1)]

# display how every point was plotted as the test set,
plot_classification_results(X_train_val, y_train_val_true, y_train_val_binary,preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot=[0,1],title=f"Prediction Distribution On Train Validation Set Using ({selected_model})",
                             save_path=f"results/prediction_distribution_train_val_set{save_name}.png",save_plot=save_plot,legend_labels=label_name)




# Plot and save Final ROC Curve
plot_final_roc_curve(y_train_val_true, y_train_val_pred, title=f" ROC Curve On Train+Validation Set Using {selected_model}",
                            save_path=f"results/roc_curve_{save_name}.png",save_plot=save_plot)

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
    compute_and_print_classification_metrics(y_test_true, y_test_pred,threshold,print_metrics=True,seed=seed)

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
"""