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
#from feature_selection import *

# Prevent Joblib multiprocessing issues, it depends on your computer, and only important for large datasets or heavy computation
# note that hyperopt isn't multiprocessing so far
#os.environ["LOKY_MAX_CPU_COUNT"] = "32"  # Limits Joblib
os.environ["OMP_NUM_THREADS"] = "24"  # Limits OpenMP (XGBoost, numpy, etc.)
#os.environ["MKL_NUM_THREADS"] = "32"  # Limits MKL (Scikit-learn)
#os.environ["OPENBLAS_NUM_THREADS"] = "32"  # Limits OpenBLAS (numpy)

# %% SETUP PARAMETERS AND DATA
# Load dataset
selected_dataset = "BIO03_EXP09_D5_EB_HT"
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
seed = 0  # Reproducibility
save_plot = False
max_evals = 20 # number of evaluation round in hyperopt
task = "classification" # define if you want a classification or regression
mlflow_active = False  # Set to False to disable MLflow logging
nb_feat_max = 15
nb_PC = nb_feat_max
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
        "do_OPLS": False, # Warning, needs standardization to work properly, as it is sensitive to noise
        "n_components": 1,
        "plot_OPLS": True},  # total T0 to remove, default 5 (cuts some feature variance by half already)
    "check_transform": True,
    "SEED" : seed
}

# CV params
outer_cv_param = {
    "cv_type": "STRAT",
    "n_folds": 5,
    "shuffle": True,
    "seed": seed}
inner_cv_param = {
    "cv_type": "STRAT",
    "n_folds": 4,
    "shuffle": True,
    "seed": seed}

# feature selection
feat_select_param = {
    "method": "REL", # can be MI (mutual info), REL (reliefF), SURF, MSURF (multisurf), MRMR
    "nb_feat": nb_feat_max,
    "verbose": False,
    "seed": seed
}
# creating new features from existing data
feature_eng_param = {
    "do_feat_ENG":False,  # clearer name than do_feature_eng
    "nb_feat_to_keep": 100,# how many engineered features to keep globally
    "method": "classic", # can be classic, gp, or none
    "gp": {
        "function_set": ['add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv'], # can be 'add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv','sin', 'cos', 'tan', 'max', 'min'
        "generations": 20,
        "population_size": 10000,
        "parsimony_coefficient":0.01, #penalize too large feature name with too many effects. bigger is more restrictive
        "metric": "pearson",
        "hall_of_fame": 100,
        "SEED": seed,
    },
    "classic": {
        "function_set": ['sqrt', 'log','exp','square','cube', 'abs', 'inv','inv_square'],# can be 'sqrt', 'log','exp','square','cube', 'abs', 'inv','inv_square'
        "function_set_pairs": []# can be 'mul','ratio','sum','diff'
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
elif selected_dataset == "BIO03_EXP08_H"or selected_dataset == "BIO03_EXP09_D5_EB_HT":
    label_name = ["Not hatched", "Hatched"]
elif selected_dataset == "BIO03_EXP09_D5_HA" or selected_dataset == "BIO03_EXP09_D5_HAT" or selected_dataset == "BIO03_EXP09_D5_DAT":
    label_name = ["Not EXPBL/HA", "EXPBL/HA"]
elif selected_dataset == "BIO03_EXP09_D3_EB_H_D5L":
    label_name = ["EXP Blastocyst", "Hatched"]
elif selected_dataset == "ML_test_cla":
    label_name = ["Class0", "Class1"]

# %% Perform feature selection

corr,sorted_idx = computed_biserial_correlation(X_original,y_original,feature_names)
# %% HYPEROPT SEARCH SPACE
# (fourni par ML_models.get_hyperopt_space pour le modèle choisi)
space = get_hyperopt_space(selected_model, task=task)

# %% OUTER SPLITS
outer_splits = get_cv_splits(X_original, y=y_original, cv_param=outer_cv_param, task=task)

# Stockage des résultats OUTER (agrégation finale)
all_outer_true = []
all_outer_pred = []
all_outer_pred_binarized = []
all_best_params = []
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
        preprocessing_param=preprocessing_param,feat_select_param=feat_select_param,feature_eng_param=feature_eng_param,selected_optim_param=selected_optim_param,max_evals=max_evals,trials=trials,seed=seed)
    outer_trials.append(trials)
    all_best_params.append(best_params)
    # Récup du seuil (si inclus dans l’espace), sinon fallback à 0.5
    threshold = best_params.get("threshold", 0.5)

    # -- (Option demandé) Rejouer la CV interne avec les best_params pour stats/plots "inner"
    y_true_inner, y_pred_inner, y_pred_bin_inner = perform_cv(X_train_outer, y_train_outer,selected_model=selected_model,best_params=best_params,
        preprocessing_param=preprocessing_param,cv_param=inner_cv_param,feat_select_param=feat_select_param,task=task
                                                              )
    # Affiche/stocke des stats "inner" si tu veux (ici on reste concis)
    # don't want boostrap computation every single time.
    metric_dict,_ = compute_and_print_classification_metrics(all_y_true=y_true_inner,all_y_pred=y_pred_inner,threshold=threshold,print_boostrap=False,seed=seed)

    for key, value in metric_dict.items():
        inner_metrics[key].append(value)

    if feature_eng_param["do_feat_ENG"]:
        X_train_outer, X_test_outer, _ = feature_engineering_method(X_train=X_train_outer, y_train=y_train_outer, X_valid=X_test_outer,
                                                         feature_eng_param=feature_eng_param, feature_names=None)
    if feat_select_param["method"] is not None:
        X_train_outer, selected_idx, _, _ = feature_selection_method(X=X_train_outer, y=y_train_outer,feat_select_param=feat_select_param,feature_names=None)
        X_test_outer = X_test_outer[:, selected_idx]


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

plot_metrics_boxplot(outer_metrics, save_path=f"results/ncv_outer_fold_metrics_{save_name}.png",save_plot=save_plot)

mean_auc = plot_mean_roc_curve(list_y_true=all_outer_true,list_y_pred=all_outer_pred,save_path=f"results/roc_curve_test_{save_name}.png",save_plot=save_plot)
plot_outer_fold_predictions(X=X_original,y=y_original,outer_splits=outer_splits,outer_true_labels=all_outer_true,outer_predictions=all_outer_pred,
    preprocessing_param=preprocessing_param,feature_names=feature_names,feat_to_plot=[0, 1],title=f"Prediction Distribution Nested CV Using ({selected_model})",
    save_path=f"results/ncv_outer_fold_prediction_distribution_{save_name}.png",save_plot=save_plot,legend_labels=label_name)

plot_calibration_curve(y_true=all_outer_true_conc,y_pred_proba=all_outer_pred_conc,n_bins=5,title=f"Calibration Curve Nested CV - {selected_model}",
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
best_param_fold_idx = int(np.argmax(outer_metrics["Balanced Accuracy"]))
best_params = all_best_params[best_param_fold_idx]

# retrain the model on the whole dataset for SHAP
if feature_eng_param["do_feat_ENG"]:
    X_original, _, feature_names = feature_engineering_method(X_train=X_original, y_train=y_original,
                                                                X_valid=None, # we have no x_valid here, so give x_original and ignore result
                                                                feature_eng_param=feature_eng_param, feature_names=feature_names)


if feat_select_param["method"] is not None:
    X_original, _, feature_names, _ = feature_selection_method(X=X_original, y=y_original,
                                                                 feat_select_param=feat_select_param,
                                                                 feature_names=feature_names)


if preprocessing_param["SMOTE"]["do_SMOTE"]:
    preprocessing_param["SMOTE"]["do_SMOTE"] = False
if preprocessing_param["PCA"]["do_PCA"]:
    # Plot the feature loadings on the PC
    plot_pca_feature_matrix(X_original, n_components=preprocessing_param["PCA"]["nb_PC"], feature_names=feature_names,
                            title=f" PC Loadings Heatmap On Nested CV Using {selected_model}", save_path=f"results/PC_loadings_heatmap_NCV_{save_name}.png", save_plot=save_plot)
    feature_names = [f"PC{i}" for i in range(1, preprocessing_param["PCA"]["nb_PC"] + 1)]

X_final, y_final, X_test_prepro,_ = preprocess_data(X_original,y_original,preprocessing_param,task=task)


# Train and predict using the selected model
model = train_model(selected_model, X_final, y_final, task="classification", model_params=best_params)

# Run SHAP on the final trained model, but skip SMOTE fake points
if preprocessing_param["SMOTE"]["do_SMOTE"]:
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
# %% SAVE CODE SNAPSHOT
# ---- Save snapshot of this script ----
if save_plot:
    snapshot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ML_script_snapshot"))
    os.makedirs(snapshot_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M")
    snapshot_name = f"NCV_{selected_dataset}_{selected_model}_{selected_optim_param}_{timestamp}.py"
    snapshot_path = os.path.join(snapshot_dir, snapshot_name)
    shutil.copy(__file__, snapshot_path)
    print(f"Script saved to: {snapshot_path}")
# %% TIME BEFORE PLOT CLOSE
# Keep plots open for a time in seconds
plt.pause(180)