"""
config.py

Stores global configurations, file paths, and hyperparameters.
"""
import os

# Define data path
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")) # finds the directory where we are, and appends the data folder to it
DATA_PATH = {
            "BIO03": os.path.join(DATA_DIR, "BIO03_clean_data.xlsx"),
            "BIO02": os.path.join(DATA_DIR, "BIO02_clean_data.xlsx"),
            "EXP06_07": os.path.join(DATA_DIR, "BIO02_EXP06_07_clean_data.xlsx"),
            "BIO03_EXP07_D8_D3": os.path.join(DATA_DIR, "BIO03_EXP07_D8_minus_D3_clean_data.xlsx"),
            "BIO03_EXP07_D3": os.path.join(DATA_DIR, "BIO03_EXP07_D3_clean_data.xlsx"),
            "BIO03_EXP07_D8": os.path.join(DATA_DIR, "BIO03_EXP07_D8_clean_data.xlsx"),
            "BIO03_EXP09_D3": os.path.join(DATA_DIR, "BIO03_EXP09_D3_clean_data.xlsx"),
            "BIO03_EXP09_D5": os.path.join(DATA_DIR, "BIO03_EXP09_D5_clean_data.xlsx"),
            "BIO03_EXP09_D5_HA": os.path.join(DATA_DIR, "BIO03_EXP09_D5_EXPBL_HA_clean_data.xlsx"), #dataset between arrested/EB or EXPBL/HA
            "BIO03_EXP09_D5_HAT": os.path.join(DATA_DIR, "BIO03_EXP09_D5_EXPL_BL_HA_trustable_data.xlsx"),# removed the too noisy features
            "BIO03_EXP09_D5_DAT": os.path.join(DATA_DIR, "BIO03_EXP09_D5_DEAD_ALIVE_trustable_data.xlsx"),# predict if dead or alive
            "BIO03_EXP09_D5_EB_HT": os.path.join(DATA_DIR,"BIO03_EXP09_D5_EB_H_clean_data.xlsx"),
            "BIO03_EXP09_D3_EB_H_D5L": os.path.join(DATA_DIR, "BIO03_EXP09_D3_EB_H_D5_label_clean_data.xlsx"),
            "BIO03_EXP08_FE": os.path.join(DATA_DIR, "BIO03_EXP08_FE_clean_data.xlsx"),
            "BIO03_EXP08_ORTHO": os.path.join(DATA_DIR, "BIO03_EXP08_IMPLANTABLE_ORTHO_BIOM_GS_clean_data.xlsx"),
            "BIO03_EXP08_H": os.path.join(DATA_DIR, "BIO03_EXP08_H_clean_data.xlsx"),
            "BIO03_EXP08_GS": os.path.join(DATA_DIR, "BIO03_EXP08_GS_clean_data.xlsx"),
            "ML_test_cla": os.path.join(DATA_DIR, "test_dataset_classification.xlsx"),
            "ML_test_reg": os.path.join(DATA_DIR, "test_dataset_regression.xlsx")
}

DEFAULT_PARAMS = {
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "gamma": 0,
        "reg_alpha": 0,
        "reg_lambda": 1,
        "min_child_weight": 1,
        "random_state":42
    },
    "CatBoost": {
        "iterations": 100,  # like n_estimators
        "learning_rate": 0.1,
        "depth": 5,
        "l2_leaf_reg": 3.0,
        "verbose": 0,
        "random_state": 42
    },
    "Lightgbm": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": -1, # no depth limit
        "random_state": 42
    },
    "AdaBoost": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "tree_depth": 2
    },
    "RandomForest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "bootstrap": True,
        "n_jobs": -1,
    },
    "ExtraTrees": {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "bootstrap": True,
        "n_jobs": -1,
    },
    "SVM": {
        "C": 1.0,
        "kernel": "linear",
        "gamma": "scale",
        "probability": True
    },
    "Ridge": {
        "alpha": 1.0
    },
    "ElasticNet": {
        "alpha": 0.1,
        "l1_ratio": 0.5,
        "max_iter": 5000,
        "selection": "cyclic",  # or 'random'
        "fit_intercept": True
    },
    "Huber":{
        "epsilon": 1.5,
        "alpha": 1e-4,
        "max_iter": 1000,
        "fit_intercept": True,
    },
    "Logistic": {
        "C": 1.0
    },
    "LinearRegression": {},  # No hyperparameters needed
    "KNN": {
        "n_neighbors": 4
    },
    "Dummy": {
        "strategy": "most_frequent"
    },
    "GMM": {
        "n_components": 2,
        "covariance_type": "full",
        "max_iter": 200
    },
    "NB": {
        "var_smoothing": 0.05
    },
    "QDA": {
        "reg_param": 0.1
    },
    "LDA": {}  # No hyperparameters needed
}
