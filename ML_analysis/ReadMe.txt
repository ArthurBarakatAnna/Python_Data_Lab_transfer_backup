# Signal-Based ML Pipeline

This project implements a modular, reproducible machine learning pipeline for classification tasks on signal-based datasets (e.g., from NMR, biosignals, etc.). It supports preprocessing, feature engineering, hyperparameter optimization, evaluation, and explainability using SHAP.

## 🔧 Features

* Modular pipeline with pluggable models
* Preprocessing: Standardization, PCA, SMOTE
* Feature Engineering:

  - Classic math transforms (e.g., log, ratio, sqrt)
  - Symbolic regression (GP) via `gplearn`
* Cross-validation support: LOO, KFold, Stratified
* Hyperparameter optimization with `hyperopt`
* Metrics: AUC, F1, Balanced Accuracy, MCC, Precision, sensitivity/recall, NPV.
* Model explainability with SHAP plots
* Reproducibility (seeding, configs)
* Clean, readable and extendable code structure

## 📁 Project Structure

```
.
├── Main_hyperopt.py             # Main execution file
├── ML_models.py                 # Model definitions
├── model_pipeline.py           # Training / CV logic
├── my_metrics.py               # Custom metric logic
├── preprocessing.py            # Data transformations
├── feature_engineering.py      # Feature creation (classic + GP)
├── feature_distinctiveness_analysis.py  # Feature-label correlations
├── ML_tools.py                 # SHAP + hyperopt glue
├── utility.py                  # Helpers (e.g., filename gen, accuracy print)
├── graphs.py                   # PCA, ROC, SHAP, UMAP visualizations
├── config.py                   # Default model configs
├── data_loader.py              # Load data from Excel
├── results/                    # Auto-generated plots, logs, etc.
```

## 🚀 How to Run

```bash
python Main_hyperopt.py
```

Configure the following directly in `Main_hyperopt.py`:

* `selected_model` (e.g., "QDA", "XGBoost")
* `selected_dataset` (from `config.DATA_PATH`)
* `preprocessing_param`, `feature_eng_param`, `split_cv_param`

## 📈 Outputs

* Confusion matrix, ROC, PCA, UMAP, SHAP plots (in `results/` folder)
* Best hyperparameters (printed in console)
* Metrics: Accuracy, AUC, F1, MCC, etc.


## 📚 Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Includes:

* `scikit-learn`, `xgboost`, `imblearn`, `shap`, `gplearn`, `hyperopt`, `matplotlib`, `seaborn`, `umap-learn`, etc.

---

**Author:** Data Scientist / ML Engineer Arthur Barakat

---
