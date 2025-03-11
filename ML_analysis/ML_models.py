"""
models.py

Contains different machine learning models used for data analysis.
Each function represents a separate model.

"""
import utility
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis, LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyClassifier
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB

# for the train set, to see if we overfit
from sklearn.metrics import accuracy_score



def train_and_predict_xgboost(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train an XGBoost model and predict using a custom threshold.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: Training labels
        X_test_pca: Test set (after PCA)
        model_params: Dictionary with XGBoost parameters

    Returns:
        model: Trained XGBoost model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """

    # Retrieve parameters with default values
    n_estimators = model_params.get("n_estimators", 100)  # Number of boosting rounds
    learning_rate = model_params.get("learning_rate", 0.1)  # Shrinkage factor
    max_depth = model_params.get("max_depth", 3)  # Tree depth
    gamma = model_params.get("gamma", 0)  # Minimum loss reduction to split
    reg_alpha = model_params.get("reg_alpha", 0)  # L1 regularization
    reg_lambda = model_params.get("reg_lambda", 1)  # L2 regularization
    min_child_weight = model_params.get("min_child_weight", 1)  # Minimum sum of instance weight needed in a child
    eval_metric = model_params.get("eval_metric", "logloss")  # Probability threshold for classification
    threshold = model_params.get("threshold", 0.5)  # Probability threshold for classification

    # Define the XGBoost model
    model = XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        gamma=gamma,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        min_child_weight=min_child_weight,
        use_label_encoder=False,
        eval_metric=eval_metric,
        random_state=42
    )

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict probabilities
    y_train_pred = model.predict_proba(X_train_pca)[:, 1]  # Probability of class 1
    y_test_pred = model.predict_proba(X_test_pca)[:, 1]

    # Apply threshold for binary classification
    if do_threshold:
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred

def train_and_predict_adaboost(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train an AdaBoost model and predict using a custom threshold.

    Args:
        X_train_pca: Training set (after PCA)
        y_train:  training labels
        X_test_pca: Test set (after PCA)
        model_params: Dictionary with AdaBoost parameters

    Returns:
        model: Trained AdaBoost model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    # Récupérer les paramètres avec des valeurs par défaut
    n_estimators = model_params.get("n_estimators", 100)  # Nombre d’arbres
    learning_rate = model_params.get("learning_rate", 0.05)  # Vitesse d’apprentissage
    max_depth = model_params.get("tree_depth", 2)  # Profondeur des arbres
    threshold = model_params.get("threshold", 0.7)  # ✅ Seuil de classification

    # Définition du modèle AdaBoost avec un arbre de décision faible
    base_estimator = DecisionTreeClassifier(max_depth=max_depth)
    model = AdaBoostClassifier(
        estimator=base_estimator,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=42
    )

    # Entraînement du modèle
    model.fit(X_train_pca, y_train)

    # Prédiction des probabilités (pour appliquer le seuil)
    y_train_pred = model.predict_proba(X_train_pca)[:, 1]  # Proba de "vivant"
    y_test_pred = model.predict_proba(X_test_pca)[:, 1]

    if do_threshold:
        # Appliquer le seuil ajusté
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred



def train_and_predict_gmm(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a Gaussian Mixture Model (GMM) and predict class labels.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: Training labels (0/1)
        X_test_pca: Test set (after PCA)
        model_params: Dictionary with GMM parameters

    Returns:
        model: Trained GMM model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    if model_params is None:
        model_params = {}

    # Retrieve hyperparameters
    n_components = int(model_params.get("n_components", 2))  # More flexibility
    covariance_type = model_params.get("covariance_type", "full")
    max_iter = int(model_params.get("max_iter", 200))

    # Fit a GMM model
    gmm = GaussianMixture(n_components=n_components, covariance_type=covariance_type, max_iter=max_iter,
                          random_state=42)
    gmm.fit(X_train_pca)

    # Predict probabilities
    train_probabilities = gmm.predict_proba(X_train_pca)
    test_probabilities = gmm.predict_proba(X_test_pca)

    # Map GMM clusters to actual class labels
    cluster_labels = np.argmax(train_probabilities, axis=1)

    # Find which cluster corresponds to class 1
    cluster_to_class = {}
    for cluster in np.unique(cluster_labels):
        # Assign class label based on majority vote
        cluster_class = np.argmax(np.bincount(y_train[cluster_labels == cluster]))
        cluster_to_class[cluster] = cluster_class

    # Convert GMM cluster predictions to class labels
    y_train_pred = np.vectorize(cluster_to_class.get)(cluster_labels)
    y_test_pred = np.vectorize(cluster_to_class.get)(np.argmax(test_probabilities, axis=1))

    # Print Training Accuracy
    train_accuracy = np.mean(y_train_pred == y_train)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return gmm, y_train_pred, y_test_pred




def train_and_predict_naive_bayes(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a Naïve Bayes (GaussianNB) model and make predictions.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: Training labels
        X_test_pca: Test set (after PCA)
        model_params: Dictionary with Naïve Bayes parameters

    Returns:
        model: Trained Naïve Bayes model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    # Retrieve parameters with default values
    var_smoothing = model_params.get("var_smoothing", 1e-9)  # Default for GaussianNB
    threshold = model_params.get("threshold", 0.5)  # Classification threshold

    # Define the Naïve Bayes model
    model = GaussianNB(var_smoothing=var_smoothing)

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict probabilities
    y_train_pred = model.predict_proba(X_train_pca)[:, 1]  # Probability of class 1
    y_test_pred = model.predict_proba(X_test_pca)[:, 1]

    # Apply threshold for binary classification
    if do_threshold:
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred


def train_and_predict_svm(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train an SVM model and predict using a custom threshold.

    Args:
        X_train_pca: Training set (after PCA)
        y_train:  training labels
        X_test_pca: Test set (after PCA)
        model_params: Dictionary with SVM parameters

    Returns:
        model: Trained SVM model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    # Retrieve parameters with default values
    C = model_params.get("C", 1.0)  # Regularization parameter
    kernel = model_params.get("kernel", "linear")  # Kernel type
    gamma = model_params.get("gamma", "scale")  # Kernel coefficient
    threshold = model_params.get("threshold", 0.5)  # ✅ Classification threshold

    # Define the SVM model
    model = SVC(C=C, kernel=kernel, gamma=gamma, probability=True, random_state=42)

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict probabilities (for thresholding)
    y_train_pred = model.predict_proba(X_train_pca)[:, 1]  # Probability of "alive"
    y_test_pred = model.predict_proba(X_test_pca)[:, 1]

    # Apply custom threshold
    if do_threshold:
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred



def train_and_predict_KNN(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a k nearest neighbors model and classify on the test set.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: training labels
        X_test_pca: Test set (after PCA)
        model_params: (Optional) Dictionary containing model parameters (number of nearest neighbors

    Returns:
        model: Trained model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set (rounded to 0 or 1 for classification)
    """
    nearest_neighbor = model_params.get("nearest_neighbor", 4)

    # Define Linear Regression Model
    model = KNeighborsClassifier(n_neighbors=nearest_neighbor)

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict raw probabilities (continuous values)
    y_train_pred = model.predict(X_train_pca).astype(int)
    y_test_pred = model.predict(X_test_pca).astype(int)


    # Print training set performance
    train_accuracy = accuracy_score(y_train, y_train_pred)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred

def train_and_predict_qda(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a Quadratic Discriminant Analysis (QDA) model and predict using a custom threshold.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: training labels
        X_test_pca: Test set (after PCA)
        model_params: (Optional) Dictionary containing model parameters like `reg_param` (regularization)

    Returns:
        model: Trained QDA model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    # Define QDA Model with optional regularization
    reg_param = model_params.get("reg_param", 0.1)
    threshold = model_params.get("threshold", 0.5)  # Custom threshold for classification

    model = QuadraticDiscriminantAnalysis(reg_param=reg_param)

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict probabilities instead of class labels
    y_train_pred = model.predict_proba(X_train_pca)[:, 1]  # Probability of "alive" (class 1)
    y_test_pred = model.predict_proba(X_test_pca)[:, 1]

    # Apply custom threshold
    if do_threshold:
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred

def train_and_predict_lda(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a Linear Discriminant Analysis (LDA) model and predict using a custom threshold.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: training labels
        X_test_pca: Test set (after PCA)
        model_params: (Optional) Dictionary containing model parameters like `reg_param` (regularization)

    Returns:
        model: Trained LDA model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    # Define LDA Model with optional regularization
    threshold = model_params.get("threshold", 0.5)  # ✅ Custom threshold for classification

    model = LinearDiscriminantAnalysis()

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict probabilities instead of class labels
    y_train_pred = model.predict_proba(X_train_pca)[:, 1]  # Probability of "alive" (class 1)
    y_test_pred = model.predict_proba(X_test_pca)[:, 1]

    # Apply custom threshold
    if do_threshold:
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred

from sklearn.linear_model import LogisticRegression

def train_and_predict_ridge(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a Ridge Regression model and make predictions.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: Training labels
        X_test_pca: Test set (after PCA)
        model_params: Dictionary with Ridge parameters

    Returns:
        model: Trained Ridge Regression model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    # Retrieve parameters with default values
    alpha = model_params.get("alpha", 1.0)  # Regularization strength
    threshold = model_params.get("threshold", 0.5)  # Threshold for classification

    # Define the Ridge Regression model
    model = Ridge(alpha=alpha)

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict continuous outputs (regression values)
    y_train_pred = model.predict(X_train_pca)
    y_test_pred = model.predict(X_test_pca)

    # Apply custom threshold
    if do_threshold:
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred

def train_and_predict_logistic(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a Logistic Regression model and predict using a custom threshold.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: training labels
        X_test_pca: Test set (after PCA)
        model_params: (Optional) Dictionary containing model parameters like `C` (inverse regularization strength)

    Returns:
        model: Trained Logistic Regression model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set
    """
    # Define Logistic Regression Model with optional regularization
    C = model_params.get("C", 1.0) # Default C = 1.0 (regularization strength)
    threshold = model_params.get("threshold", 0.5)  # ✅ Custom threshold for classification

    model = LogisticRegression(C=C, solver='lbfgs', max_iter=1000)

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict probabilities instead of class labels
    y_train_pred = model.predict_proba(X_train_pca)[:, 1]  # Probability of "alive" (class 1)
    y_test_pred = model.predict_proba(X_test_pca)[:, 1]

    # Apply custom threshold
    if do_threshold:
        y_train_pred = (y_train_pred >= threshold).astype(int)
        y_test_pred = (y_test_pred >= threshold).astype(int)

    # Compute accuracy using binary labels only for accuracy_score and print training set perf
    y_train_pred_binary = (y_train_pred >= threshold).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred

def train_and_predict_linear_regression(X_train_pca, y_train, X_test_pca, model_params=None,do_threshold=False):
    """
    Train a Linear Regression model and predict on the test set.

    Args:
        X_train_pca: Training set (after PCA)
        y_train: training labels
        X_test_pca: Test set (after PCA)
        model_params: (Optional) Dictionary containing model parameters (not needed for Linear Regression)

    Returns:
        model: Trained model
        y_train_pred: Predictions on training set
        y_test_pred: Predictions on test set (rounded to 0 or 1 for classification)
    """
    # Define Linear Regression Model
    model = LinearRegression()

    # Train the model
    model.fit(X_train_pca, y_train)

    # Predict raw probabilities (continuous values)
    y_train_pred = model.predict(X_train_pca)
    y_test_pred = model.predict(X_test_pca)



    # Print training set performance
    y_train_pred_binary = (y_train_pred >= 0.5).astype(int)
    train_accuracy = accuracy_score(y_train, y_train_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_test_pred

def train_and_predict_dummy(X_train, y_train, X_test, model_params=None,do_threshold=False):
    """
    Train and predict using a Dummy classifier.
    """


    # Ensure model_params is always a dictionary
    if model_params is None:
        model_params = {}

    strategy = model_params.get("strategy", "most_frequent")  # Default strategy

    model = DummyClassifier(strategy=strategy, random_state=42)
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_pred = model.predict(X_test)

    # Print training set performance
    train_accuracy = accuracy_score(y_train, y_train_pred)
    print(f"Training Accuracy: {train_accuracy:.4f}")

    return model, y_train_pred, y_pred