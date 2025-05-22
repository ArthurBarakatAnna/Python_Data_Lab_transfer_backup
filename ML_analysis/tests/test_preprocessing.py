" test_preprocessing.py is a unitest of the preprocessing functions, launch pytest in the terminal at ML_analysis level "
import sys
import os
import numpy as np
# Add ml_code folder to sys.path directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml_code")))

# Now import the file, note that pycharm static code analysis happens before runing, so it doesn't see sys, and thus the file.
from preprocessing import preprocess_data

def test_smote():
    X_train =  np.array([[1,3,4],[4,3,1],[2,5,6],[7,5,7],[5,5,7],[7,5,5],[3,5,7]]) # need more data because of SMOTE (can easily give an error)
    y_train = np.array([0,0,1,1,0,1,1])
    preprocessing_param = {
        "SMOTE": {"do_SMOTE" : True,
              "smote_k_neighbors": 2},# it is using that + 1
        "PCA" : {"do_PCA": False,
             "nb_PC": 2},
        "STAND": {"do_standardize": False},
        "SEED" : 42
    }
    X_test = np.array([[1,3,1],[2,5,6]])

    X_train_out, y_train_out, X_test_out = preprocess_data(X_train=X_train, y_train=y_train, preprocessing_param=preprocessing_param, X_test=X_test)

    # Test that SMOTE increases sample size and keeps balance
    class_0, class_1 = np.bincount(y_train_out)
    assert class_0 == class_1
    assert class_0 + class_1 > len(y_train)

def test_standardize():
    X_train = np.array([[1, 3, 4], [4, 3, 1], [2, 5, 6], [7, 5, 7], [5, 5, 7], [7, 5, 5],[3, 5, 7]])  # need more data because of SMOTE (can easily give an error)
    y_train = np.array([0, 0, 1, 1, 0, 1, 1])
    X_test = np.array([[1, 3, 1], [2, 5, 6]])
    preprocessing_param = {
        "SMOTE": {"do_SMOTE" : False,
              "smote_k_neighbors": 2},# it is using that + 1
        "PCA" : {"do_PCA": False,
             "nb_PC": 2},
        "STAND": {"do_standardize": True},
        "SEED" : 42
    }

    X_train_out, y_train_out, X_test_out = preprocess_data(X_train=X_train, y_train=y_train, preprocessing_param=preprocessing_param, X_test=X_test)

    # Test that output mean = 0 and std = 1
    means = np.mean(X_train_out,axis=0) # axis = 0 for col
    stds = np.std(X_train_out,axis=0)
    assert np.allclose(means, 0, atol=1e-6), f"Mean not close to 0: {means}"
    assert np.allclose(stds, 1, atol=1e-6), f"Std not close to 1: {stds}"
    # If standardization is off, means/stds should NOT be close to 0/1
    print(means,np.mean(X_test_out, axis=0))
    assert not np.allclose(np.mean(X_test_out, axis=0), 0, atol=1e-1)

def test_PCA():
    X_train = np.array([[1, 3, 4], [4, 3, 1], [2, 5, 6], [7, 5, 7], [5, 5, 7], [7, 5, 5],[3, 5, 7]])  # need more data because of SMOTE (can easily give an error)
    y_train = np.array([0, 0, 1, 1, 0, 1, 1])
    X_test = np.array([[1, 3, 1], [2, 5, 6]])
    preprocessing_param = {
        "SMOTE": {"do_SMOTE" : False,
              "smote_k_neighbors": 2},# it is using that + 1
        "PCA" : {"do_PCA": True,
             "nb_PC": 2},
        "STAND": {"do_standardize": False},
        "SEED" : 42
    }

    X_train_out, y_train_out, X_test_out = preprocess_data(X_train=X_train, y_train=y_train,
                                                           preprocessing_param=preprocessing_param, X_test=X_test)

    # Test that PCA reduces dimension correctly
    assert np.shape(X_train_out)[1] == preprocessing_param["PCA"]["nb_PC"]
    # For PCA, test that variance is highest along PC1
    explained_variance = np.var(X_train_out, axis=0)
    assert explained_variance[0] >= explained_variance[1]


