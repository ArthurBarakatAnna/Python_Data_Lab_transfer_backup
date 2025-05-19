" test_preprocessing.py is a unitest of the preprocessing functions "
import sys
import os
import numpy as np
# Add ml_code folder to sys.path directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml_code")))

# Now import directly
from preprocessing import preprocess_data

def test_preprocessing_shapes_and_standardization():
    X_train =  np.array([[1,3,4],[2,5,6],[7,5,7]])
    y_train = np.array([0,1,1])
    preprocessing_param = {
        "SMOTE": {"do_SMOTE" : True,
              "smote_k_neighbors": 2},
        "PCA" : {"do_PCA": True,
             "nb_PC": 2},
        "STAND": {"do_standardize": True},
        "SEED" : 42
    }
    X_test = np.array([[1,3,1],[2,5,6]])

    X_train_out, y_train_out, X_test_out = preprocess_data(X_train=X_train, y_train=y_train, preprocessing_param=preprocessing_param, X_test=X_test)

    # Test 1: returns array of expected shape
    assert np.shape(X_train_out) == np.shape(X_train)

    # Test 2: test that output mean = 0 and std = 1
    means = np.mean(X_train_out,axis=0) # axis = 0 for col
    stds = np.std(X_train_out,axis=0)
    assert np.allclose(means, 0, atol=1e-6), f"Mean not close to 0: {means}"
    assert np.allclose(stds, 1, atol=1e-6), f"Std not close to 1: {stds}"

    # Test 3: test that PCA reduces dimension correctly
    assert np.shape(X_train_out)[1] == preprocessing_param["PCA"]["nb_PC"]

    # Test 4: test that SMOTE increases sample size and keeps balance
    class_0, class_1 = np.bincount(y_train_out)
    assert class_0 == class_1

    # Test 5: test that X_test has a correct shape (won't be mean 0 perfectly here)
    assert X_test_out.shape == X_test.shape
