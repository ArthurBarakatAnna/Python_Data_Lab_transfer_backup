"""
data_loader.py

Handles data loading and eventual preprocessing.
"""
import pandas as pd


def load_data_from_excel(filename):
    # Load the Excel file
    df = pd.read_excel(filename)

    # Extract features and labels
    X = df.iloc[:, :-1].values  # All columns except the last one
    y = df.iloc[:, -1].values   # Last column

    # Extract feature names (excluding the last column, which is assumed to be the label)
    feature_names = df.columns[:-1].tolist()  # Convert Index to list

    return X, y, feature_names

def load_ML_test_data_from_excel(filename):
    # Load the Excel file
    df = pd.read_excel(filename)

    # Extract features and labels
    X = df.iloc[:, :-1].values  # All columns except the last one
    y = df.iloc[:, -1].values   # Last column

    # Extract feature names (excluding the last column, which is assumed to be the label)
    feature_names = df.columns[:-1].tolist()  # Convert Index to list

    return X, y, feature_names