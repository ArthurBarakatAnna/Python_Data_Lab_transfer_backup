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

    return X, y

