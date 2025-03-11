"""
config.py

Stores global configurations, file paths, and hyperparameters.
"""
import os

# Define data path
DATA_DIR = os.path.join(os.path.dirname(__file__), "data") # finds the directory where we are, and appends the data folder to it
DATA_PATH = {
            "BIO03": os.path.join(DATA_DIR, "BIO03_clean_data.xlsx"),
            "BIO02": os.path.join(DATA_DIR, "BIO02_clean_data.xlsx")
}