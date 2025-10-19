"""
Configuration file for the Heart Disease Prediction project
"""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')

# Data file paths
RAW_DATA_PATH = os.path.join(DATA_DIR, 'heart.csv')
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed_data.pkl')
FIXED_DATA_PATH = os.path.join(DATA_DIR, 'processed_data_fixed.pkl')

# Model file paths
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.pkl')
SCALER_PATH = os.path.join(MODELS_DIR, 'scaler.pkl')

# Model configurations
RANDOM_STATE = 42

# Logistic Regression configuration
LOGISTIC_REGRESSION_CONFIG = {
    'random_state': RANDOM_STATE,
    'max_iter': 1000
}

# Random Forest configuration
RANDOM_FOREST_CONFIG = {
    'random_state': RANDOM_STATE,
    'n_estimators': 100
}

# SVM configuration
SVM_CONFIG = {
    'random_state': RANDOM_STATE,
    'probability': True
}

# Evaluation configuration
EVALUATION_CONFIG = {
    'average': 'weighted',  # For multiclass classification
    'save_figures': True
}

# Model saving configuration
MODEL_SAVING_CONFIG = {
    'save_best': True,
    'save_all': True,
    'models_dir': MODELS_DIR
}

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)