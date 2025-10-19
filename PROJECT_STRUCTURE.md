# Heart Disease Prediction Project - Updated Structure

## Project Overview
This project predicts heart disease using machine learning models. The codebase has been restructured for better organization and maintainability.

## Updated Project Structure

```
heart-disease-prediction/
├── .venv/                          # Virtual environment
├── data/                           # Data files
│   ├── heart.csv                  # Raw data
│   ├── processed_data.pkl         # Original processed data
│   └── processed_data_fixed.pkl   # Fixed data with encoded features
├── models/                        # Saved models
│   ├── best_model.pkl            # Best performing model
│   ├── logistic_regression.pkl   # Logistic Regression model
│   ├── random_forest.pkl         # Random Forest model
│   └── svm.pkl                   # SVM model
├── results/                       # Results and figures
│   └── figures/                  # Confusion matrices and plots
├── src/                          # Source code
│   ├── __init__.py
│   ├── config.py                 # Configuration settings
│   ├── main.py                   # Main entry point
│   ├── models/                   # Model-related modules
│   │   ├── __init__.py
│   │   ├── model_factory.py     # Factory for creating models
│   │   ├── model_utils.py       # Model utility functions
│   │   └── train.py             # Model training functions
│   ├── preprocessing/            # Data preprocessing modules
│   │   ├── __init__.py
│   │   ├── __main__.py         # Preprocessing entry point
│   │   └── data_processor.py   # Data processing functions
│   └── utils/                    # Utility modules
│       ├── __init__.py
│       └── data_utils.py        # Data loading/saving utilities
├── notebooks/                    # Jupyter notebooks
│   ├── 1_data_exploration.ipynb
│   ├── 2_data_preprocessing.ipynb
│   └── 3_model_training.ipynb
├── run_training.py              # Simple script to run training
├── requirements.txt              # Project dependencies
└── PROJECT_STRUCTURE.md         # This file
```

## Key Features

### 1. Modular Architecture
- **Models Module** (`src/models/`): Contains model creation, training, and evaluation logic
- **Preprocessing Module** (`src/preprocessing/`): Handles data cleaning and feature encoding
- **Utils Module** (`src/utils/`): Provides common utility functions
- **Config Module** (`src/config.py`): Centralized configuration management

### 2. Model Management
- **Model Factory**: Easy creation of different model types
- **Save All Models**: Functionality to save all trained models
- **Model Utilities**: Comprehensive evaluation and comparison tools

### 3. Training Pipeline
- **Automated Training**: Train multiple models with one command
- **Model Comparison**: Automatic comparison of model performance
- **Best Model Selection**: Automatic identification and saving of the best model

## Usage

### Quick Start
```bash
# Run the complete training pipeline
python run_training.py

# Or run from the main module
python src/main.py
```

### Using Individual Modules

#### 1. Fix Data (if needed)
```bash
python -m src.preprocessing
```

#### 2. Train Models
```bash
# From the new structure
python -m src.models.train

# Or using the legacy script (updated to use new structure)
python src/train_models.py
```

### Programmatic Usage

```python
# Import the training function
from src.models.train import train_and_evaluate_models
from src.utils.data_utils import load_data

# Load data
data = load_data('./data/processed_data_fixed.pkl')

# Train and evaluate models
best_model_name, models, metrics, comparison_df = train_and_evaluate_models(
    data['X_train'], data['y_train'], 
    data['X_test'], data['y_test'],
    save_best=True, save_all=True
)

print(f"Best model: {best_model_name}")
print(f"F1 Score: {metrics[best_model_name]['f1']}")
```

### Model Factory Usage

```python
# Import the model factory
from src.models.model_factory import ModelFactory

# Create different model types
lr_model = ModelFactory.create_logistic_regression()
rf_model = ModelFactory.create_random_forest(n_estimators=200)
svm_model = ModelFactory.create_svm(kernel='rbf')

# Get list of available models
available_models = ModelFactory.get_available_models()
```

## New Functions Added

### 1. Model Saving Functions
- `save_model()`: Save a single model
- `save_all_models()`: Save all trained models
- `load_model()`: Load a saved model

### 2. Model Training Functions
- `train_logistic_regression()`: Train Logistic Regression
- `train_random_forest()`: Train Random Forest
- `train_svm()`: Train SVM
- `train_and_evaluate_models()`: Train and evaluate all models

### 3. Model Factory
- `create_logistic_regression()`: Create Logistic Regression model
- `create_random_forest()`: Create Random Forest model
- `create_svm()`: Create SVM model
- `create_naive_bayes()`: Create Naive Bayes model
- `create_decision_tree()`: Create Decision Tree model
- `create_knn()`: Create KNN model

## Benefits of the New Structure

1. **Modularity**: Each module has a specific responsibility
2. **Reusability**: Functions can be easily imported and used
3. **Maintainability**: Code is better organized and easier to maintain
4. **Extensibility**: Easy to add new models or preprocessing steps
5. **Configuration Management**: Centralized configuration
6. **Model Management**: Comprehensive model saving and loading functionality

## Running the Updated Code

The existing scripts have been updated to use the new structure:

1. **train_models.py**: Now uses the new modular functions
2. **fix_data.py**: Can be replaced with the preprocessing module
3. **Main script**: `run_training.py` provides a simple entry point

All models will now be saved individually in the `models/` directory, and you can easily load and use any of them as needed.