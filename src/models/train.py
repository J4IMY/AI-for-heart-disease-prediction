import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

from src.models.model_utils import evaluate_model, compare_models, save_model, save_all_models
from src.utils.data_utils import load_data

def train_logistic_regression(X_train, y_train, random_state=42, max_iter=1000):
    """
    Train a Logistic Regression model
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target values
    random_state : int
        Random seed for reproducibility
    max_iter : int
        Maximum number of iterations for the solver
        
    Returns:
    --------
    object
        Trained Logistic Regression model
    """
    print("\nTraining Logistic Regression model...")
    lr_model = LogisticRegression(random_state=random_state, max_iter=max_iter)
    lr_model.fit(X_train, y_train)
    return lr_model

def train_random_forest(X_train, y_train, random_state=42, n_estimators=100):
    """
    Train a Random Forest model
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target values
    random_state : int
        Random seed for reproducibility
    n_estimators : int
        Number of trees in the forest
        
    Returns:
    --------
    object
        Trained Random Forest model
    """
    print("\nTraining Random Forest model...")
    rf_model = RandomForestClassifier(random_state=random_state, n_estimators=n_estimators)
    rf_model.fit(X_train, y_train)
    return rf_model

def train_svm(X_train, y_train, random_state=42, probability=True):
    """
    Train an SVM model
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target values
    random_state : int
        Random seed for reproducibility
    probability : bool
        Whether to enable probability estimates
        
    Returns:
    --------
    object
        Trained SVM model
    """
    print("\nTraining SVM model...")
    svm_model = SVC(random_state=random_state, probability=probability)
    svm_model.fit(X_train, y_train)
    return svm_model

def train_and_evaluate_models(X_train, y_train, X_test, y_test, save_best=True, save_all=False):
    """
    Train and evaluate multiple models
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target values
    X_test : array-like
        Test features
    y_test : array-like
        Test target values
    save_best : bool
        Whether to save the best performing model
    save_all : bool
        Whether to save all trained models
        
    Returns:
    --------
    tuple
        (best_model_name, models_dict, metrics_dict, comparison_df)
    """
    # Train models
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    svm_model = train_svm(X_train, y_train)
    
    # Store models in a dictionary
    models = {
        'logistic_regression': lr_model,
        'random_forest': rf_model,
        'svm': svm_model
    }
    
    # Evaluate models
    metrics = {}
    for model_name, model in models.items():
        metrics[model_name] = evaluate_model(model, X_test, y_test, model_name)
    
    # Compare models
    comparison_df = compare_models(metrics)
    
    # Get best model
    best_model_idx = comparison_df['f1'].argmax()
    best_model_name = comparison_df.iloc[best_model_idx]['model']
    
    # Save models if requested
    if save_all:
        save_all_models(models)
    
    if save_best:
        save_model(models[best_model_name], 'best_model')
    
    return best_model_name, models, metrics, comparison_df

def main():
    """
    Main function to run the model training pipeline
    """
    # Load data
    data = load_data('./data/processed_data_fixed.pkl')
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Train and evaluate models
    best_model_name, models, metrics, comparison_df = train_and_evaluate_models(
        X_train, y_train, X_test, y_test, save_best=True, save_all=True
    )
    
    print(f"\nTraining complete! Best model: {best_model_name}")

if __name__ == "__main__":
    main()