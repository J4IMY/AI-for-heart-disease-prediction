import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

def save_model(model, model_name, directory='models'):
    """
    Save a trained model to disk
    
    Parameters:
    -----------
    model : object
        Trained model to save
    model_name : str
        Name to use for the saved model file
    directory : str
        Directory to save the model in
    """
    os.makedirs(directory, exist_ok=True)
    file_path = os.path.join(directory, f"{model_name}.pkl")
    print(f"Saving {model_name} model to {file_path}...")
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"{model_name} model saved successfully!")

def save_all_models(models_dict, directory='models'):
    """
    Save multiple trained models to disk
    
    Parameters:
    -----------
    models_dict : dict
        Dictionary of trained models with format {model_name: model_object}
    directory : str
        Directory to save the models in
    """
    os.makedirs(directory, exist_ok=True)
    for model_name, model in models_dict.items():
        save_model(model, model_name, directory)
    
    print(f"All {len(models_dict)} models saved successfully!")

def load_model(model_name, directory='models'):
    """
    Load a trained model from disk
    
    Parameters:
    -----------
    model_name : str
        Name of the model to load
    directory : str
        Directory where the model is saved
        
    Returns:
    --------
    object
        The loaded model
    """
    file_path = os.path.join(directory, f"{model_name}.pkl")
    print(f"Loading model from {file_path}...")
    with open(file_path, 'rb') as f:
        model = pickle.load(f)
    return model

def evaluate_model(model, X_test, y_test, model_name, save_figures=True):
    """
    Evaluate a model's performance and optionally save visualization figures
    
    Parameters:
    -----------
    model : object
        Trained model to evaluate
    X_test : array-like
        Test features
    y_test : array-like
        Test target values
    model_name : str
        Name of the model for reporting
    save_figures : bool
        Whether to save visualization figures
        
    Returns:
    --------
    dict
        Dictionary containing performance metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Print metrics
    print(f"\n{model_name} Model Evaluation:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    if save_figures:
        os.makedirs('results/figures', exist_ok=True)
        plt.savefig(f'results/figures/{model_name.lower().replace(" ", "_")}_confusion_matrix.png')
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def compare_models(metrics_dict):
    """
    Compare multiple models based on their performance metrics
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary with format {model_name: metrics_dict}
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame containing model comparison
    """
    comparison_data = []
    
    for model_name, metrics in metrics_dict.items():
        comparison_data.append({
            'model': model_name,
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1']
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    print("\nModel Comparison:")
    print(comparison_df)
    
    # Find best model
    best_model_idx = comparison_df['f1'].argmax()
    best_model_name = comparison_df.iloc[best_model_idx]['model']
    print(f"\nBest model based on F1 score: {best_model_name}")
    print(f"F1 Score: {comparison_df.iloc[best_model_idx]['f1']:.4f}")
    
    return comparison_df