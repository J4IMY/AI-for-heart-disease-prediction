import pickle
import os
import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Load data from a pickle file
    
    Parameters:
    -----------
    file_path : str
        Path to the pickle file
        
    Returns:
    --------
    dict
        Dictionary containing the loaded data
    """
    print(f"Loading data from {file_path}...")
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"X_train shape: {data['X_train'].shape}")
    print(f"X_test shape: {data['X_test'].shape}")
    print(f"y_train shape: {data['y_train'].shape}")
    print(f"y_test shape: {data['y_test'].shape}")
    
    return data

def save_data(data, file_path):
    """
    Save data to a pickle file
    
    Parameters:
    -----------
    data : dict
        Dictionary containing the data to save
    file_path : str
        Path to save the pickle file
    """
    print(f"Saving data to {file_path}...")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    print("Data saved successfully!")