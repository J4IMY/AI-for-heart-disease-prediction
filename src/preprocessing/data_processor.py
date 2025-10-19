import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

def identify_non_numeric_columns(df):
    """
    Identify columns with non-numeric data types
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame to check
        
    Returns:
    --------
    list
        List of column names with non-numeric data types
    """
    non_numeric_cols = df.select_dtypes(include=['object']).columns.tolist()
    if non_numeric_cols:
        print(f"Found {len(non_numeric_cols)} non-numeric columns: {non_numeric_cols}")
    else:
        print("No non-numeric columns found.")
    return non_numeric_cols

def encode_categorical_features(X_train, X_test, categorical_cols=None):
    """
    One-hot encode categorical features
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        Training features
    X_test : pandas.DataFrame
        Test features
    categorical_cols : list or None
        List of categorical column names to encode. If None, will identify them automatically.
        
    Returns:
    --------
    tuple
        (X_train_encoded, X_test_encoded, encoder)
    """
    # Identify categorical columns if not provided
    if categorical_cols is None:
        categorical_cols = identify_non_numeric_columns(X_train)
    
    if not categorical_cols:
        print("No categorical columns to encode.")
        return X_train, X_test, None
    
    # Initialize the encoder
    encoder = OneHotEncoder(sparse=False, drop='first')
    
    # Fit and transform the training data
    categorical_train = X_train[categorical_cols]
    encoder.fit(categorical_train)
    
    # Transform both training and test data
    encoded_train = encoder.transform(categorical_train)
    encoded_test = encoder.transform(X_test[categorical_cols])
    
    # Get feature names
    feature_names = encoder.get_feature_names_out(categorical_cols)
    
    # Create DataFrames with encoded features
    encoded_train_df = pd.DataFrame(encoded_train, columns=feature_names, index=X_train.index)
    encoded_test_df = pd.DataFrame(encoded_test, columns=feature_names, index=X_test.index)
    
    # Drop original categorical columns and add encoded ones
    X_train_encoded = X_train.drop(columns=categorical_cols).join(encoded_train_df)
    X_test_encoded = X_test.drop(columns=categorical_cols).join(encoded_test_df)
    
    print(f"Encoded {len(categorical_cols)} categorical columns.")
    print(f"X_train shape after encoding: {X_train_encoded.shape}")
    print(f"X_test shape after encoding: {X_test_encoded.shape}")
    
    return X_train_encoded, X_test_encoded, encoder

def fix_data(data_path, output_path):
    """
    Fix data by encoding categorical features and ensuring consistent columns
    
    Parameters:
    -----------
    data_path : str
        Path to the input data file
    output_path : str
        Path to save the fixed data
        
    Returns:
    --------
    dict
        Dictionary containing the fixed data
    """
    from src.utils.data_utils import load_data, save_data
    
    # Load the data
    data = load_data(data_path)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Encode categorical features
    X_train_encoded, X_test_encoded, _ = encode_categorical_features(X_train, X_test)
    
    # Create fixed data dictionary
    fixed_data = {
        'X_train': X_train_encoded,
        'X_test': X_test_encoded,
        'y_train': y_train,
        'y_test': y_test
    }
    
    # Save the fixed data
    save_data(fixed_data, output_path)
    
    return fixed_data