import pickle
import pandas as pd
import numpy as np

# Load the preprocessed data
print("Loading data from pickle file...")
with open('./data/processed_data.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# Check for non-numeric values
def check_non_numeric(df):
    non_numeric_cols = []
    for col in df.columns:
        if df[col].dtype == 'object':
            print(f"Column '{col}' contains non-numeric values: {df[col].unique()[:5]}")
            non_numeric_cols.append(col)
    return non_numeric_cols

print("\nChecking for non-numeric values in X_train...")
if isinstance(X_train, pd.DataFrame):
    non_numeric_cols = check_non_numeric(X_train)
    
    # Convert non-numeric columns to numeric using one-hot encoding
    if non_numeric_cols:
        print(f"\nEncoding {len(non_numeric_cols)} non-numeric columns...")
        X_train = pd.get_dummies(X_train, columns=non_numeric_cols, drop_first=True)
        X_test = pd.get_dummies(X_test, columns=non_numeric_cols, drop_first=True)
        
        # Make sure X_train and X_test have the same columns
        missing_cols = set(X_train.columns) - set(X_test.columns)
        for col in missing_cols:
            X_test[col] = 0
        
        # Ensure the same column order
        X_test = X_test[X_train.columns]
        
        print(f"After encoding: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
        
        # Save the fixed data
        print("\nSaving fixed data...")
        with open('./data/processed_data_fixed.pkl', 'wb') as f:
            pickle.dump({
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test
            }, f)
        print("Fixed data saved to ./data/processed_data_fixed.pkl")
    else:
        print("No non-numeric columns found, but there might be other issues.")
else:
    print(f"X_train is not a DataFrame, it's a {type(X_train)}. Converting to DataFrame...")
    # If it's a numpy array, convert to DataFrame
    if isinstance(X_train, np.ndarray):
        X_train_df = pd.DataFrame(X_train)
        X_test_df = pd.DataFrame(X_test)
        print(f"Converted to DataFrame. X_train shape: {X_train_df.shape}")
        
        # Save as DataFrames
        print("\nSaving as DataFrames...")
        with open('./data/processed_data_fixed.pkl', 'wb') as f:
            pickle.dump({
                'X_train': X_train_df,
                'X_test': X_test_df,
                'y_train': y_train,
                'y_test': y_test
            }, f)
        print("Fixed data saved to ./data/processed_data_fixed.pkl")