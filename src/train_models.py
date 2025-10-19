#!/usr/bin/env python3
"""
Legacy train_models.py - Updated to use new project structure
"""

from src.models.train import train_and_evaluate_models
from src.utils.data_utils import load_data

def main():
    """
    Main function using the new project structure
    """
    print("Loading data using new project structure...")
    
    # Load data
    data = load_data('./data/processed_data_fixed.pkl')
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Train and evaluate models using the new function
    best_model_name, models, metrics, comparison_df = train_and_evaluate_models(
        X_train, y_train, X_test, y_test, 
        save_best=True, save_all=True
    )
    
    print(f"\nTraining complete! Best model: {best_model_name}")
    print(f"Best F1 score: {metrics[best_model_name]['f1']:.4f}")

if __name__ == "__main__":
    main()

# Create a DataFrame for comparison
comparison_df = pd.DataFrame(metrics, index=models)
print(comparison_df)

# Save the best model
best_model_idx = comparison_df['f1'].argmax()
best_model_name = models[best_model_idx]
best_model = [lr_model, rf_model, svm_model][best_model_idx]

print(f"\nBest model: {best_model_name} with F1 score: {comparison_df['f1'].max():.4f}")

# Save the best model
with open('./models/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"Best model ({best_model_name}) saved to ./models/best_model.pkl")