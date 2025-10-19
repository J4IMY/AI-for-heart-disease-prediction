#!/usr/bin/env python3
"""
Heart Disease Prediction Project

Main script to run the complete pipeline:
1. Load and preprocess data
2. Train models
3. Evaluate and compare models
4. Save results
"""

import os
import sys
from src.models.train import train_and_evaluate_models
from src.utils.data_utils import load_data

def main():
    """
    Main function to run the complete machine learning pipeline
    """
    print("=" * 60)
    print("Heart Disease Prediction - Model Training Pipeline")
    print("=" * 60)
    
    try:
        # Step 1: Load data
        print("\n1. Loading preprocessed data...")
        data = load_data('./data/processed_data_fixed.pkl')
        
        X_train = data['X_train']
        X_test = data['X_test']
        y_train = data['y_train']
        y_test = data['y_test']
        
        # Step 2: Train and evaluate models
        print("\n2. Training and evaluating models...")
        best_model_name, models, metrics, comparison_df = train_and_evaluate_models(
            X_train, y_train, X_test, y_test, 
            save_best=True, save_all=True
        )
        
        # Step 3: Display results
        print("\n3. Training Results:")
        print("-" * 40)
        print(f"Best performing model: {best_model_name}")
        print(f"Best F1 score: {metrics[best_model_name]['f1']:.4f}")
        
        print("\nAll model performances:")
        for model_name, model_metrics in metrics.items():
            print(f"  {model_name}: F1={model_metrics['f1']:.4f}, Accuracy={model_metrics['accuracy']:.4f}")
        
        print("\n4. Models saved successfully!")
        print("   - All models saved to ./models/ directory")
        print("   - Best model saved as 'best_model.pkl'")
        
        print("\n5. Pipeline completed successfully! 🎉")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()