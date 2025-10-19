# AI for Heart Disease Prediction

## UN SDG Goal: SDG 3 – Good Health and Well-being

### Problem Statement
Heart disease is one of the leading causes of death worldwide. Early detection of risk can save lives and reduce healthcare costs. This project aims to develop an AI-based prediction model that can assess the likelihood of heart disease based on patient health parameters such as age, gender, cholesterol level, blood pressure, and chest pain type.

### Objective
* To build a machine learning model that predicts whether a person is at risk of heart disease.
* To analyze important health factors influencing heart disease.
* To support doctors and individuals in making data-driven health decisions.

### Methodology
1. **Data Collection:** Use the Kaggle Heart Disease Dataset.
2. **Data Cleaning:** Handle missing values, duplicates, and outliers.
3. **Exploratory Data Analysis (EDA):** Visualize relationships (e.g., age vs. cholesterol).
4. **Feature Selection:** Identify most important variables.
5. **Model Building:** Train models such as:
   * Logistic Regression
   * Random Forest
   * Support Vector Machine (SVM)
6. **Model Evaluation:** Test accuracy, precision, recall, and F1-score.
7. **Prediction:** Input a new patient's data and predict if they're at risk (Yes/No).

### Dataset
**Source:** [Heart Disease uci data Dataset on Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data/data)

### Machine Learning Model
We'll use supervised learning because we have labeled data (0 = no disease, 1 = disease).

We'll compare:
* Logistic Regression (baseline model)
* Random Forest (high accuracy)
* SVM (for better classification boundaries)

### Evaluation Metrics
* **Accuracy**: Overall correctness of predictions
* **Precision**: Accuracy of positive predictions (weighted average for multiclass)
* **Recall**: Fraction of positives correctly identified (weighted average for multiclass)
* **F1-score**: Harmonic mean of precision and recall (weighted average for multiclass)
* **Confusion Matrix**: Visual representation of prediction performance

**Note**: ROC-AUC is not used for this multiclass problem as it requires more complex one-vs-rest or one-vs-one approaches.

### Expected Impact
* Supports SDG 3 (Good Health and Well-being) by enabling early detection of heart risks.
* Can help doctors prioritize high-risk patients.
* Raises awareness of personal health management using AI.

### How to Use the New Modular Structure

#### Quick Start
```bash
# Run the complete training pipeline
python run_training.py
```

#### Using Individual Modules
```bash
# Fix data (if needed)
python -m src.preprocessing

# Train models
python -m src.models.train

# Or run from main module
python src/main.py
```

#### Programmatic Usage
```python
# Import training functions
from src.models.train import train_and_evaluate_models
from src.utils.data_utils import load_data

# Load data and train models
data = load_data('./data/processed_data_fixed.pkl')
best_model_name, models, metrics, comparison_df = train_and_evaluate_models(
    data['X_train'], data['y_train'], 
    data['X_test'], data['y_test'],
    save_best=True, save_all=True
)
```

#### Model Factory Usage
```python
# Create different models easily
from src.models.model_factory import ModelFactory

lr_model = ModelFactory.create_logistic_regression()
rf_model = ModelFactory.create_random_forest(n_estimators=200)
svm_model = ModelFactory.create_svm(kernel='rbf')
```

### Tools and Libraries
* Python - Main programming language
* Pandas - Data handling
* NumPy - Numerical computations
* Matplotlib / Seaborn - Data visualization
* Scikit-learn - Machine learning models
* Google Colab - Running and sharing the notebook

### Project Structure
```
heart-disease-prediction/
│
├── data/                      # Data directory
│   ├── heart.csv              # Raw heart disease dataset
│   ├── processed_data.pkl     # Original processed data
│   └── processed_data_fixed.pkl # Fixed data with encoded features
│
├── notebooks/                 # Jupyter notebooks
│   ├── 1_data_exploration.ipynb    # Data exploration and visualization
│   ├── 2_data_preprocessing.ipynb  # Data cleaning and preprocessing
│   └── 3_model_training.ipynb      # Model training and evaluation
│
├── src/                       # Source code (Modular Architecture)
│   ├── __init__.py
│   ├── config.py             # Configuration settings
│   ├── main.py               # Main entry point
│   ├── models/               # Model-related modules
│   │   ├── __init__.py
│   │   ├── model_factory.py  # Factory for creating models
│   │   ├── model_utils.py    # Model utility functions
│   │   └── train.py          # Model training functions
│   ├── preprocessing/        # Data preprocessing modules
│   │   ├── __init__.py
│   │   ├── __main__.py       # Preprocessing entry point
│   │   └── data_processor.py # Data processing functions
│   └── utils/                # Utility modules
│       ├── __init__.py
│       └── data_utils.py     # Data loading/saving utilities
│
├── models/                    # Saved models
│   ├── best_model.pkl        # Best performing model
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── svm.pkl
│
├── results/                   # Results and visualizations
│   └── figures/               # Generated figures (confusion matrices)
│
├── run_training.py          # Simple script to run training
├── requirements.txt          # Project dependencies
├── PROJECT_STRUCTURE.md      # Detailed project structure documentation
└── README.md                 # Project documentation
```

### New Features & Benefits

#### Key Features Added
* **Modular Architecture**: Clean separation of concerns with dedicated modules
* **Model Factory**: Easy creation and management of different model types
* **Save All Models**: Function to save all trained models individually
* **Centralized Configuration**: All settings in `src/config.py`
* **Multiple Entry Points**: Various ways to run the pipeline

#### Benefits of the New Structure
* **Modularity**: Each module has a specific responsibility
* **Reusability**: Functions can be easily imported and used
* **Maintainability**: Code is better organized and easier to maintain
* **Extensibility**: Easy to add new models or preprocessing steps
* **Configuration Management**: Centralized configuration
* **Model Management**: Comprehensive model saving and loading functionality

### Future Improvements
* Integrate with a web form or mobile app for user input.
* Add deep learning for improved predictions.
* Include real-time health sensor data (IoT integration).
* Add more model types to the factory (XGBoost, Neural Networks, etc.)
* Implement cross-validation and hyperparameter tuning
* Add model interpretability features (SHAP values, feature importance)