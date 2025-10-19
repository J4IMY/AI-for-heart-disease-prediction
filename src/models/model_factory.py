"""
Model Factory for creating and managing different machine learning models
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from src.config import LOGISTIC_REGRESSION_CONFIG, RANDOM_FOREST_CONFIG, SVM_CONFIG

class ModelFactory:
    """
    Factory class for creating different types of machine learning models
    """
    
    @staticmethod
    def create_logistic_regression(**kwargs):
        """
        Create a Logistic Regression model
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters to override defaults
            
        Returns:
        --------
        LogisticRegression
            Configured Logistic Regression model
        """
        config = LOGISTIC_REGRESSION_CONFIG.copy()
        config.update(kwargs)
        return LogisticRegression(**config)
    
    @staticmethod
    def create_random_forest(**kwargs):
        """
        Create a Random Forest model
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters to override defaults
            
        Returns:
        --------
        RandomForestClassifier
            Configured Random Forest model
        """
        config = RANDOM_FOREST_CONFIG.copy()
        config.update(kwargs)
        return RandomForestClassifier(**config)
    
    @staticmethod
    def create_svm(**kwargs):
        """
        Create an SVM model
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters to override defaults
            
        Returns:
        --------
        SVC
            Configured SVM model
        """
        config = SVM_CONFIG.copy()
        config.update(kwargs)
        return SVC(**config)
    
    @staticmethod
    def create_naive_bayes(**kwargs):
        """
        Create a Naive Bayes model
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters to override defaults
            
        Returns:
        --------
        GaussianNB
            Configured Naive Bayes model
        """
        return GaussianNB(**kwargs)
    
    @staticmethod
    def create_decision_tree(**kwargs):
        """
        Create a Decision Tree model
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters to override defaults
            
        Returns:
        --------
        DecisionTreeClassifier
            Configured Decision Tree model
        """
        config = {'random_state': SVM_CONFIG['random_state']}
        config.update(kwargs)
        return DecisionTreeClassifier(**config)
    
    @staticmethod
    def create_knn(**kwargs):
        """
        Create a K-Nearest Neighbors model
        
        Parameters:
        -----------
        **kwargs : dict
            Additional parameters to override defaults
            
        Returns:
        --------
        KNeighborsClassifier
            Configured KNN model
        """
        config = {'n_neighbors': 5}
        config.update(kwargs)
        return KNeighborsClassifier(**config)
    
    @staticmethod
    def get_available_models():
        """
        Get a list of available model types
        
        Returns:
        --------
        list
            List of available model types
        """
        return [
            'logistic_regression',
            'random_forest',
            'svm',
            'naive_bayes',
            'decision_tree',
            'knn'
        ]
    
    @staticmethod
    def create_model(model_type, **kwargs):
        """
        Create a model based on the specified type
        
        Parameters:
        -----------
        model_type : str
            Type of model to create
        **kwargs : dict
            Additional parameters to override defaults
            
        Returns:
        --------
        object
            Configured model
            
        Raises:
        -------
        ValueError
            If model_type is not supported
        """
        model_creators = {
            'logistic_regression': ModelFactory.create_logistic_regression,
            'random_forest': ModelFactory.create_random_forest,
            'svm': ModelFactory.create_svm,
            'naive_bayes': ModelFactory.create_naive_bayes,
            'decision_tree': ModelFactory.create_decision_tree,
            'knn': ModelFactory.create_knn
        }
        
        if model_type not in model_creators:
            available_models = ', '.join(ModelFactory.get_available_models())
            raise ValueError(f"Unsupported model type: {model_type}. Available models: {available_models}")
        
        return model_creators[model_type](**kwargs)