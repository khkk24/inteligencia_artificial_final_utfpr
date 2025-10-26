from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import RandomizedSearchCV
from typing import Dict, Any
import numpy as np


class ModelTrainer:
    def __init__(self, model_type: str, random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = self._initialize_model()
        self.best_model = None
        
    def _initialize_model(self):
        models = {
            'random_forest': RandomForestClassifier(random_state=self.random_state),
            'gradient_boosting': GradientBoostingClassifier(random_state=self.random_state),
            'svm': SVC(random_state=self.random_state, probability=True)
        }
        return models.get(self.model_type)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)
        self.best_model = self.model
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.best_model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.best_model.predict_proba(X)
    
    def get_model(self):
        return self.best_model
