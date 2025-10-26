from sklearn.model_selection import RandomizedSearchCV
from typing import Dict, Any
import numpy as np


class HyperparameterTuner:
    def __init__(self, model, param_distributions: Dict[str, Any], 
                 n_iter: int = 20, cv: int = 5, random_state: int = 42):
        self.model = model
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.cv = cv
        self.random_state = random_state
        self.best_params = None
        self.best_score = None
        self.search = None
        
    def tune(self, X_train: np.ndarray, y_train: np.ndarray, scoring: str = 'accuracy') -> None:
        self.search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=self.param_distributions,
            n_iter=self.n_iter,
            cv=self.cv,
            scoring=scoring,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1
        )
        self.search.fit(X_train, y_train)
        self.best_params = self.search.best_params_
        self.best_score = self.search.best_score_
        
    def get_best_model(self):
        return self.search.best_estimator_ if self.search else None
    
    def get_results(self) -> Dict[str, Any]:
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'cv_results': self.search.cv_results_ if self.search else None
        }
