from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import numpy as np
from typing import Dict, Any, Tuple


class Evaluator:
    def __init__(self):
        self.metrics = {}
        
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 y_pred_proba: np.ndarray = None) -> Dict[str, Any]:
        self.metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }
        
        if y_pred_proba is not None:
            try:
                self.metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba, 
                                                        multi_class='ovr', average='weighted')
            except ValueError:
                self.metrics['roc_auc'] = None
                
        return self.metrics
    
    def get_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> str:
        return classification_report(y_true, y_pred)
    
    def get_roc_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Tuple:
        if y_pred_proba.shape[1] == 2:
            return roc_curve(y_true, y_pred_proba[:, 1])
        return None
