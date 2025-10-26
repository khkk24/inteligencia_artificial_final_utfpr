from typing import Dict, Any, List
from .data_loader import DataLoader
from .model_trainer import ModelTrainer
from .hyperparameter_tuner import HyperparameterTuner
from .evaluator import Evaluator
from .visualizer import Visualizer
import numpy as np


class MLPipeline:
    def __init__(self, data_path: str, target_column: str, output_dir: str = 'results'):
        self.data_loader = DataLoader(data_path)
        self.target_column = target_column
        self.evaluator = Evaluator()
        self.visualizer = Visualizer(output_dir)
        self.models = {}
        self.results = {}
        
    def prepare_data(self):
        self.X_train, self.X_test, self.y_train, self.y_test = \
            self.data_loader.prepare_data(self.target_column)
        self.feature_names = self.data_loader.feature_names
        
    def train_model(self, model_type: str, param_distributions: Dict[str, Any] = None,
                   tune_hyperparameters: bool = True) -> Dict[str, Any]:
        trainer = ModelTrainer(model_type)
        
        if tune_hyperparameters and param_distributions:
            tuner = HyperparameterTuner(trainer.model, param_distributions)
            tuner.tune(self.X_train, self.y_train)
            best_model = tuner.get_best_model()
            tuning_results = tuner.get_results()
        else:
            trainer.train(self.X_train, self.y_train)
            best_model = trainer.get_model()
            tuning_results = None
            
        y_pred = best_model.predict(self.X_test)
        y_pred_proba = best_model.predict_proba(self.X_test)
        
        metrics = self.evaluator.evaluate(self.y_test, y_pred, y_pred_proba)
        
        self.models[model_type] = best_model
        self.results[model_type] = {
            'metrics': metrics,
            'tuning_results': tuning_results,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        return self.results[model_type]
    
    def generate_visualizations(self, model_type: str) -> None:
        if model_type not in self.results:
            return
            
        result = self.results[model_type]
        cm = result['metrics']['confusion_matrix']
        
        self.visualizer.plot_confusion_matrix(cm, model_type)
        
        model = self.models[model_type]
        if hasattr(model, 'feature_importances_'):
            self.visualizer.plot_feature_importance(
                model.feature_importances_, 
                self.feature_names, 
                model_type
            )
            
    def compare_models(self) -> None:
        comparison = {}
        for model_name, result in self.results.items():
            comparison[model_name] = {
                k: v for k, v in result['metrics'].items() 
                if k != 'confusion_matrix'
            }
        self.visualizer.plot_metrics_comparison(comparison)
        
    def get_summary(self) -> Dict[str, Any]:
        summary = {}
        for model_name, result in self.results.items():
            metrics = result['metrics']
            summary[model_name] = {
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'f1_score': metrics['f1_score'],
                'roc_auc': metrics.get('roc_auc')
            }
        return summary
