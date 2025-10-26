import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Any
from pathlib import Path


class Visualizer:
    def __init__(self, output_dir: str = 'results'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        sns.set_style('whitegrid')
        
    def plot_confusion_matrix(self, cm: np.ndarray, model_name: str, 
                             class_names: List[str] = None) -> None:
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'confusion_matrix_{model_name}.png', dpi=300)
        plt.close()
        
    def plot_feature_importance(self, importances: np.ndarray, feature_names: List[str], 
                               model_name: str, top_n: int = 15) -> None:
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(10, 6))
        plt.title(f'Feature Importance - {model_name}')
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(self.output_dir / f'feature_importance_{model_name}.png', dpi=300)
        plt.close()
        
    def plot_metrics_comparison(self, results: Dict[str, Dict[str, float]]) -> None:
        metrics_df = pd.DataFrame(results).T
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16)
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            if metric in metrics_df.columns:
                metrics_df[metric].plot(kind='bar', ax=ax, color='steelblue')
                ax.set_title(metric.replace('_', ' ').title())
                ax.set_ylabel('Score')
                ax.set_ylim(0, 1)
                ax.grid(axis='y', alpha=0.3)
                
        plt.tight_layout()
        plt.savefig(self.output_dir / 'metrics_comparison.png', dpi=300)
        plt.close()
        
    def plot_roc_curve(self, fpr: np.ndarray, tpr: np.ndarray, 
                      roc_auc: float, model_name: str) -> None:
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'roc_curve_{model_name}.png', dpi=300)
        plt.close()
