import unittest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data_loader import DataLoader
from model_trainer import ModelTrainer
from evaluator import Evaluator


class TestDataLoader(unittest.TestCase):
    def setUp(self):
        self.test_data = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [5, 4, 3, 2, 1],
            'target': [0, 1, 0, 1, 0]
        })
        self.test_file = Path(__file__).parent / 'test_data.csv'
        self.test_data.to_csv(self.test_file, index=False)
        self.loader = DataLoader(str(self.test_file), test_size=0.4, random_state=42)
        
    def tearDown(self):
        if self.test_file.exists():
            self.test_file.unlink()
            
    def test_load_data(self):
        df = self.loader.load_data()
        self.assertEqual(df.shape, (5, 3))
        self.assertListEqual(list(df.columns), ['feature1', 'feature2', 'target'])
        
    def test_prepare_data(self):
        X_train, X_test, y_train, y_test = self.loader.prepare_data('target')
        self.assertEqual(X_train.shape[0] + X_test.shape[0], 5)
        self.assertEqual(len(y_train) + len(y_test), 5)
        self.assertIsInstance(X_train, np.ndarray)
        
    def test_get_data_info(self):
        info = self.loader.get_data_info()
        self.assertEqual(info['shape'], (5, 3))
        self.assertIn('feature1', info['columns'])


class TestModelTrainer(unittest.TestCase):
    def setUp(self):
        self.X_train = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        self.y_train = np.array([0, 1, 0, 1])
        self.X_test = np.array([[2, 3], [4, 5]])
        
    def test_model_initialization(self):
        trainer = ModelTrainer('random_forest')
        self.assertIsNotNone(trainer.model)
        
    def test_model_training(self):
        trainer = ModelTrainer('random_forest')
        trainer.train(self.X_train, self.y_train)
        self.assertIsNotNone(trainer.best_model)
        
    def test_prediction(self):
        trainer = ModelTrainer('random_forest')
        trainer.train(self.X_train, self.y_train)
        predictions = trainer.predict(self.X_test)
        self.assertEqual(len(predictions), 2)


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.evaluator = Evaluator()
        self.y_true = np.array([0, 1, 0, 1, 0, 1])
        self.y_pred = np.array([0, 1, 0, 0, 0, 1])
        
    def test_evaluate(self):
        metrics = self.evaluator.evaluate(self.y_true, self.y_pred)
        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)
        self.assertTrue(0 <= metrics['accuracy'] <= 1)
        
    def test_classification_report(self):
        report = self.evaluator.get_classification_report(self.y_true, self.y_pred)
        self.assertIsInstance(report, str)
        self.assertIn('precision', report)


if __name__ == '__main__':
    unittest.main()
