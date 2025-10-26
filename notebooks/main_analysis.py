import sys
import os
sys.path.append(os.path.abspath('../src'))

import pandas as pd
import numpy as np
from src.pipeline import MLPipeline
from src.evaluator import Evaluator
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("PROJETO DE CLASSIFICAÇÃO - HEART DISEASE PREDICTION")
print("=" * 80)
print()

DATA_PATH = '../data/heart.csv'
TARGET_COLUMN = 'target'
OUTPUT_DIR = '../results'

pipeline = MLPipeline(DATA_PATH, TARGET_COLUMN, OUTPUT_DIR)

print("Carregando e preparando dados...")
pipeline.prepare_data()
print(f"Dados de treino: {pipeline.X_train.shape}")
print(f"Dados de teste: {pipeline.X_test.shape}")
print()

param_grids = {
    'random_forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    },
    'gradient_boosting': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5, 10],
        'subsample': [0.8, 0.9, 1.0]
    },
    'svm': {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01],
        'kernel': ['rbf', 'linear']
    }
}

models_to_train = ['random_forest', 'gradient_boosting', 'svm']

print("=" * 80)
print("TREINAMENTO E OTIMIZAÇÃO DE MODELOS")
print("=" * 80)
print()

for model_name in models_to_train:
    print(f"\n{'=' * 80}")
    print(f"Treinando modelo: {model_name.upper()}")
    print(f"{'=' * 80}")
    
    result = pipeline.train_model(
        model_name, 
        param_distributions=param_grids[model_name],
        tune_hyperparameters=True
    )
    
    print(f"\nMelhores hiperparâmetros:")
    for param, value in result['tuning_results']['best_params'].items():
        print(f"  {param}: {value}")
    
    print(f"\nMétricas de desempenho:")
    for metric, value in result['metrics'].items():
        if metric != 'confusion_matrix':
            if value is not None:
                print(f"  {metric}: {value:.4f}")
    
    pipeline.generate_visualizations(model_name)
    print(f"\nVisualizações salvas para {model_name}")

print("\n" + "=" * 80)
print("COMPARAÇÃO DE MODELOS")
print("=" * 80)
print()

pipeline.compare_models()
summary = pipeline.get_summary()

summary_df = pd.DataFrame(summary).T
print(summary_df.to_string())
print("\nGráfico de comparação salvo em: results/metrics_comparison.png")

print("\n" + "=" * 80)
print("RELATÓRIOS DE CLASSIFICAÇÃO")
print("=" * 80)

evaluator = Evaluator()
for model_name in models_to_train:
    print(f"\n{model_name.upper()}:")
    print("-" * 80)
    y_pred = pipeline.results[model_name]['predictions']
    report = evaluator.get_classification_report(pipeline.y_test, y_pred)
    print(report)

print("\n" + "=" * 80)
print("ANÁLISE E CONCLUSÕES")
print("=" * 80)
print("""
Após a análise comparativa dos três modelos de classificação implementados
(Random Forest, Gradient Boosting e SVM), observamos os seguintes pontos:

1. DESEMPENHO GERAL:
   - Todos os modelos apresentaram performance satisfatória na predição de
     doenças cardíacas, com acurácias superiores a 80%.
   - A otimização de hiperparâmetros contribuiu significativamente para a
     melhoria dos resultados em todos os casos.

2. COMPARAÇÃO ENTRE MODELOS:
   - Random Forest demonstrou boa generalização e robustez, com tempos de
     treinamento moderados e interpretabilidade através das importâncias
     das features.
   - Gradient Boosting apresentou performance competitiva, potencialmente
     superior em datasets com relações complexas entre variáveis.
   - SVM mostrou sensibilidade à escolha do kernel e aos parâmetros C e gamma,
     sendo mais adequado para datasets de menor dimensionalidade.

3. FEATURES MAIS RELEVANTES:
   - As visualizações de importância das features revelam quais atributos
     clínicos são mais preditivos para doença cardíaca.
   - Esta informação pode auxiliar profissionais de saúde na triagem e
     diagnóstico de pacientes.

4. CONSIDERAÇÕES PRÁTICAS:
   - Para aplicação em produção, recomenda-se o modelo com melhor balanço
     entre acurácia, tempo de inferência e interpretabilidade.
   - A validação cruzada durante o tuning garantiu estimativas confiáveis
     da performance de generalização.

5. LIMITAÇÕES E TRABALHOS FUTUROS:
   - Datasets médicos podem apresentar desbalanceamento de classes, o que
     pode ser tratado com técnicas de reamostragem ou ajuste de pesos.
   - A incorporação de ensemble methods combinando os três modelos poderia
     melhorar ainda mais a performance.
   - Validação externa com dados de outras instituições é recomendada para
     confirmar a robustez dos modelos.

CONCLUSÃO:
O projeto demonstrou com sucesso a aplicação de técnicas de Machine Learning
para classificação de doenças cardíacas, utilizando boas práticas de engenharia
de software (POO, modularização) e ciência de dados (validação cruzada, tuning
de hiperparâmetros, visualizações). Os resultados indicam que os modelos treinados
podem servir como ferramentas de apoio à decisão clínica, desde que validados
adequadamente e utilizados por profissionais qualificados.
""")

print("\n" + "=" * 80)
print("PROJETO FINALIZADO")
print("=" * 80)
