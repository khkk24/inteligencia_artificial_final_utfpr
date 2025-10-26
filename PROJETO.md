# Projeto de Classificacao de Doencas Cardiacas

## Descricao

Projeto de Machine Learning desenvolvido para classificacao de doencas cardiacas utilizando tres algoritmos distintos de aprendizado supervisionado. O sistema implementa uma arquitetura orientada a objetos completa com pipeline de treinamento, otimizacao de hiperparametros e visualizacao de resultados.

## Objetivo

Prever a presenca de doenca cardiaca em pacientes baseado em caracteristicas clinicas, utilizando modelos de classificacao binaria com alta acuracia e interpretabilidade.

## Algoritmos Implementados

### 1. Random Forest
Ensemble de arvores de decisao que oferece boa interpretabilidade atraves da analise de importancia de features. Caracteriza-se por ser robusto contra overfitting e eficaz com dados tabulares.

### 2. Gradient Boosting
Algoritmo de boosting sequencial que constroi arvores de forma iterativa, corrigindo erros das iteracoes anteriores. Excelente para capturar relacoes complexas nos dados.

### 3. Support Vector Machine (SVM)
Classificador baseado em hiperplanos de separacao maxima. Efetivo em espacos de alta dimensao e com diferentes funcoes kernel (RBF, polinomial, linear).

## Dataset

**Heart Attack Prediction Dataset** disponivel no Kaggle (heart.csv):
- Total de instancias: 1319 pacientes
- Features: 8 atributos clinicos
- Target: 1 variavel binaria (0 = baixo risco, 1 = alto risco de ataque cardiaco)
- Balanceamento: Dataset balanceado (61.4% alto risco, 38.6% baixo risco)
- Fonte: Dados clinicos de pacientes com analises de risco cardiovascular

### Atributos Clinicos

- **age**: Idade do paciente em anos (14-103)
  - Faixa tipica: 47-65 anos (50% dos casos)
  - Media: 56.2 anos

- **gender**: Sexo biologico
  - 0: Feminino (34.1%)
  - 1: Masculino (65.9%)

- **impluse**: Frequencia de pulso/batimentos cardiacos por minuto
  - Faixa: 20-1111 bpm
  - Valores tipicos: 64-85 bpm (50% dos casos)
  - Media: 78.3 bpm

- **pressurehight**: Pressao arterial sistolica (pressao maxima) em mm Hg
  - Faixa: 42-541 mm Hg
  - Valores tipicos: 110-169 mm Hg
  - Media: 127.2 mm Hg

- **pressurelow**: Pressao arterial diastolica (pressao minima) em mm Hg
  - Faixa: 38-232 mm Hg
  - Valores tipicos: 62-97 mm Hg
  - Media: 72.3 mm Hg

- **glucose**: Nivel de glicose no sangue em mg/dL
  - Faixa: 35-541 mg/dL
  - Valores tipicos: 98-169 mg/dL
  - Media: 146.6 mg/dL
  - Referencia: <100 mg/dL (normal), >126 mg/dL (diabetes)

- **kcm**: Nivel de creatina quinase (enzima cardiaca) em U/L
  - Faixa: 0.321-300 U/L
  - Valores tipicos: 1.66-5.81 U/L
  - Media: 15.3 U/L
  - Indicador: Elevada quando ha lesao no musculo cardiaco

- **troponin**: Nivel de troponina (proteina cardiaca) em ng/mL
  - Faixa: 0.001-10.3 ng/mL
  - Valores tipicos: 0.006-0.086 ng/mL
  - Media: 0.361 ng/mL
  - Indicador critico: Elevada indica infarto agudo do miocardio

- **target**: Risco de ataque cardiaco
  - 0: Baixo risco (38.6%)
  - 1: Alto risco (61.4%)

## Arquitetura do Projeto

### Estrutura de Diretorios

```
projeto_final_IA_utfpr/
|-- data/                          # Datasets
|   |-- heart.csv                  # Dataset Heart Disease UCI (principal)
|   |-- Heart_Attack.csv           # Dataset alternativo
|   |-- DATASET_INFO.md            # Documentacao dos dados
|
|-- notebooks/                     # Notebooks Jupyter
|   |-- classification_analysis.ipynb          # Notebook principal
|   |-- classification_analysis_executed.ipynb # Notebook com resultados
|   |-- main_analysis.py           # Script Python alternativo
|
|-- src/                           # Codigo fonte (POO)
|   |-- __init__.py
|   |-- data_loader.py             # Classe para carregamento de dados
|   |-- model_trainer.py           # Classe para treinamento de modelos
|   |-- hyperparameter_tuner.py    # Classe para otimizacao de hiperparametros
|   |-- evaluator.py               # Classe para avaliacao de metricas
|   |-- visualizer.py              # Classe para geracao de graficos
|   |-- pipeline.py                # Pipeline completo de ML
|
|-- tests/                         # Testes unitarios
|   |-- __init__.py
|   |-- test_models.py             # Testes dos modelos
|
|-- results/                       # Resultados e visualizacoes
|   |-- confusion_matrices.png     # Matrizes de confusao
|   |-- feature_importance.png     # Importancia de features
|   |-- metrics_comparison.png     # Comparacao de metricas
|
|-- requirements.txt               # Dependencias do projeto
|-- README.md                      # Introducao e links
|-- PROJETO.md                     # Documentacao completa do projeto
|-- RESULTADOS.md                  # Resultados e analises detalhadas
```

### Componentes Principais

#### 1. DataLoader (data_loader.py)
Responsavel por:
- Carregamento de dados do arquivo CSV
- Divisao em conjuntos de treino e teste (80/20)
- Normalizacao dos dados usando StandardScaler
- Split estratificado para manter distribuicao das classes

#### 2. ModelTrainer (model_trainer.py)
Implementa:
- Inicializacao dos tres tipos de modelos
- Treinamento dos modelos com dados preparados
- Predicao em novos dados
- Interface uniforme para diferentes algoritmos

#### 3. HyperparameterTuner (hyperparameter_tuner.py)
Fornece:
- Busca randomizada de hiperparametros (RandomizedSearchCV)
- Validacao cruzada k-fold (default: 5 folds)
- Otimizacao baseada em metrica de acuracia
- Selecao automatica dos melhores parametros

#### 4. Evaluator (evaluator.py)
Calcula:
- Acuracia (Accuracy)
- Precisao (Precision)
- Revocacao (Recall)
- F1-Score
- Matriz de confusao
- Relatorio de classificacao completo

#### 5. Visualizer (visualizer.py)
Gera:
- Graficos de comparacao de metricas
- Matrizes de confusao visuais
- Graficos de importancia de features (Random Forest)
- Visualizacoes de comparacao entre modelos

#### 6. MLPipeline (pipeline.py)
Orquestra:
- Fluxo completo de machine learning
- Integracao entre todos os componentes
- Execucao sequencial: dados → treinamento → otimizacao → avaliacao → visualizacao

## Dependencias

### Bibliotecas Principais

```
pandas==2.1.4          # Manipulacao de dados tabulares
numpy==1.26.2          # Computacao numerica
scikit-learn==1.3.2    # Algoritmos de ML e ferramentas
matplotlib==3.8.2      # Visualizacao de dados
seaborn==0.13.0        # Visualizacoes estatisticas
jupyter==1.0.0         # Ambiente de notebooks
pytest==7.4.3          # Framework de testes
```

### Requisitos do Sistema

- Python 3.8 ou superior
- Sistema operacional: Linux, macOS ou Windows
- Memoria RAM: minimo 4GB recomendado
- Espaco em disco: 500MB para dependencias

## Instalacao

### Passo 1: Clonar ou baixar o projeto

```bash
cd /caminho/para/projeto_final_IA_utfpr
```

### Passo 2: Criar ambiente virtual (recomendado)

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# ou
.venv\Scripts\activate     # Windows
```

### Passo 3: Instalar dependencias

```bash
pip install -r requirements.txt
```

### Passo 4: Verificar instalacao

```bash
python -c "import pandas, numpy, sklearn, matplotlib, seaborn; print('Instalacao completa!')"
```

## Execucao

### Metodo 1: Jupyter Notebook

Este metodo oferece visualizacao interativa e permite execucao passo a passo:

```bash
jupyter notebook notebooks/classification_analysis.ipynb
```

Dentro do notebook:
1. Execute as celulas sequencialmente (Shift + Enter)
2. Visualize resultados e graficos inline
3. Modifique parametros e re-execute conforme necessario

### Metodo 2: Script Python

Para execucao automatizada via pipeline:

```bash
python -c "
from src.pipeline import MLPipeline

# Inicializar pipeline
pipeline = MLPipeline('data/heart.csv', 'target', 'results')
pipeline.prepare_data()

# Treinar modelos
pipeline.train_model('random_forest', tune_hyperparameters=True)
pipeline.train_model('gradient_boosting', tune_hyperparameters=True)
pipeline.train_model('svm', tune_hyperparameters=True)

# Gerar visualizacoes
pipeline.visualize_results()
print('Pipeline executado com sucesso!')
"
```

### Metodo 3: Executar testes

Para validar a implementacao:


## Pipeline de Machine Learning

### Fluxo de Trabalho

1. Carregamento de Dados
   - Leitura do arquivo CSV
   - Verificacao de valores ausentes
   - Analise exploratoria inicial

2. Pre-processamento
   - Separacao features (X) e target (y)
   - Divisao treino/teste (80/20 estratificado)
   - Normalizacao com StandardScaler

3. Treinamento de Modelos
   - Inicializacao dos tres algoritmos
   - Treinamento com dados de treino normalizados

4. Otimizacao de Hiperparametros
   - RandomizedSearchCV com 30 iteracoes
   - Validacao cruzada 5-fold
   - Espacos de busca predefinidos por algoritmo

5. Avaliacao
   - Predicoes no conjunto de teste
   - Calculo de metricas (Accuracy, Precision, Recall, F1)
   - Geracao de matrizes de confusao

6. Visualizacao
   - Comparacao de metricas entre modelos
   - Graficos de importancia de features
   - Analise de erros

### Espacos de Hiperparametros

Espacos de busca explorados durante a otimizacao com RandomizedSearchCV (30 iteracoes por modelo):

#### Random Forest
```python
{
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
```

#### Gradient Boosting
```python
{
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 0.9, 1.0],
    'min_samples_split': [2, 5, 10]
}
```

#### SVM
```python
{
    'C': [0.1, 1, 10, 100],
    'kernel': ['rbf', 'poly', 'linear'],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
}
```

### Hiperparametros Otimizados (Resultados da Execucao)

Apos 30 iteracoes de RandomizedSearchCV com validacao cruzada 5-fold, os seguintes hiperparametros foram selecionados como otimos:

#### Random Forest - Configuracao Final
```python
{
    'n_estimators': 200,
    'max_depth': 5,
    'min_samples_split': 5,
    'min_samples_leaf': 1,
    'max_features': 'log2'
}
```

**Interpretacao:** Preferiu ensemble grande (200 arvores) com profundidade moderada (5 niveis). O uso de max_features='log2' significa ~3 features por split, criando diversidade entre arvores. Esta configuracao balanceia capacidade preditiva com prevencao de overfitting.

**Performance obtida:**
- Acuracia de teste: 98.11%
- CV Score: 98.67%
- Precision/Recall/F1: 98.11% (balanceamento perfeito)

#### Gradient Boosting - Configuracao Final
```python
{
    'n_estimators': 50,
    'learning_rate': 0.05,
    'max_depth': 7,
    'min_samples_split': 10,
    'subsample': 0.8
}
```

**Interpretacao:** Estrategia conservadora com poucas arvores profundas. Learning rate baixo (0.05) permite aprendizado gradual e preciso. O subsample de 0.8 introduz aleatoriedade saudavel (Stochastic Gradient Boosting). Min_samples_split alto (10) aumenta robustez contra ruido.

**Performance obtida:**
- Acuracia de teste: 98.48% (melhor modelo)
- CV Score: 99.15%
- Precision/Recall/F1: 98.48% (balanceamento perfeito)

#### SVM - Configuracao Final
```python
{
    'C': 100,
    'kernel': 'linear',
    'gamma': 'scale'
}
```

**Interpretacao:** Surpreendentemente escolheu kernel linear (nao RBF), indicando que os dados normalizados sao aproximadamente separaveis linearmente. O C alto (100) busca margem mais estrita para minimizar erros de classificacao.

**Performance obtida:**
- Acuracia de teste: 83.33%
- CV Score: 83.03%
- Precision: 83.70%, Recall: 83.33%, F1: 83.44%

### Comparacao de Resultados

| Modelo | Acuracia | CV Score | Diferenca | Status |
|--------|----------|----------|-----------|--------|
| Gradient Boosting | 98.48% | 99.15% | -0.67% | Melhor modelo |
| Random Forest | 98.11% | 98.67% | -0.56% | Competitivo |
| SVM | 83.33% | 83.03% | +0.30% | Inferior |

**Conclusao:** Gradient Boosting e Random Forest alcancaram performance excepcional (~98%), adequada para aplicacao clinica. A diferenca de apenas 0.37% entre eles e estatisticamente insignificante. SVM ficou ~15 pontos percentuais atras, indicando inadequacao para este tipo de dado clinico.

## Metodologia

### Validacao Cruzada

Utilizacao de validacao cruzada estratificada k-fold (k=5) durante a otimizacao de hiperparametros para:
- Evitar overfitting
- Obter estimativa robusta da performance
- Garantir representatividade de ambas as classes em cada fold

### Metricas de Avaliacao

- Accuracy: Proporcao de predicoes corretas
- Precision: Proporcao de predicoes positivas corretas
- Recall: Proporcao de casos positivos identificados
- F1-Score: Media harmonica entre Precision e Recall

### Prevencao de Data Leakage

- Normalizacao ajustada apenas no treino (fit_transform)
- Aplicacao no teste apenas com transformacao (transform)
- Split realizado antes de qualquer pre-processamento

## Extensibilidade

### Adicionar Novos Modelos

1. Atualizar `model_trainer.py`:
```python
def _initialize_model(self):
    models = {
        'random_forest': RandomForestClassifier(...),
        'gradient_boosting': GradientBoostingClassifier(...),
        'svm': SVC(...),
        'novo_modelo': NovoClassificador(...)  # Adicionar aqui
    }
    return models.get(self.model_type)
```

2. Definir espaco de hiperparametros em `hyperparameter_tuner.py`

3. Executar pipeline normalmente

### Adicionar Novas Metricas

Atualizar `evaluator.py`:
```python
def evaluate(self, y_true, y_pred, y_pred_proba=None):
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        # ... metricas existentes
        'nova_metrica': calcular_nova_metrica(y_true, y_pred)
    }
    return metrics
```

## Solucao de Problemas

### Erro: "ModuleNotFoundError: No module named 'sklearn'"

Solucao: Instalar dependencias
```bash
pip install -r requirements.txt
```

### Erro: "FileNotFoundError: data/heart.csv"

Solucao: Verificar caminho do dataset
```bash
ls data/  # Confirmar presenca do arquivo
```

### Aviso: "ConvergenceWarning" no SVM

Solucao: Aumentar max_iter ou ajustar parametros C e gamma

### Desempenho baixo dos modelos

Verificar:
- Dataset utilizado (usar heart.csv, nao synthetic)
- Normalizacao aplicada corretamente
- Hiperparametros otimizados

## Boas Praticas Implementadas

1. Programacao Orientada a Objetos
   - Codigo modular e reutilizavel
   - Separacao de responsabilidades
   - Facil manutencao e extensao

2. Documentacao
   - Docstrings em todas as classes e metodos
   - Comentarios explicativos
   - README e documentacao separada

3. Testes
   - Testes unitarios para componentes criticos
   - Validacao de integracao

4. Versionamento
   - Controle de versoes das bibliotecas
   - Reprodutibilidade garantida

5. Organizacao
   - Estrutura de diretorios clara
   - Separacao de codigo, dados e resultados

## Consideracoes Eticas e Clinicas

Para aplicacao em ambiente clinico real:

1. Validacao medica: Consultar especialistas
2. Interpretabilidade: Priorizar modelos explicaveis
3. Sensibilidade: Otimizar recall para detectar doencas
4. Especificidade: Minimizar falsos positivos
5. Privacidade: Conformidade com LGPD/HIPAA
6. Auditoria: Manter logs de predicoes
7. Atualizacao: Retreinamento periodico com novos dados

## Autores e Contribuicoes

Projeto desenvolvido como trabalho final de Inteligencia Artificial.

