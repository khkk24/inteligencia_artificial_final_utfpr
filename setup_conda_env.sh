#!/bin/bash

# Script de configuração do ambiente Conda para o projeto
# Projeto: Classificação de Doenças Cardíacas
# Data: 26 de outubro de 2025

echo "========================================"
echo "Configuração do Ambiente Conda"
echo "========================================"
echo ""

# Nome do ambiente
ENV_NAME="heart_disease_ml"
PYTHON_VERSION="3.10"

# Verificar se conda está instalado
if ! command -v conda &> /dev/null; then
    echo "❌ Erro: Conda não está instalado!"
    echo "Por favor, instale o Miniconda ou Anaconda primeiro:"
    echo "https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

echo "✅ Conda detectado: $(conda --version)"
echo ""

# Verificar se o ambiente já existe
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "⚠️  Ambiente '${ENV_NAME}' já existe!"
    read -p "Deseja remover e recriar? (s/n): " resposta
    if [ "$resposta" = "s" ] || [ "$resposta" = "S" ]; then
        echo "🗑️  Removendo ambiente existente..."
        conda env remove -n ${ENV_NAME} -y
    else
        echo "❌ Instalação cancelada."
        exit 0
    fi
fi

# Criar novo ambiente
echo "📦 Criando ambiente conda '${ENV_NAME}' com Python ${PYTHON_VERSION}..."
conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y

if [ $? -ne 0 ]; then
    echo "❌ Erro ao criar ambiente conda!"
    exit 1
fi

echo ""
echo "✅ Ambiente criado com sucesso!"
echo ""

# Ativar ambiente
echo "🔄 Ativando ambiente..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ${ENV_NAME}

if [ $? -ne 0 ]; then
    echo "❌ Erro ao ativar ambiente!"
    exit 1
fi

echo "✅ Ambiente ativado: ${ENV_NAME}"
echo ""

# Instalar dependências do requirements.txt
if [ -f "requirements.txt" ]; then
    echo "📚 Instalando dependências do requirements.txt..."
    pip install -r requirements.txt
    
    if [ $? -ne 0 ]; then
        echo "⚠️  Algumas dependências falharam. Tentando instalar via conda..."
        # Instalar pacotes principais via conda
        conda install -n ${ENV_NAME} pandas numpy scikit-learn matplotlib seaborn jupyter pytest -y
    fi
else
    echo "⚠️  Arquivo requirements.txt não encontrado!"
    echo "📚 Instalando dependências básicas via conda..."
    conda install -n ${ENV_NAME} \
        pandas=2.1.4 \
        numpy=1.26.2 \
        scikit-learn=1.3.2 \
        matplotlib=3.8.2 \
        seaborn=0.13.0 \
        jupyter=1.0.0 \
        pytest=7.4.3 \
        -y
fi

echo ""
echo "========================================"
echo "✅ Configuração Concluída!"
echo "========================================"
echo ""
echo "Para ativar o ambiente, execute:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "Para desativar o ambiente, execute:"
echo "  conda deactivate"
echo ""
echo "Para executar o notebook, execute:"
echo "  jupyter notebook notebooks/classification_analysis.ipynb"
echo ""
echo "Para executar os testes, execute:"
echo "  pytest tests/"
echo ""

# Mostrar informações do ambiente
echo "📋 Informações do ambiente:"
conda list -n ${ENV_NAME} | grep -E "pandas|numpy|scikit-learn|matplotlib|seaborn|jupyter|pytest"
echo ""
echo "✨ Ambiente '${ENV_NAME}' pronto para uso!"
