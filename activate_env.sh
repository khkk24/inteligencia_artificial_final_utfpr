#!/bin/bash

# Script rápido para ativar o ambiente conda
# Uso: source activate_env.sh

ENV_NAME="heart_disease_ml"

# Verificar se conda está disponível
if ! command -v conda &> /dev/null; then
    echo "❌ Erro: Conda não encontrado!"
    exit 1
fi

# Configurar conda para o shell atual
source "$(conda info --base)/etc/profile.d/conda.sh"

# Verificar se o ambiente existe
if ! conda env list | grep -q "^${ENV_NAME} "; then
    echo "❌ Ambiente '${ENV_NAME}' não encontrado!"
    echo "Execute primeiro: ./setup_conda_env.sh"
    exit 1
fi

# Ativar ambiente
conda activate ${ENV_NAME}

if [ $? -eq 0 ]; then
    echo "✅ Ambiente '${ENV_NAME}' ativado!"
    echo ""
    echo "Python: $(python --version)"
    echo "Localização: $(which python)"
    echo ""
    echo "Para desativar: conda deactivate"
else
    echo "❌ Erro ao ativar ambiente!"
    exit 1
fi
