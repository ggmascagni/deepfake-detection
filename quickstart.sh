#!/bin/bash
# Script de Quick Start para o projeto de Detecção de Deepfakes
# 
# Uso: bash quickstart.sh
# Ou: ./quickstart.sh (se execute permissões)

set -e

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║     🎥 DETECÇÃO DE DEEPFAKES - QUICK START 🎥            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# 1. Verificar Python
echo "1️⃣  Verificando Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 não encontrado!"
    echo "   Instale Python 3.9+ em: https://www.python.org"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "   ✅ Python $PYTHON_VERSION encontrado"
echo ""

# 2. Criar ambiente virtual
echo "2️⃣  Criando ambiente virtual..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "   ✅ Ambiente virtual criado"
else
    echo "   ℹ️  Ambiente virtual já existe"
fi
echo ""

# 3. Ativar ambiente
echo "3️⃣  Ativando ambiente virtual..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi
echo "   ✅ Ambiente ativado"
echo ""

# 4. Instalar dependências
echo "4️⃣  Instalando dependências..."
pip install --upgrade pip setuptools wheel > /dev/null 2>&1
pip install -r requirements.txt > /dev/null 2>&1
echo "   ✅ Dependências instaladas"
echo ""

# 5. Criar estrutura de diretórios
echo "5️⃣  Criando estrutura de diretórios..."
mkdir -p data/raw/real
mkdir -p data/raw/fake
mkdir -p data/processed
mkdir -p results/tables
mkdir -p results/figures
mkdir -p results/models
echo "   ✅ Diretórios criados"
echo ""

# 6. Verificar instalação
echo "6️⃣  Verificando instalação..."
python3 -c "
import cv2
import mediapipe
import pandas
import numpy
import sklearn
print('   ✅ Todas as dependências funcionando')
" || {
    echo "   ❌ Erro ao verificar dependências"
    exit 1
}
echo ""

echo "╔════════════════════════════════════════════════════════════╗"
echo "║              ✅ SETUP CONCLUÍDO COM SUCESSO!              ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

echo "📝 Próximos passos:"
echo ""
echo "1️⃣  Prepare seus vídeos:"
echo "   • Coloque vídeos reais em: data/raw/real/"
echo "   • Coloque vídeos fake em: data/raw/fake/"
echo ""
echo "2️⃣  Extrair features:"
echo "   python experiments/extract_features.py \\"
echo "     --real data/raw/real \\"
echo "     --fake data/raw/fake \\"
echo "     --output results/features.csv"
echo ""
echo "3️⃣  Treinar classificador:"
echo "   python experiments/train_classifier.py \\"
echo "     --features results/features.csv \\"
echo "     --output results/models"
echo ""
echo "4️⃣  Avaliar modelo:"
echo "   python experiments/evaluate.py \\"
echo "     --features results/features.csv \\"
echo "     --model results/models/random_forest_model.pkl"
echo ""
echo "📚 Para mais informações: cat README.md"
echo ""
