@echo off
REM Script de Quick Start para Windows
REM Detecção de Deepfakes em Vídeos
REM 
REM Uso: quickstart.bat

setlocal enabledelayedexpansion

echo.
echo ╔════════════════════════════════════════════════════════════╗
echo ║     🎥 DETECÇÃO DE DEEPFAKES - QUICK START 🎥            ║
echo ╚════════════════════════════════════════════════════════════╝
echo.

REM 1. Verificar Python
echo 1️⃣  Verificando Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python não encontrado!
    echo    Instale Python 3.9+ em: https://www.python.org
    pause
    exit /b 1
)
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo    ✅ Python %PYTHON_VERSION% encontrado
echo.

REM 2. Criar ambiente virtual
echo 2️⃣  Criando ambiente virtual...
if not exist "venv" (
    python -m venv venv
    echo    ✅ Ambiente virtual criado
) else (
    echo    ℹ️  Ambiente virtual já existe
)
echo.

REM 3. Ativar ambiente
echo 3️⃣  Ativando ambiente virtual...
call venv\Scripts\activate.bat
echo    ✅ Ambiente ativado
echo.

REM 4. Instalar dependências
echo 4️⃣  Instalando dependências...
python -m pip install --upgrade pip setuptools wheel >nul 2>&1
pip install -r requirements.txt >nul 2>&1
echo    ✅ Dependências instaladas
echo.

REM 5. Criar estrutura de diretórios
echo 5️⃣  Criando estrutura de diretórios...
if not exist "data\raw\real" mkdir data\raw\real
if not exist "data\raw\fake" mkdir data\raw\fake
if not exist "data\processed" mkdir data\processed
if not exist "results\tables" mkdir results\tables
if not exist "results\figures" mkdir results\figures
if not exist "results\models" mkdir results\models
echo    ✅ Diretórios criados
echo.

REM 6. Verificar instalação
echo 6️⃣  Verificando instalação...
python -c "import cv2, mediapipe, pandas, numpy, sklearn; print('   ✅ Todas as dependências funcionando')" 2>nul
if errorlevel 1 (
    echo    ❌ Erro ao verificar dependências
    pause
    exit /b 1
)
echo.

echo ╔════════════════════════════════════════════════════════════╗
echo ║              ✅ SETUP CONCLUÍDO COM SUCESSO!              ║
echo ╚════════════════════════════════════════════════════════════╝
echo.

echo 📝 Próximos passos:
echo.
echo 1️⃣  Prepare seus vídeos:
echo    • Coloque vídeos reais em: data\raw\real\
echo    • Coloque vídeos fake em: data\raw\fake\
echo.
echo 2️⃣  Extrair features:
echo    python experiments\extract_features.py ^
echo      --real data\raw\real ^
echo      --fake data\raw\fake ^
echo      --output results\features.csv
echo.
echo 3️⃣  Treinar classificador:
echo    python experiments\train_classifier.py ^
echo      --features results\features.csv ^
echo      --output results\models
echo.
echo 4️⃣  Avaliar modelo:
echo    python experiments\evaluate.py ^
echo      --features results\features.csv ^
echo      --model results\models\random_forest_model.pkl
echo.
echo 📚 Para mais informações: type README.md
echo.

pause
