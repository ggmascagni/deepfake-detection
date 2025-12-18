# 🎥 Detecção de Deepfakes em Vídeos

Projeto acadêmico de **Biometria e Análise Forense Digital** que implementa e compara **três métodos leves e explicáveis** para detecção de deepfakes em vídeos.

## 🎯 Objetivo

Detectar vídeos deepfake utilizando métodos simples baseados em:

1. **EAR (Eye Aspect Ratio)** - Análise de piscadas
2. **Jitter de Landmarks** - Variação temporal de pontos faciais
3. **Optical Flow** - Inconsistências de movimento entre frames

---

## 📋 Métodos de Detecção

### 1️⃣ Eye Aspect Ratio (EAR)

Mede a razão entre as distâncias verticais e horizontais do olho:

$$\text{EAR} = \frac{||\mathbf{p_2} - \mathbf{p_6}|| + ||\mathbf{p_3} - \mathbf{p_5}||}{2 \cdot ||\mathbf{p_1} - \mathbf{p_4}||}$$

**Features extraídas:**
- EAR médio, desvio padrão, mínimo, máximo
- Número de piscadas por minuto
- EAR do olho esquerdo vs direito

**Intuição:** Deepfakes apresentam piscadas anormais ou instáveis.

### 2️⃣ Jitter de Landmarks Faciais

Mede a variação da posição dos 468 pontos faciais entre frames consecutivos.

**Features extraídas:**
- Jitter médio, desvio padrão, máximo
- Jitter por região (olhos, boca, nariz, testa)
- Estabilidade facial
- Coerência temporal
- Movimento de cabeça

**Intuição:** Rosto real move-se suavemente; deepfake "pula" entre posições.

### 3️⃣ Optical Flow (Fluxo Óptico)

Calcula movimento de pixels entre frames usando algoritmo Farneback.

**Features extraídas:**
- Magnitude média e desvio padrão do fluxo
- Variância angular
- Razão movimento rosto/fundo
- Consistência de fundo

**Intuição:** Deepfakes têm movimento inconsistente entre rosto e fundo.

---

## 🏗️ Arquitetura do Projeto

```
deepfake-detection/
│
├── data/
│   ├── raw/
│   │   ├── real/         # Vídeos reais
│   │   └── fake/         # Vídeos deepfake
│   └── processed/        # Features extraídas
│
├── src/
│   ├── utils.py              # Funções auxiliares
│   ├── video_loader.py       # Leitura de vídeos
│   ├── landmarks.py          # MediaPipe Face Mesh
│   ├── ear.py                # Eye Aspect Ratio
│   ├── jitter.py             # Análise de jitter
│   ├── optical_flow.py       # Optical flow
│   ├── feature_extractor.py  # Consolidação de features
│   └── classifier.py         # Classificadores
│
├── experiments/
│   ├── extract_features.py   # Extração de features
│   ├── train_classifier.py   # Treinamento
│   └── evaluate.py           # Avaliação
│
├── results/
│   ├── tables/       # Métricas em CSV/JSON
│   ├── figures/      # Gráficos e visualizações
│   ├── features.csv  # Features extraídas
│   └── models/       # Modelos treinados
│
├── requirements.txt
└── README.md
```

---

## 📦 Instalação

### Pré-requisitos
- Python 3.9 ou superior
- pip ou conda

### Setup

1. **Clone ou extraia o projeto:**
```bash
cd deepfake-detection
```

2. **Crie um ambiente virtual (recomendado):**
```bash
# Com venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Ou com conda
conda create -n deepfake python=3.10
conda activate deepfake
```

3. **Instale as dependências:**
```bash
pip install -r requirements.txt
```

---

## 🚀 Como Usar

### 1. Preparar Dados

Organize seus vídeos assim:

```
data/raw/
├── real/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
└── fake/
    ├── deepfake1.mp4
    ├── deepfake2.mp4
    └── ...
```

### 2. Extrair Features

```bash
cd experiments

python extract_features.py \
    --real ../data/raw/real \
    --fake ../data/raw/fake \
    --output ../results/features.csv \
    --sample-rate 1 \
    --max-frames 500
```

**Opções:**
- `--sample-rate`: Processar a cada N frames (padrão: 1)
- `--max-frames`: Limitar frames por vídeo
- `--no-optical-flow`: Mais rápido, sem optical flow

**Saída:** `results/features.csv` com todas as features

### 3. Treinar Classificador

```bash
python train_classifier.py \
    --features ../results/features.csv \
    --output ../results/models \
    --cv-folds 5 \
    --model-type random_forest \
    --test-threshold
```

**Opções:**
- `--model-type`: `random_forest` (padrão) ou `svm`
- `--cv-folds`: Folds para validação cruzada
- `--test-threshold`: Testar também classificador de threshold

**Saída:**
- Modelo treinado: `results/models/random_forest_model.pkl`
- Métricas CV: `results/models/random_forest_cv_results.json`
- Importância features: `results/models/feature_importance.png` (Random Forest)

### 4. Avaliar Modelo

```bash
python evaluate.py \
    --features ../results/features.csv \
    --model ../results/models/random_forest_model.pkl \
    --output ../results/evaluation
```

**Saída:**
- Métricas: `results/evaluation/metrics.json`
- Matriz confusão: `results/evaluation/confusion_matrix.png`
- Curva ROC: `results/evaluation/roc_curve.png`
- Predições: `results/evaluation/predictions.csv`
- Visualizações adicionais

---

## 📊 Resultados Esperados

### Métricas de Desempenho

O pipeline avalia os modelos usando:

- **Acurácia**: Taxa geral de acerto
- **Precisão**: Dentre os preditos como fake, quantos são realmente fake
- **Recall (Sensibilidade)**: Dentre os fakes, quantos foram detectados
- **F1-score**: Média harmônica entre precisão e recall
- **ROC-AUC**: Área sob a curva ROC

### Matriz de Confusão

```
              Predito
         Real  Fake
Real     TN    FP
Fake     FN    TP
```

### Visualizações

1. **Matriz de Confusão**: Heatmap com contagens
2. **Curva ROC**: Trade-off entre taxa de verdadeiros positivos e falsos positivos
3. **Distribuição de Probabilidades**: Histogramas por classe
4. **Importância de Features**: Top 20 features mais importantes (Random Forest)

---

## 📈 Comparação de Métodos

### Comparação Individual

Cada método é avaliado individualmente:

| Método | Explicabilidade | Velocidade | Acurácia Esperada |
|--------|-----------------|-----------|-------------------|
| EAR | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| Jitter | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| Optical Flow | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Combinado (ML)** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

### Classificadores Implementados

1. **Threshold Classifier**: Votação majoritária dos 3 métodos
2. **Random Forest**: Modelo ensemble com importância de features
3. **SVM**: Máquina de vetores suporte com kernel RBF

---

## 🔧 Configuração Avançada

### Ajustar Thresholds (Threshold Classifier)

Edite os thresholds em `src/classifier.py`:

```python
self.thresholds = {
    'ear': {
        'blinks_count_threshold': 5,  # Piscadas
    },
    'jitter': {
        'jitter_mean_threshold': 2.0,  # Variação
        'temporal_coherence_threshold': 0.6,  # Coerência
    },
    'flow': {
        'background_consistency_threshold': 0.5  # Consistência
    }
}
```

### Tune de Hyperparâmetros

Modifique hyperparâmetros em `src/classifier.py`:

```python
# Random Forest
RandomForestClassifier(
    n_estimators=100,      # Número de árvores
    max_depth=15,          # Profundidade máxima
    min_samples_split=5,   # Mínimo de amostras para split
    min_samples_leaf=2     # Mínimo de amostras em folha
)

# SVM
SVC(
    kernel='rbf',          # rbf, linear, poly, sigmoid
    C=1.0,                 # Regularização
    gamma='scale'          # Kernel coefficient
)
```

### Processamento Mais Rápido

```bash
# Processar apenas alguns frames
python extract_features.py \
    --real ../data/raw/real \
    --fake ../data/raw/fake \
    --output ../results/features_fast.csv \
    --sample-rate 2 \
    --max-frames 250 \
    --no-optical-flow
```

---

## 📚 Referências Bibliográficas

### Métodos de Detecção

1. **EAR (Eye Aspect Ratio)**
   - Tereza, S. M., et al. "Real-time eye gaze tracking by detecting corneal reflections." *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*. 2015.

2. **Jitter / Temporal Consistency**
   - Rossler, A., et al. "FaceForensics++: Learning to detect manipulated facial images." *Proceedings of the IEEE/CVF International Conference on Computer Vision*. 2019.
   - Li, Y., et al. "In Ictu Oculi: Exposing AI Created Fake Videos by Detecting Eye Blinking." *IEEE International Workshop on Information Forensics and Security*. 2018.

3. **Optical Flow**
   - Farnebäck, G. "Two-frame motion estimation based on polynomial expansion." *Scandinavian Conference on Image Analysis*. Springer. 2003.
   - Afchar, D., et al. "MesoNet: a compact facial video forgery detection network." *IEEE International Workshop on Information Forensics and Security*. 2018.

### Datasets Públicos

- **FaceForensics++**: https://github.com/ondyari/FaceForensics
- **Deepfake Detection Challenge**: https://www.kaggle.com/c/deepfake-detection-challenge
- **DFDC (Deepfake Detection Challenge)**: https://deepfake-detection-challenge.ai/

---

## 🔬 Detalhes Técnicos

### Detecção de Landmarks

Usa **MediaPipe Face Mesh** para detectar 468 pontos faciais em tempo real:
- Contorno do rosto
- Olhos, sobrancelhas, boca
- Nariz, mandíbula
- Íris e pupilas

### Extração de Features

Cada vídeo resulta em **~60 features** consolidadas:
- 9 features de EAR
- 15+ features de Jitter
- 9 features de Optical Flow
- Metadados do vídeo

### Normalização

Features são normalizadas usando `StandardScaler` antes do treinamento ML:

$$\mathbf{x}_{scaled} = \frac{\mathbf{x} - \mu}{\sigma}$$

### Validação Cruzada

Estratificada (StratifiedKFold) com 5 folds para garantir distribuição equilibrada.

---

## 🐛 Troubleshooting

### Erro: `No module named mediapipe`

```bash
pip install mediapipe --upgrade
```

### Erro: `No faces detected`

- Certifique-se que há faces visíveis nos vídeos
- Tente reduzir `sample_rate` ou aumentar `max_frames`
- Verifique qualidade e resolução dos vídeos

### Lentidão na Extração

- Use `--no-optical-flow` para desabilitar optical flow
- Aumente `--sample-rate` (ex: 2 = processar a cada 2 frames)
- Reduza `--max-frames`
- Use GPU (OpenCV com CUDA, se disponível)

### Memory Error

- Reduza `--max-frames`
- Processe vídeos em lotes separados
- Reduza tamanho de batch ou features

---

## 📝 Notas Acadêmicas

### Restrições Implementadas

✅ **Código original** - Implementado do zero, sem cópia externa
✅ **Explicabilidade** - Métodos simples e compreensíveis
✅ **Sem deep learning** - Apenas métodos leves e clássicos
✅ **Reprodutibilidade** - Seeds fixos (random_state=42)
✅ **Documentação** - Comentários e docstrings extensivos

### Melhorias Futuras

- [ ] Otimização de hyperparâmetros (GridSearchCV)
- [ ] Análise de importância por método
- [ ] Calibração de probabilidades
- [ ] Análise de ROI dinâmico
- [ ] Suporte a GPU (CUDA)
- [ ] API web com Flask/FastAPI
- [ ] Interface gráfica com Tkinter/PyQt

---

## 📄 Licença

Este projeto é fornecido para fins acadêmicos e educacionais.

---

## 👨‍💼 Autor

**Projeto Acadêmico**  
Curso: Biometria e Análise Forense Digital  
Instituição: UNIFESP  
Data: 2025

---

## 📞 Suporte

Para dúvidas ou sugestões:
1. Verifique a seção Troubleshooting
2. Analise os logs em `deepfake_detection.log`
3. Consulte a documentação do código-fonte

---

**Última atualização:** Dezembro 2025
