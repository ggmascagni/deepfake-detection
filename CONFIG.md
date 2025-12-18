# Configuração do Projeto de Detecção de Deepfakes

## Diretórios

```
INPUT_REAL_DIR=data/raw/real
INPUT_FAKE_DIR=data/raw/fake
OUTPUT_FEATURES_CSV=results/features.csv
OUTPUT_MODELS_DIR=results/models
OUTPUT_EVALUATION_DIR=results/evaluation
```

## Parâmetros de Extração de Features

```
# Taxa de amostragem de frames (1 = todos, 2 = a cada 2 frames, etc)
SAMPLE_RATE=1

# Número máximo de frames por vídeo (None = ilimitado)
MAX_FRAMES=None

# Habilitar cálculo de Optical Flow (mais lento, mais acurado)
USE_OPTICAL_FLOW=True

# Suavizar landmarks entre frames
SMOOTH_LANDMARKS=True
```

## Parâmetros de Treinamento

```
# Tipo de modelo: random_forest, svm
MODEL_TYPE=random_forest

# Número de folds para validação cruzada
CV_FOLDS=5

# Testar também classificador de threshold
TEST_THRESHOLD=True

# Random seed para reprodutibilidade
RANDOM_STATE=42
```

## Hyperparâmetros - Random Forest

```
n_estimators=100          # Número de árvores
max_depth=15              # Profundidade máxima
min_samples_split=5       # Mínimo de amostras para split
min_samples_leaf=2        # Mínimo de amostras em folha
random_state=42
n_jobs=-1                 # Usar todos os cores
```

## Hyperparâmetros - SVM

```
kernel=rbf                # rbf, linear, poly, sigmoid
C=1.0                     # Regularização
gamma=scale               # Kernel coefficient
probability=True
random_state=42
```

## Thresholds - Classificador Threshold-based

```
# EAR
EAR_BLINKS_THRESHOLD=5        # Piscadas mínimas (< = fake)

# Jitter
JITTER_MEAN_THRESHOLD=2.0     # Variação máxima (> = fake)
TEMPORAL_COHERENCE_THRESHOLD=0.6  # Coerência mínima (< = fake)

# Optical Flow
BG_CONSISTENCY_THRESHOLD=0.5   # Consistência mínima (< = fake)
```

## Índices de Landmarks Importantes

```
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
MOUTH_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146]
FACE_OUTLINE_INDICES = list(range(0, 17))
NOSE_TIP_INDEX = 1
NOSE_BASE_INDEX = 2
```

## Features Extraídas por Método

### EAR (9 features)
- ear_mean, ear_std, ear_min, ear_max
- ear_blinks_count
- ear_left_ear_mean, ear_left_ear_std
- ear_right_ear_mean, ear_right_ear_std

### Jitter (15+ features)
- jitter_mean, jitter_std, jitter_max, jitter_min, jitter_percentile_95, jitter_percentile_99
- facial_stability
- jitter_olhos_mean, jitter_olhos_std, jitter_olhos_max
- jitter_boca_mean, jitter_boca_std, jitter_boca_max
- jitter_nariz_mean, jitter_nariz_std, jitter_nariz_max
- jitter_testa_mean, jitter_testa_std, jitter_testa_max
- head_movement_mean, head_movement_std, head_movement_max
- temporal_coherence

### Optical Flow (9 features)
- flow_magnitude_mean, flow_magnitude_std, flow_magnitude_max
- flow_magnitude_percentile_95
- flow_angle_variance_mean, flow_angle_variance_std
- face_flow_ratio_mean, face_flow_ratio_std
- background_consistency

## Logging

```
LOG_LEVEL=DEBUG
LOG_FILE=deepfake_detection.log
LOG_FORMAT=%(asctime)s - %(name)s - %(levelname)s - %(message)s
```

## Recursos Computacionais Esperados

```
CPU: ~4+ cores recomendados
RAM: ~4GB mínimo, 8GB+ recomendado
Disk: ~2GB para dataset pequeno

Tempo esperado (por vídeo de 30s @ 30fps):
  - Landmark detection: 30-60s
  - EAR: 5-10s
  - Jitter: 10-20s
  - Optical Flow: 30-60s
  - Total: 1-2 minutos
```

## Datasets de Teste Recomendados

1. **FaceForensics++**: https://github.com/ondyari/FaceForensics
2. **Deepfake Detection Challenge**: https://www.kaggle.com/c/deepfake-detection-challenge
3. **DFDC**: https://deepfake-detection-challenge.ai/

## Versões de Dependências Testadas

```
numpy==1.24.3
pandas==2.0.3
opencv-python==4.8.0.76
mediapipe==0.10.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
tqdm==4.65.0
scipy==1.11.2
```
