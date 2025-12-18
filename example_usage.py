"""
Exemplo de uso do pipeline completo de detecção de deepfakes.

Este script demonstra como usar a biblioteca para:
1. Extrair features de um vídeo
2. Treinar um classificador
3. Fazer predições

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from feature_extractor import FeatureExtractor
from classifier import MLClassifier, ThresholdClassifier
from utils import setup_logging
import pandas as pd


def example_single_video():
    """
    Exemplo 1: Extrair features de um único vídeo.
    """
    print("\n" + "="*60)
    print("EXEMPLO 1: Extrair Features de Um Vídeo")
    print("="*60)
    
    logger = setup_logging()
    extrator = FeatureExtractor()
    
    # ⚠️ Substitua pelo caminho real do seu vídeo
    video_path = "data/raw/real/video_exemplo.mp4"
    
    try:
        print(f"\nProcessando: {video_path}")
        features = extrator.extract_video_features(video_path)
        
        print("\nFeatures Extraídas:")
        print("-" * 60)
        
        # Agrupar por método
        ear_features = {k: v for k, v in features.items() if 'ear' in k}
        jitter_features = {k: v for k, v in features.items() if 'jitter' in k or 'head' in k}
        flow_features = {k: v for k, v in features.items() if 'flow' in k}
        
        print("\n📊 EAR (Eye Aspect Ratio):")
        for k, v in ear_features.items()[:5]:
            if isinstance(v, float):
                print(f"  {k:.<40} {v:>10.4f}")
        
        print("\n📊 Jitter (Variação Temporal):")
        for k, v in jitter_features.items()[:5]:
            if isinstance(v, float):
                print(f"  {k:.<40} {v:>10.4f}")
        
        print("\n📊 Optical Flow:")
        for k, v in flow_features.items()[:5]:
            if isinstance(v, float):
                print(f"  {k:.<40} {v:>10.4f}")
        
        extrator.close()
        
    except FileNotFoundError:
        print(f"❌ Arquivo não encontrado: {video_path}")
        print("   Coloque um vídeo de teste em 'data/raw/real/'")


def example_threshold_classifier():
    """
    Exemplo 2: Usar classificador baseado em thresholds.
    """
    print("\n" + "="*60)
    print("EXEMPLO 2: Classificador Baseado em Thresholds")
    print("="*60)
    
    # Criar classificador
    clf = ThresholdClassifier()
    
    # Features de exemplo (vídeo real)
    features_real = {
        'ear_blinks_count': 15,
        'jitter_mean': 1.5,
        'temporal_coherence': 0.8,
        'background_consistency': 0.85
    }
    
    # Features de exemplo (deepfake)
    features_fake = {
        'ear_blinks_count': 2,
        'jitter_mean': 3.5,
        'temporal_coherence': 0.4,
        'background_consistency': 0.3
    }
    
    print("\nTestando Vídeo Real:")
    print("-" * 60)
    pred_real, conf_real = clf.predict(features_real)
    print(f"Predição: {pred_real.upper()}")
    print(f"Confiança: {conf_real*100:.1f}%")
    
    print("\nTestando Vídeo Deepfake:")
    print("-" * 60)
    pred_fake, conf_fake = clf.predict(features_fake)
    print(f"Predição: {pred_fake.upper()}")
    print(f"Confiança: {conf_fake*100:.1f}%")


def example_ml_classifier():
    """
    Exemplo 3: Treinar e usar classificador ML.
    """
    print("\n" + "="*60)
    print("EXEMPLO 3: Classificador de Machine Learning")
    print("="*60)
    
    logger = setup_logging()
    
    # ⚠️ Certifique-se que features.csv existe
    features_path = "results/features.csv"
    
    try:
        # Carregar features
        print(f"\nCarregando features de {features_path}")
        df = pd.read_csv(features_path)
        
        print(f"Carregado: {len(df)} amostras")
        print(f"Distribuição: {df['label'].value_counts().to_dict()}")
        
        # Preparar features
        exclude_cols = {'label', 'filename', 'video_path', 'video_frames'}
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Criar e treinar classificador
        print("\nTreinando modelo Random Forest...")
        clf = MLClassifier(model_type='random_forest', logger=logger)
        
        results = clf.train(df, feature_cols, cv_folds=5)
        
        print(f"\n✅ Treinamento Concluído!")
        print(f"Acurácia: {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f}")
        print(f"F1-score: {results['f1_mean']:.4f} ± {results['f1_std']:.4f}")
        
        # Fazer predição em novo exemplo
        print("\nFazendo predição em novo vídeo...")
        test_features = df[feature_cols].iloc[0].to_dict()
        pred_class, prob = clf.predict(test_features)
        
        print(f"Classe predita: {pred_class.upper()}")
        print(f"Probabilidade: {prob*100:.1f}%")
        
        # Salvar modelo
        print("\nSalvando modelo...")
        clf.save_model("results/models/example_model.pkl")
        
    except FileNotFoundError:
        print(f"❌ Arquivo não encontrado: {features_path}")
        print("   Execute extract_features.py primeiro para gerar features.csv")


def example_complete_pipeline():
    """
    Exemplo 4: Pipeline completo (desejável para produção).
    """
    print("\n" + "="*60)
    print("EXEMPLO 4: Pipeline Completo")
    print("="*60)
    
    logger = setup_logging()
    
    print("\n1️⃣  Inicializando Extrator...")
    extrator = FeatureExtractor(use_optical_flow=True)
    
    print("2️⃣  Extraindo features...")
    # features = extrator.extract_video_features("seu_video.mp4")
    
    print("3️⃣  Carregando dados...")
    # df = pd.read_csv("results/features.csv")
    
    print("4️⃣  Treinando classificador...")
    # clf = MLClassifier(model_type='random_forest')
    # clf.train(df, feature_cols)
    
    print("5️⃣  Fazendo predições...")
    # pred, prob = clf.predict(features)
    
    print("\n✅ Pipeline concluído!")
    
    print("\nPróximos passos:")
    print("  1. Prepare seus vídeos em data/raw/real e data/raw/fake")
    print("  2. Execute: python experiments/extract_features.py --real data/raw/real --fake data/raw/fake")
    print("  3. Execute: python experiments/train_classifier.py --features results/features.csv")
    print("  4. Execute: python experiments/evaluate.py --features results/features.csv --model results/models/random_forest_model.pkl")


if __name__ == "__main__":
    print("\n" + "🎥 "*20)
    print("PIPELINE DE DETECÇÃO DE DEEPFAKES - EXEMPLOS DE USO")
    print("🎥 "*20)
    
    # Descomente os exemplos que deseja executar:
    
    # example_single_video()
    # example_threshold_classifier()
    # example_ml_classifier()
    example_complete_pipeline()
    
    print("\n" + "="*60)
    print("Para mais informações, consulte README.md")
    print("="*60 + "\n")
