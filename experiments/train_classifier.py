"""
Script para treinar classificadores.

Uso:
    python train_classifier.py --features results/features.csv --output results/models

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from classifier import MLClassifier, ThresholdClassifier
from utils import setup_logging, save_json
import matplotlib.pyplot as plt
import seaborn as sns


def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Extrai colunas de features (exclui label e metadados).
    
    Args:
        df: DataFrame
        
    Returns:
        Lista de colunas de features
    """
    exclude_cols = {'label', 'filename', 'video_path', 'video_frames'}
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


def plot_feature_importance(clf: MLClassifier, output_path: Path) -> None:
    """
    Plota importância das features.
    
    Args:
        clf: Classificador ML
        output_path: Caminho para salvar figura
    """
    try:
        importance_df = clf.get_feature_importance()
        
        # Top 20
        top_20 = importance_df.head(20)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(data=top_20, x='importance', y='feature')
        plt.title('Importância das Features (Top 20)')
        plt.xlabel('Importância')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        
    except Exception as e:
        print(f"Erro ao plotar importância: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Treinador de classificadores para detecção de deepfakes"
    )
    parser.add_argument('--features', '-f', required=True,
                       help='Arquivo CSV com features extraídas')
    parser.add_argument('--output', '-o', default='results/models',
                       help='Diretório de saída')
    parser.add_argument('--cv-folds', type=int, default=5,
                       help='Número de folds para CV (padrão: 5)')
    parser.add_argument('--model-type', choices=['random_forest', 'svm'],
                       default='random_forest',
                       help='Tipo de modelo')
    parser.add_argument('--test-threshold', action='store_true',
                       help='Testar classificador de threshold')
    
    args = parser.parse_args()
    
    # Setup
    logger = setup_logging()
    logger.info("=== Treinamento de Classificadores ===")
    
    # Validar arquivo
    features_path = Path(args.features)
    if not features_path.exists():
        logger.error(f"Arquivo não encontrado: {features_path}")
        return 1
    
    # Carregar features
    logger.info(f"Carregando features de {features_path}")
    df = pd.read_csv(features_path)
    
    logger.info(f"Carregado: {len(df)} amostras, {len(df.columns)} colunas")
    
    # Obter feature columns
    feature_cols = get_feature_columns(df)
    logger.info(f"Features a usar: {len(feature_cols)}")
    
    # Criar diretório de saída
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Testar Threshold Classifier
    if args.test_threshold:
        logger.info("\n=== Threshold Classifier ===")
        
        threshold_clf = ThresholdClassifier(logger=logger)
        
        # Predizer todas as amostras
        predictions = []
        confidences = []
        
        for _, row in df.iterrows():
            features_dict = row[feature_cols].to_dict()
            pred, conf = threshold_clf.predict(features_dict)
            predictions.append(pred)
            confidences.append(conf)
        
        df['threshold_pred'] = predictions
        df['threshold_conf'] = confidences
        
        # Calcular métricas
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        y_true = (df['label'] == 'fake').astype(int)
        y_pred = (df['threshold_pred'] == 'fake').astype(int)
        
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0))
        }
        
        logger.info(f"Acurácia: {metrics['accuracy']:.4f}")
        logger.info(f"Precisão: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1-score: {metrics['f1']:.4f}")
        
        # Salvar resultados
        save_json(metrics, output_dir / 'threshold_metrics.json')
    
    # 2. Treinar ML Classifier
    logger.info(f"\n=== ML Classifier ({args.model_type}) ===")
    
    ml_clf = MLClassifier(model_type=args.model_type, logger=logger)
    
    # Treinar
    cv_results = ml_clf.train(df, feature_cols, cv_folds=args.cv_folds)
    
    # Salvar resultados
    save_json(cv_results, output_dir / f'{args.model_type}_cv_results.json')
    
    # Salvar modelo
    model_path = output_dir / f'{args.model_type}_model.pkl'
    ml_clf.save_model(str(model_path))
    
    # Plotar importância (se Random Forest)
    if args.model_type == 'random_forest':
        logger.info("Plotando importância das features...")
        plot_path = output_dir / 'feature_importance.png'
        plot_feature_importance(ml_clf, plot_path)
        logger.info(f"Figura salva em {plot_path}")
    
    # Teste em todas as amostras
    logger.info("\n=== Avaliação no Conjunto Completo ===")
    
    y_pred, y_proba = ml_clf.predict_batch(df[feature_cols])
    y_true = (df['label'] == 'fake').astype(int)
    
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix
    )
    
    metrics_full = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, y_proba))
    }
    
    logger.info(f"Acurácia: {metrics_full['accuracy']:.4f}")
    logger.info(f"Precisão: {metrics_full['precision']:.4f}")
    logger.info(f"Recall: {metrics_full['recall']:.4f}")
    logger.info(f"F1-score: {metrics_full['f1']:.4f}")
    logger.info(f"ROC-AUC: {metrics_full['roc_auc']:.4f}")
    
    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    logger.info(f"\nMatriz de Confusão:")
    logger.info(f"  TN: {cm[0, 0]}, FP: {cm[0, 1]}")
    logger.info(f"  FN: {cm[1, 0]}, TP: {cm[1, 1]}")
    
    # Salvar resultados
    save_json(metrics_full, output_dir / f'{args.model_type}_full_metrics.json')
    
    logger.info(f"\n=== Conclusão ===")
    logger.info(f"Modelos e resultados salvos em {output_dir}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
