"""
Script para avaliação completa do pipeline.

Uso:
    python evaluate.py --features results/features.csv --model results/models/random_forest_model.pkl

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from classifier import MLClassifier
from utils import setup_logging, save_json
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc,
    classification_report
)


def get_feature_columns(df: pd.DataFrame) -> list:
    """Extrai colunas de features."""
    exclude_cols = {'label', 'filename', 'video_path', 'video_frames',
                   'threshold_pred', 'threshold_conf'}
    feature_cols = [col for col in df.columns 
                   if col not in exclude_cols and not col.startswith('ml_')]
    return feature_cols


def plot_confusion_matrix(cm, output_path):
    """Plota matriz de confusão."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    plt.title('Matriz de Confusão')
    plt.ylabel('Verdadeiro')
    plt.xlabel('Predito')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_roc_curve(y_true, y_proba, output_path):
    """Plota curva ROC."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Curva ROC')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_metrics_comparison(metrics_dict, output_path):
    """Plota comparação de métricas."""
    # Se temos um único modelo, converter para dict de dict
    if not isinstance(list(metrics_dict.values())[0], dict):
        metrics_dict = {'Modelo': metrics_dict}
    
    # Extrair métricas
    metrics_list = []
    for model_name, metrics in metrics_dict.items():
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float)):
                metrics_list.append({
                    'Modelo': model_name,
                    'Métrica': metric_name,
                    'Valor': value
                })
    
    df_metrics = pd.DataFrame(metrics_list)
    
    # Plotar
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    for ax, metric in zip(axes, ['accuracy', 'precision', 'recall', 'f1']):
        data = df_metrics[df_metrics['Métrica'] == metric]
        if not data.empty:
            sns.barplot(data=data, x='Modelo', y='Valor', ax=ax)
            ax.set_ylim([0, 1])
            ax.set_title(metric.capitalize())
            ax.set_ylabel('Score')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Avaliação do pipeline de detecção de deepfakes"
    )
    parser.add_argument('--features', '-f', required=True,
                       help='Arquivo CSV com features')
    parser.add_argument('--model', '-m', required=True,
                       help='Arquivo do modelo treinado (.pkl)')
    parser.add_argument('--output', '-o', default='results/evaluation',
                       help='Diretório de saída')
    
    args = parser.parse_args()
    
    # Setup
    logger = setup_logging()
    logger.info("=== Avaliação do Pipeline ===")
    
    # Validar arquivos
    features_path = Path(args.features)
    model_path = Path(args.model)
    
    if not features_path.exists():
        logger.error(f"Arquivo não encontrado: {features_path}")
        return 1
    
    if not model_path.exists():
        logger.error(f"Modelo não encontrado: {model_path}")
        return 1
    
    # Carregar dados
    logger.info(f"Carregando features de {features_path}")
    df = pd.read_csv(features_path)
    
    # Carregar modelo
    logger.info(f"Carregando modelo de {model_path}")
    clf = MLClassifier(logger=logger)
    clf.load_model(str(model_path))
    
    # Preparar features
    feature_cols = get_feature_columns(df)
    
    # Predizer
    logger.info("\nRealizando predições...")
    y_pred, y_proba = clf.predict_batch(df[feature_cols])
    y_true = (df['label'] == 'fake').astype(int)
    
    # Calcular métricas
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_proba)
    }
    
    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    
    # Relatório de classificação
    print("\n" + "="*50)
    print("MÉTRICAS DE DESEMPENHO")
    print("="*50)
    print(f"Acurácia:  {metrics['accuracy']:.4f}")
    print(f"Precisão:  {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    print("\nMATRIZ DE CONFUSÃO:")
    print(f"  TN: {cm[0, 0]:4d}  |  FP: {cm[0, 1]:4d}")
    print(f"  -----------|-----------")
    print(f"  FN: {cm[1, 0]:4d}  |  TP: {cm[1, 1]:4d}")
    
    print("\nRELATÓRIO DETALHADO:")
    print(classification_report(y_true, y_pred, target_names=['Real', 'Fake']))
    
    # Criar diretório de saída
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Salvar métricas
    metrics_float = {k: float(v) for k, v in metrics.items()}
    save_json(metrics_float, output_dir / 'metrics.json')
    
    # Salvar matriz de confusão
    save_json({'confusion_matrix': cm.tolist()}, 
             output_dir / 'confusion_matrix.json')
    
    # Gerar visualizações
    logger.info("\nGerando visualizações...")
    
    # Matriz de confusão
    plot_confusion_matrix(cm, output_dir / 'confusion_matrix.png')
    logger.info("✓ Matriz de confusão")
    
    # Curva ROC
    plot_roc_curve(y_true, y_proba, output_dir / 'roc_curve.png')
    logger.info("✓ Curva ROC")
    
    # Comparação de métricas
    plot_metrics_comparison(metrics, output_dir / 'metrics_comparison.png')
    logger.info("✓ Comparação de métricas")
    
    # Distribuição de probabilidades
    plt.figure(figsize=(10, 6))
    plt.hist(y_proba[y_true == 0], bins=30, alpha=0.6, label='Real')
    plt.hist(y_proba[y_true == 1], bins=30, alpha=0.6, label='Fake')
    plt.xlabel('Probabilidade de Fake')
    plt.ylabel('Frequência')
    plt.title('Distribuição de Probabilidades')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'probability_distribution.png', dpi=300)
    plt.close()
    logger.info("✓ Distribuição de probabilidades")
    
    # Salvar predições
    df['ml_pred'] = (y_pred == 1).astype(str).map({True: 'fake', False: 'real'})
    df['ml_proba'] = y_proba
    df.to_csv(output_dir / 'predictions.csv', index=False)
    logger.info("✓ Predições salvas")
    
    logger.info(f"\n=== Conclusão ===")
    logger.info(f"Resultados salvos em {output_dir}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
