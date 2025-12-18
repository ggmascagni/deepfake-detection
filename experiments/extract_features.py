"""
Script para extração de features de vídeos.

Uso:
    python extract_features.py --real data/raw/real --fake data/raw/fake --output results/features.csv

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import argparse
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from feature_extractor import FeatureExtractor
from utils import setup_logging
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Extrator de features para detecção de deepfakes"
    )
    parser.add_argument('--real', required=True, help='Diretório com vídeos reais')
    parser.add_argument('--fake', required=True, help='Diretório com vídeos fake')
    parser.add_argument('--output', '-o', default='results/features.csv', 
                       help='Arquivo CSV de saída')
    parser.add_argument('--sample-rate', type=int, default=1,
                       help='Taxa de amostragem de frames (padrão: 1)')
    parser.add_argument('--max-frames', type=int, default=None,
                       help='Número máximo de frames por vídeo (padrão: todos)')
    parser.add_argument('--no-optical-flow', action='store_true',
                       help='Desabilitar cálculo de optical flow (mais rápido)')
    
    args = parser.parse_args()
    
    # Setup
    logger = setup_logging()
    logger.info("=== Extração de Features ===")
    
    # Validar diretórios
    real_dir = Path(args.real)
    fake_dir = Path(args.fake)
    
    if not real_dir.exists():
        logger.error(f"Diretório não encontrado: {real_dir}")
        return 1
    
    if not fake_dir.exists():
        logger.error(f"Diretório não encontrado: {fake_dir}")
        return 1
    
    # Criar extrator
    extrator = FeatureExtractor(
        use_optical_flow=not args.no_optical_flow,
        logger=logger
    )
    
    # Extrair features
    logger.info("\n--- Processando vídeos reais ---")
    df_real = extrator.batch_extract_features(
        str(real_dir),
        label='real',
        output_csv=None,
        sample_rate=args.sample_rate,
        max_frames=args.max_frames
    )
    
    logger.info("\n--- Processando vídeos fake ---")
    df_fake = extrator.batch_extract_features(
        str(fake_dir),
        label='fake',
        output_csv=None,
        sample_rate=args.sample_rate,
        max_frames=args.max_frames
    )
    
    # Consolidar
    df_combined = pd.concat([df_real, df_fake], ignore_index=True)
    
    # Salvar
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_combined.to_csv(output_path, index=False)
    
    logger.info(f"\n=== Conclusão ===")
    logger.info(f"Total de vídeos: {len(df_combined)}")
    logger.info(f"  Reais: {len(df_real)}")
    logger.info(f"  Fakes: {len(df_fake)}")
    logger.info(f"Features salvas em: {output_path}")
    
    # Estatísticas
    logger.info("\n=== Estatísticas das Features ===")
    logger.info(df_combined.describe())
    
    extrator.close()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
