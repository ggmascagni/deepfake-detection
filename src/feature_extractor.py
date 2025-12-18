"""
Módulo para extração consolidada de features de todos os três métodos.

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import pandas as pd

from video_loader import VideoLoader
from landmarks import FacialLandmarkDetector
from ear import EyeAspectRatio
from jitter import LandmarkJitter
from optical_flow import OpticalFlowAnalyzer
from utils import setup_logging, save_json, create_results_structure


class FeatureExtractor:
    """
    Extrai features de um vídeo usando os três métodos de detecção.
    """
    
    def __init__(self, use_optical_flow: bool = True, 
                 smooth_landmarks: bool = True,
                 logger = None):
        """
        Inicializa o extrator de features.
        
        Args:
            use_optical_flow: Se True, inclui features de optical flow
            smooth_landmarks: Se True, suaviza landmarks entre frames
            logger: Logger para mensagens
        """
        self.use_optical_flow = use_optical_flow
        self.smooth_landmarks = smooth_landmarks
        self.logger = logger or setup_logging()
        
        # Inicializar detectores
        self.landmark_detector = FacialLandmarkDetector()
        self.ear_detector = EyeAspectRatio()
        self.jitter_detector = LandmarkJitter()
        
        if use_optical_flow:
            self.flow_analyzer = OpticalFlowAnalyzer(method='farneback')
        else:
            self.flow_analyzer = None
    
    def _smooth_landmarks_sequence(self, landmarks_sequence: List[np.ndarray],
                                   window_size: int = 5) -> List[np.ndarray]:
        """
        Suaviza landmarks usando média móvel.
        
        Args:
            landmarks_sequence: Lista de landmarks
            window_size: Tamanho da janela
            
        Returns:
            Landmarks suavizados
        """
        smoothed = []
        half_window = window_size // 2
        
        for i in range(len(landmarks_sequence)):
            start = max(0, i - half_window)
            end = min(len(landmarks_sequence), i + half_window + 1)
            
            window = [l for l in landmarks_sequence[start:end] if l is not None]
            
            if len(window) == 0:
                smoothed.append(landmarks_sequence[i])
            else:
                avg_landmarks = np.mean(window, axis=0)
                smoothed.append(avg_landmarks)
        
        return smoothed
    
    def extract_video_features(self, video_path: str, 
                              sample_rate: int = 1,
                              max_frames: Optional[int] = None) -> Dict:
        """
        Extrai todas as features de um vídeo.
        
        Args:
            video_path: Caminho do vídeo
            sample_rate: Processar a cada N frames (1 = todos)
            max_frames: Número máximo de frames a processar
            
        Returns:
            Dicionário com todas as features extraídas
        """
        self.logger.info(f"Processando: {video_path}")
        
        try:
            # Carregar vídeo
            loader = VideoLoader(video_path)
            
            # Extrair landmarks de todos os frames
            landmarks_sequence = []
            frame_sequence = []
            frame_count = 0
            
            for frame_num, frame in loader:
                # Aplicar sample rate
                if frame_num % sample_rate != 0:
                    continue
                
                # Detectar landmarks
                landmarks = self.landmark_detector.detect_landmarks(frame)
                landmarks_sequence.append(landmarks)
                frame_sequence.append(frame)
                
                frame_count += 1
                
                if max_frames and frame_count >= max_frames:
                    break
            
            loader.close()
            
            if len(landmarks_sequence) == 0:
                self.logger.warning(f"Nenhum rosto detectado em {video_path}")
                return self._get_default_features()
            
            self.logger.info(f"Landmarks detectados em {len(landmarks_sequence)}/{frame_count} frames")
            
            # Suavizar landmarks se solicitado
            if self.smooth_landmarks:
                landmarks_sequence = self._smooth_landmarks_sequence(landmarks_sequence)
            
            # Extrair features de cada método
            features = {}
            
            # 1. EAR (Eye Aspect Ratio)
            self.logger.info("Calculando EAR...")
            ear_features = self.ear_detector.process_video_landmarks(
                landmarks_sequence,
                FacialLandmarkDetector.LEFT_EYE_INDICES,
                FacialLandmarkDetector.RIGHT_EYE_INDICES
            )
            features.update({f'ear_{k}': v for k, v in ear_features.items()})
            
            # 2. Jitter
            self.logger.info("Calculando Jitter...")
            jitter_features = self.jitter_detector.process_video_landmarks(landmarks_sequence)
            features.update({f'jitter_{k}': v for k, v in jitter_features.items()})
            
            # Jitter por região
            region_indices = {
                'olhos': FacialLandmarkDetector.LEFT_EYE_INDICES + FacialLandmarkDetector.RIGHT_EYE_INDICES,
                'boca': FacialLandmarkDetector.MOUTH_INDICES,
                'nariz': [1, 2],
                'testa': FacialLandmarkDetector.LEFT_EYEBROW_INDICES + FacialLandmarkDetector.RIGHT_EYEBROW_INDICES
            }
            
            region_jitter = self.jitter_detector.compute_per_region_jitter(
                landmarks_sequence, region_indices
            )
            
            for region, region_features in region_jitter.items():
                features.update({f'jitter_{region}_{k}': v for k, v in region_features.items()})
            
            # Head movement
            head_movement = self.jitter_detector.compute_head_movement(landmarks_sequence)
            features.update({f'head_{k}': v for k, v in head_movement.items()})
            
            # Temporal coherence
            temporal_coherence = self.jitter_detector.compute_temporal_coherence(landmarks_sequence)
            features['temporal_coherence'] = temporal_coherence
            
            # 3. Optical Flow (se habilitado)
            if self.use_optical_flow and len(frame_sequence) >= 2:
                self.logger.info("Calculando Optical Flow...")
                try:
                    flow_features = self.flow_analyzer.compute_optical_flow_features(
                        frame_sequence,
                        landmarks_sequence
                    )
                    features.update({f'flow_{k}': v for k, v in flow_features.items()})
                except Exception as e:
                    self.logger.warning(f"Erro ao calcular optical flow: {e}")
                    # Adicionar features padrão
                    flow_features = {
                        'flow_magnitude_mean': 0.0,
                        'flow_magnitude_std': 0.0,
                        'flow_magnitude_max': 0.0,
                        'flow_angle_variance_mean': 0.0,
                        'flow_angle_variance_std': 0.0,
                        'face_flow_ratio_mean': 0.0,
                        'face_flow_ratio_std': 0.0,
                        'background_consistency': 0.0
                    }
                    features.update({f'flow_{k}': v for k, v in flow_features.items()})
            else:
                # Adicionar features padrão de optical flow
                default_flow = {
                    'flow_magnitude_mean': 0.0,
                    'flow_magnitude_std': 0.0,
                    'flow_magnitude_max': 0.0,
                    'flow_magnitude_percentile_95': 0.0,
                    'flow_angle_variance_mean': 0.0,
                    'flow_angle_variance_std': 0.0,
                    'face_flow_ratio_mean': 0.0,
                    'face_flow_ratio_std': 0.0,
                    'background_consistency': 0.0
                }
                features.update({f'flow_{k}': v for k, v in default_flow.items()})
            
            # Metadados do vídeo
            features['video_frames'] = len(landmarks_sequence)
            features['video_path'] = str(video_path)
            
            self.logger.info(f"Extração concluída: {len(features)} features extraídas")
            
            return features
        
        except Exception as e:
            self.logger.error(f"Erro ao processar {video_path}: {e}")
            return self._get_default_features()
    
    def _get_default_features(self) -> Dict:
        """
        Retorna dicionário com features padrão (zeros).
        
        Returns:
            Dicionário com features padrão
        """
        features = {
            'ear_mean': 0.0,
            'ear_std': 0.0,
            'ear_min': 0.0,
            'ear_max': 0.0,
            'ear_blinks_count': 0.0,
            'ear_left_ear_mean': 0.0,
            'ear_right_ear_mean': 0.0,
            'ear_left_ear_std': 0.0,
            'ear_right_ear_std': 0.0,
            'jitter_mean': 0.0,
            'jitter_std': 0.0,
            'jitter_max': 0.0,
            'jitter_min': 0.0,
            'jitter_percentile_95': 0.0,
            'jitter_percentile_99': 0.0,
            'facial_stability': 0.0,
            'temporal_coherence': 0.0,
            'head_movement_mean': 0.0,
            'head_movement_std': 0.0,
            'head_movement_max': 0.0,
            'flow_magnitude_mean': 0.0,
            'flow_magnitude_std': 0.0,
            'flow_magnitude_max': 0.0,
            'flow_magnitude_percentile_95': 0.0,
            'flow_angle_variance_mean': 0.0,
            'flow_angle_variance_std': 0.0,
            'flow_magnitude_mean': 0.0,
            'face_flow_ratio_mean': 0.0,
            'face_flow_ratio_std': 0.0,
            'background_consistency': 0.0,
            'video_frames': 0
        }
        
        return features
    
    def batch_extract_features(self, video_directory: str, 
                              label: str,
                              output_csv: str,
                              sample_rate: int = 1,
                              max_frames: Optional[int] = None) -> pd.DataFrame:
        """
        Extrai features de múltiplos vídeos e salva em CSV.
        
        Args:
            video_directory: Diretório com vídeos
            label: Label para os vídeos ('real' ou 'fake')
            output_csv: Caminho do arquivo CSV de saída
            sample_rate: Processar a cada N frames
            max_frames: Número máximo de frames por vídeo
            
        Returns:
            DataFrame com features
        """
        from pathlib import Path
        from tqdm import tqdm
        
        video_dir = Path(video_directory)
        video_files = list(video_dir.glob('*.mp4')) + list(video_dir.glob('*.avi'))
        
        self.logger.info(f"Encontrados {len(video_files)} vídeos em {video_directory}")
        
        all_features = []
        
        for video_path in tqdm(video_files, desc=f"Processando {label}s"):
            features = self.extract_video_features(
                str(video_path),
                sample_rate=sample_rate,
                max_frames=max_frames
            )
            
            features['label'] = label
            features['filename'] = video_path.name
            
            all_features.append(features)
        
        # Criar DataFrame
        df = pd.DataFrame(all_features)
        
        # Salvar
        df.to_csv(output_csv, index=False)
        self.logger.info(f"Features salvas em {output_csv}")
        
        return df
    
    def close(self) -> None:
        """Fecha os detectores."""
        self.landmark_detector.close()
        if self.flow_analyzer:
            pass  # OpticalFlowAnalyzer não tem recurso a fechar


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extrator de features")
    parser.add_argument("video_path", help="Caminho do vídeo")
    parser.add_argument("--label", default="real", help="Label (real/fake)")
    parser.add_argument("--sample-rate", type=int, default=1, help="Taxa de amostragem de frames")
    parser.add_argument("--output-json", help="Arquivo JSON de saída")
    
    args = parser.parse_args()
    
    extrator = FeatureExtractor()
    features = extrator.extract_video_features(args.video_path, sample_rate=args.sample_rate)
    features['label'] = args.label
    
    print("Features extraídas:")
    for key, value in sorted(features.items()):
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    if args.output_json:
        save_json(features, args.output_json)
        print(f"\nFeatures salvas em {args.output_json}")
    
    extrator.close()
