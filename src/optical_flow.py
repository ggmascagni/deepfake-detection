"""
Módulo para cálculo de Optical Flow para detecção de deepfakes.

Optical Flow mede movimento de pixels entre frames consecutivos.
Deepfakes geralmente têm artefatos no fluxo óptico da região facial.

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple


class OpticalFlowAnalyzer:
    """
    Analisador de Optical Flow para detecção de anomalias de movimento.
    
    Usa algoritmo Farneback (padrão) ou Lucas-Kanade.
    """
    
    def __init__(self, method: str = 'farneback'):
        """
        Inicializa o analisador de optical flow.
        
        Args:
            method: 'farneback' ou 'lucas_kanade'
        """
        if method not in ['farneback', 'lucas_kanade']:
            raise ValueError("método deve ser 'farneback' ou 'lucas_kanade'")
        
        self.method = method
    
    def _compute_optical_flow_farneback(self, frame1: np.ndarray, 
                                       frame2: np.ndarray) -> np.ndarray:
        """
        Calcula optical flow usando algoritmo Farneback.
        
        Args:
            frame1: Frame anterior (escala de cinza)
            frame2: Frame atual (escala de cinza)
            
        Returns:
            Mapa de fluxo óptico
        """
        # Converter para escala de cinza se necessário
        if len(frame1.shape) == 3:
            frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        if len(frame2.shape) == 3:
            frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Calcular optical flow
        flow = cv2.calcOpticalFlowFarneback(
            frame1, frame2,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            n8=1,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        return flow
    
    def _compute_optical_flow_lucas_kanade(self, frame1: np.ndarray,
                                          frame2: np.ndarray,
                                          landmarks: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Calcula optical flow usando Lucas-Kanade.
        
        Args:
            frame1: Frame anterior (escala de cinza)
            frame2: Frame atual (escala de cinza)
            landmarks: Pontos de interesse opcionais
            
        Returns:
            Fluxo óptico nos pontos de interesse
        """
        if len(frame1.shape) == 3:
            frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        if len(frame2.shape) == 3:
            frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        if landmarks is None:
            # Detectar cantos para rastrear
            landmarks = cv2.goodFeaturesToTrack(
                frame1, maxCorners=100, qualityLevel=0.01, minDistance=10
            )
        
        if landmarks is None:
            return np.array([])
        
        # Calcular optical flow
        flow, status, error = cv2.calcOpticalFlowPyrLK(
            frame1, frame2, landmarks,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        return flow if flow is not None else np.array([])
    
    def _get_face_region_mask(self, frame: np.ndarray, 
                             landmarks: np.ndarray) -> np.ndarray:
        """
        Cria máscara da região facial.
        
        Args:
            frame: Frame original
            landmarks: Landmarks faciais (468, 2)
            
        Returns:
            Máscara binária
        """
        height, width = frame.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        
        # Usar contorno facial para criar máscara
        face_outline = landmarks[list(range(17))]  # Primeiros 17 pontos = contorno
        
        # Converter para inteiros
        pts = np.array(face_outline, dtype=np.int32)
        
        # Preencher máscara
        cv2.polylines(mask, [pts], True, 255, 2)
        cv2.fillPoly(mask, [pts], 255)
        
        return mask
    
    def _get_background_region(self, frame: np.ndarray,
                              landmarks: np.ndarray) -> np.ndarray:
        """
        Cria máscara da região de fundo próximo ao rosto.
        
        Args:
            frame: Frame original
            landmarks: Landmarks faciais
            
        Returns:
            Máscara binária do fundo
        """
        height, width = frame.shape[:2]
        
        # Máscara completa
        full_mask = np.ones((height, width), dtype=np.uint8) * 255
        
        # Criar máscara facial expandida
        face_outline = landmarks[list(range(17))]
        
        # Expandir contorno para ter zona de segurança
        face_outline = face_outline.astype(np.float32)
        center = np.mean(face_outline, axis=0)
        
        # Expandir 20%
        expanded_outline = center + (face_outline - center) * 1.2
        expanded_outline = np.array(expanded_outline, dtype=np.int32)
        
        # Remover rosto da máscara completa
        cv2.fillPoly(full_mask, [expanded_outline], 0)
        
        return full_mask
    
    def compute_optical_flow_features(self, frame_sequence: List[np.ndarray],
                                     landmarks_sequence: List[np.ndarray]) -> Dict:
        """
        Calcula features de optical flow para uma sequência de frames.
        
        Args:
            frame_sequence: Lista de frames
            landmarks_sequence: Lista de landmarks correspondentes
            
        Returns:
            Dicionário com features de optical flow
        """
        if len(frame_sequence) < 2:
            return {
                'flow_magnitude_mean': 0.0,
                'flow_magnitude_std': 0.0,
                'flow_magnitude_max': 0.0,
                'flow_angle_variance': 0.0,
                'face_flow_ratio': 0.0,
                'background_consistency': 0.0
            }
        
        magnitudes = []
        angles = []
        face_background_ratios = []
        
        # Processar pares consecutivos de frames
        for i in range(len(frame_sequence) - 1):
            frame1 = frame_sequence[i]
            frame2 = frame_sequence[i + 1]
            landmarks = landmarks_sequence[i]
            
            if frame1 is None or frame2 is None or landmarks is None:
                continue
            
            # Calcular optical flow
            if self.method == 'farneback':
                flow = self._compute_optical_flow_farneback(frame1, frame2)
            else:
                flow = self._compute_optical_flow_lucas_kanade(frame1, frame2)
            
            if flow is None or flow.size == 0:
                continue
            
            # Calcular magnitude e ângulo
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            # Máscaras
            face_mask = self._get_face_region_mask(frame1, landmarks)
            bg_mask = self._get_background_region(frame1, landmarks)
            
            # Magnitude média global
            magnitudes.append(np.mean(mag))
            
            # Variância angular
            angles.append(np.var(ang))
            
            # Razão movimento face/fundo
            face_flow = np.mean(mag[face_mask == 255]) if np.sum(face_mask) > 0 else 0
            bg_flow = np.mean(mag[bg_mask == 255]) if np.sum(bg_mask) > 0 else 0
            
            if bg_flow > 0:
                ratio = face_flow / (bg_flow + 1e-6)
            else:
                ratio = 1.0
            
            face_background_ratios.append(ratio)
        
        if len(magnitudes) == 0:
            return {
                'flow_magnitude_mean': 0.0,
                'flow_magnitude_std': 0.0,
                'flow_magnitude_max': 0.0,
                'flow_angle_variance': 0.0,
                'face_flow_ratio': 0.0,
                'background_consistency': 0.0
            }
        
        magnitudes = np.array(magnitudes)
        angles = np.array(angles)
        face_background_ratios = np.array(face_background_ratios)
        
        # Consistência de fundo = (1 - variância)
        background_consistency = 1.0 / (1.0 + np.var(face_background_ratios))
        
        features = {
            'flow_magnitude_mean': float(np.mean(magnitudes)),
            'flow_magnitude_std': float(np.std(magnitudes)),
            'flow_magnitude_max': float(np.max(magnitudes)),
            'flow_magnitude_percentile_95': float(np.percentile(magnitudes, 95)),
            'flow_angle_variance_mean': float(np.mean(angles)),
            'flow_angle_variance_std': float(np.std(angles)),
            'face_flow_ratio_mean': float(np.mean(face_background_ratios)),
            'face_flow_ratio_std': float(np.std(face_background_ratios)),
            'background_consistency': float(min(background_consistency, 1.0))
        }
        
        return features
    
    def compute_motion_consistency(self, flow_sequence: List[np.ndarray]) -> float:
        """
        Mede consistência de movimento entre frames.
        
        Args:
            flow_sequence: Lista de mapas de optical flow
            
        Returns:
            Score de consistência [0, 1]
        """
        if len(flow_sequence) < 2:
            return 0.0
        
        # Calcular correlação de fluxo entre frames consecutivos
        correlations = []
        
        for i in range(len(flow_sequence) - 1):
            flow1 = flow_sequence[i].flatten()
            flow2 = flow_sequence[i + 1].flatten()
            
            if len(flow1) == 0 or len(flow2) == 0:
                continue
            
            # Correlação (com normalização)
            correlation = np.corrcoef(flow1, flow2)[0, 1]
            
            if not np.isnan(correlation):
                correlations.append(correlation)
        
        if len(correlations) == 0:
            return 0.0
        
        # Normalizar correlação para [0, 1]
        consistency = (np.mean(correlations) + 1) / 2  # Transforma [-1, 1] para [0, 1]
        
        return float(min(max(consistency, 0.0), 1.0))


if __name__ == "__main__":
    # Exemplo de uso
    analyzer = OpticalFlowAnalyzer(method='farneback')
    
    # Gerar frames aleatórios para teste
    frames = [np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(10)]
    landmarks = [np.random.randint(0, 640, (468, 2)) for _ in range(10)]
    
    features = analyzer.compute_optical_flow_features(frames, landmarks)
    
    print("Features de Optical Flow:")
    for key, value in features.items():
        print(f"  {key}: {value:.4f}")
