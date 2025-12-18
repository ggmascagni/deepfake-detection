"""
Módulo para cálculo de Jitter (variação temporal) de landmarks faciais.

Jitter mede a instabilidade do rosto entre frames consecutivos.

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import numpy as np
from typing import List, Dict, Tuple


class LandmarkJitter:
    """
    Calcula variação temporal (jitter) de landmarks faciais.
    
    Jitter é útil para detectar anomalias em deepfakes, pois faces
    falsas geralmente têm mais instabilidade entre frames.
    """
    
    def __init__(self):
        """Inicializa o calculador de jitter."""
        pass
    
    @staticmethod
    def _compute_landmark_displacement(landmarks1: np.ndarray, 
                                      landmarks2: np.ndarray) -> np.ndarray:
        """
        Calcula deslocamento entre dois frames de landmarks.
        
        Args:
            landmarks1: Landmarks do frame 1 (n_points, 2)
            landmarks2: Landmarks do frame 2 (n_points, 2)
            
        Returns:
            Array com deslocamentos euclidiana por ponto
        """
        if landmarks1.shape != landmarks2.shape:
            raise ValueError("Landmarks devem ter mesma forma")
        
        # Calcular distância euclidiana para cada ponto
        displacements = np.linalg.norm(landmarks2 - landmarks1, axis=1)
        
        return displacements
    
    def process_video_landmarks(self, landmarks_sequence: List[np.ndarray]) -> Dict:
        """
        Processa sequência de landmarks para extrair features de jitter.
        
        Args:
            landmarks_sequence: Lista de arrays de landmarks (n_frames, n_points, 2)
            
        Returns:
            Dicionário com features de jitter
        """
        # Filtrar frames inválidos
        valid_landmarks = [l for l in landmarks_sequence if l is not None]
        
        if len(valid_landmarks) < 2:
            # Retornar valores padrão se não há dados
            return {
                'jitter_mean': 0.0,
                'jitter_std': 0.0,
                'jitter_max': 0.0,
                'facial_stability': 0.0,
                'jitter_percentile_95': 0.0,
                'jitter_per_region': {}
            }
        
        # Calcular jitter entre frames consecutivos
        jitter_values = []
        
        for i in range(len(valid_landmarks) - 1):
            displacement = self._compute_landmark_displacement(
                valid_landmarks[i], 
                valid_landmarks[i + 1]
            )
            
            # Jitter = média dos deslocamentos dos pontos
            jitter = np.mean(displacement)
            jitter_values.append(jitter)
        
        jitter_values = np.array(jitter_values)
        
        # Calcular features
        features = {
            'jitter_mean': float(np.mean(jitter_values)),
            'jitter_std': float(np.std(jitter_values)),
            'jitter_max': float(np.max(jitter_values)),
            'jitter_min': float(np.min(jitter_values)),
            'jitter_percentile_95': float(np.percentile(jitter_values, 95)),
            'jitter_percentile_99': float(np.percentile(jitter_values, 99))
        }
        
        # Calcular estabilidade facial (inverso da variância)
        # Rosto estável = jitter baixo
        stability = 1.0 / (1.0 + np.var(jitter_values))
        features['facial_stability'] = float(stability)
        
        return features
    
    def compute_per_region_jitter(self, landmarks_sequence: List[np.ndarray],
                                 region_indices: Dict[str, List[int]]) -> Dict[str, Dict]:
        """
        Calcula jitter por região do rosto.
        
        Args:
            landmarks_sequence: Lista de arrays de landmarks
            region_indices: Dicionário {'região': [índices dos pontos]}
            
        Returns:
            Dicionário com jitter por região
        """
        valid_landmarks = [l for l in landmarks_sequence if l is not None]
        
        if len(valid_landmarks) < 2:
            return {region: {'jitter_mean': 0.0, 'jitter_std': 0.0} 
                   for region in region_indices}
        
        per_region = {}
        
        for region_name, indices in region_indices.items():
            region_jitter = []
            
            for i in range(len(valid_landmarks) - 1):
                # Extrair landmarks dessa região
                region_landmarks1 = valid_landmarks[i][indices]
                region_landmarks2 = valid_landmarks[i + 1][indices]
                
                # Calcular deslocamento
                displacement = self._compute_landmark_displacement(
                    region_landmarks1, 
                    region_landmarks2
                )
                
                jitter = np.mean(displacement)
                region_jitter.append(jitter)
            
            region_jitter = np.array(region_jitter)
            
            per_region[region_name] = {
                'jitter_mean': float(np.mean(region_jitter)),
                'jitter_std': float(np.std(region_jitter)),
                'jitter_max': float(np.max(region_jitter))
            }
        
        return per_region
    
    def compute_head_movement(self, landmarks_sequence: List[np.ndarray]) -> Dict:
        """
        Calcula movimento geral da cabeça usando landmarks de referência.
        
        Usa nariz e pontos de contorno para estimar movimento de cabeça.
        
        Args:
            landmarks_sequence: Lista de arrays de landmarks
            
        Returns:
            Dicionário com features de movimento de cabeça
        """
        valid_landmarks = [l for l in landmarks_sequence if l is not None]
        
        if len(valid_landmarks) < 2:
            return {
                'head_movement_mean': 0.0,
                'head_movement_std': 0.0,
                'head_movement_max': 0.0
            }
        
        # Usar nariz (índice 1) como ponto de referência
        nose_indices = [1, 2, 14]  # Nariz: ponta e base
        
        head_movements = []
        
        for i in range(len(valid_landmarks) - 1):
            # Calcular centro do nariz
            nose1 = np.mean(valid_landmarks[i][nose_indices], axis=0)
            nose2 = np.mean(valid_landmarks[i + 1][nose_indices], axis=0)
            
            # Deslocamento do nariz = movimento da cabeça aproximado
            head_movement = np.linalg.norm(nose2 - nose1)
            head_movements.append(head_movement)
        
        head_movements = np.array(head_movements)
        
        return {
            'head_movement_mean': float(np.mean(head_movements)),
            'head_movement_std': float(np.std(head_movements)),
            'head_movement_max': float(np.max(head_movements))
        }
    
    def compute_temporal_coherence(self, landmarks_sequence: List[np.ndarray],
                                  window_size: int = 5) -> float:
        """
        Calcula coerência temporal usando janelas de frames.
        
        Coerência alta = rosto se move suavemente (real)
        Coerência baixa = rosto pula entre posições (fake)
        
        Args:
            landmarks_sequence: Lista de arrays de landmarks
            window_size: Tamanho da janela para suavização
            
        Returns:
            Score de coerência temporal [0, 1]
        """
        valid_landmarks = [l for l in landmarks_sequence if l is not None]
        
        if len(valid_landmarks) < window_size:
            return 0.0
        
        # Calcular jitter em janelas
        window_jitters = []
        
        for i in range(len(valid_landmarks) - window_size):
            window = valid_landmarks[i:i+window_size]
            
            # Calcular variância do jitter nessa janela
            jitter_in_window = []
            for j in range(len(window) - 1):
                displacement = self._compute_landmark_displacement(window[j], window[j+1])
                jitter_in_window.append(np.mean(displacement))
            
            variance = np.var(jitter_in_window)
            window_jitters.append(variance)
        
        # Coerência = 1 / (1 + variância média)
        mean_variance = np.mean(window_jitters)
        coherence = 1.0 / (1.0 + mean_variance)
        
        return float(min(coherence, 1.0))


if __name__ == "__main__":
    # Exemplo de uso
    jitter_detector = LandmarkJitter()
    
    # Gerar dados aleatórios para teste
    landmarks_seq = [np.random.rand(468, 2) * 100 for _ in range(30)]
    
    features = jitter_detector.process_video_landmarks(landmarks_seq)
    
    print("Features de Jitter:")
    for key, value in features.items():
        print(f"  {key}: {value}")
