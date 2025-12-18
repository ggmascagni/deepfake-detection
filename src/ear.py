"""
Módulo para cálculo de Eye Aspect Ratio (EAR) e detecção de piscadas.

Referência: Tereza et al. (2015) - Real Time Eye Gaze Tracking by Detecting Corneal Reflections

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import numpy as np
from typing import List, Dict, Tuple


class EyeAspectRatio:
    """
    Calcula Eye Aspect Ratio (EAR) para detecção de piscadas.
    
    EAR = ||p2 - p6|| + ||p3 - p5|| / (2 * ||p1 - p4||)
    
    Onde p1-p6 são os pontos do olho em ordem específica.
    """
    
    # Índices dos pontos do olho (conforme MediaPipe)
    # LEFT_EYE = [33, 160, 158, 133, 153, 144]
    # RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    
    def __init__(self, ear_threshold: float = 0.18, 
                 blink_frames_threshold: int = 3):
        """
        Inicializa o detector de EAR.
        
        Args:
            ear_threshold: Threshold para considerar uma piscada
            blink_frames_threshold: Número mínimo de frames para confirmar piscada
        """
        self.ear_threshold = ear_threshold
        self.blink_frames_threshold = blink_frames_threshold
    
    @staticmethod
    def _distance(point1: np.ndarray, point2: np.ndarray) -> float:
        """
        Calcula distância euclidiana entre dois pontos.
        
        Args:
            point1: Primeiro ponto [x, y]
            point2: Segundo ponto [x, y]
            
        Returns:
            Distância
        """
        return np.linalg.norm(point1 - point2)
    
    def calculate_eye_aspect_ratio(self, eye_landmarks: np.ndarray) -> float:
        """
        Calcula EAR para um olho.
        
        Args:
            eye_landmarks: Landmarks do olho (6, 2) - array com 6 pontos
            
        Returns:
            Valor de EAR
        """
        if len(eye_landmarks) != 6:
            raise ValueError(f"Esperado 6 pontos, recebido {len(eye_landmarks)}")
        
        # Extrair pontos
        p1 = eye_landmarks[0]  # canto esquerdo
        p2 = eye_landmarks[1]  # pálpebra superior-esquerda
        p3 = eye_landmarks[2]  # pálpebra superior-direita
        p4 = eye_landmarks[3]  # canto direito
        p5 = eye_landmarks[4]  # pálpebra inferior-direita
        p6 = eye_landmarks[5]  # pálpebra inferior-esquerda
        
        # Calcular distâncias
        vertical_dist1 = self._distance(p2, p6)
        vertical_dist2 = self._distance(p3, p5)
        horizontal_dist = self._distance(p1, p4)
        
        # Calcular EAR
        if horizontal_dist == 0:
            return 0.0
        
        ear = (vertical_dist1 + vertical_dist2) / (2 * horizontal_dist)
        
        return float(ear)
    
    def process_video_landmarks(self, landmarks_sequence: List[np.ndarray],
                               left_eye_indices: List[int],
                               right_eye_indices: List[int]) -> Dict:
        """
        Processa sequência de frames para extrair features de EAR.
        
        Args:
            landmarks_sequence: Lista de arrays de landmarks (n_frames, 468, 2)
            left_eye_indices: Índices dos pontos do olho esquerdo
            right_eye_indices: Índices dos pontos do olho direito
            
        Returns:
            Dicionário com features de EAR
        """
        left_ears = []
        right_ears = []
        
        # Calcular EAR para cada frame
        for landmarks in landmarks_sequence:
            if landmarks is None:
                continue
            
            try:
                # Extrair landmarks dos olhos
                left_eye = landmarks[left_eye_indices]
                right_eye = landmarks[right_eye_indices]
                
                # Calcular EAR
                left_ear = self.calculate_eye_aspect_ratio(left_eye)
                right_ear = self.calculate_eye_aspect_ratio(right_eye)
                
                left_ears.append(left_ear)
                right_ears.append(right_ear)
            except Exception:
                continue
        
        if len(left_ears) == 0 or len(right_ears) == 0:
            # Retornar valores padrão se não houver detecção
            return {
                'ear_mean': 0.0,
                'ear_std': 0.0,
                'ear_min': 0.0,
                'ear_max': 0.0,
                'blinks_per_minute': 0.0
            }
        
        # Calcular EAR médio (ambos os olhos)
        all_ears = np.array(left_ears + right_ears)
        
        # Detectar piscadas
        blinks = self._detect_blinks(all_ears)
        
        # Extrair features
        features = {
            'ear_mean': float(np.mean(all_ears)),
            'ear_std': float(np.std(all_ears)),
            'ear_min': float(np.min(all_ears)),
            'ear_max': float(np.max(all_ears)),
            'blinks_count': int(blinks),
            'left_ear_mean': float(np.mean(left_ears)),
            'right_ear_mean': float(np.mean(right_ears)),
            'left_ear_std': float(np.std(left_ears)),
            'right_ear_std': float(np.std(right_ears))
        }
        
        return features
    
    def _detect_blinks(self, ear_sequence: np.ndarray) -> int:
        """
        Detecta piscadas a partir da sequência de EAR.
        
        Args:
            ear_sequence: Array com valores de EAR por frame
            
        Returns:
            Número de piscadas detectadas
        """
        blink_frames = (ear_sequence < self.ear_threshold).astype(int)
        
        # Contar transições de aberto para fechado
        blinks = 0
        in_blink = False
        
        for is_closed in blink_frames:
            if is_closed and not in_blink:
                blinks += 1
                in_blink = True
            elif not is_closed:
                in_blink = False
        
        return blinks
    
    def extract_blink_duration(self, ear_sequence: np.ndarray) -> List[int]:
        """
        Extrai duração de cada piscada em frames.
        
        Args:
            ear_sequence: Array com valores de EAR por frame
            
        Returns:
            Lista com duração de cada piscada em frames
        """
        blink_frames = (ear_sequence < self.ear_threshold).astype(int)
        
        durations = []
        current_duration = 0
        
        for is_closed in blink_frames:
            if is_closed:
                current_duration += 1
            else:
                if current_duration > 0:
                    durations.append(current_duration)
                    current_duration = 0
        
        if current_duration > 0:
            durations.append(current_duration)
        
        return durations
    
    def get_blinks_per_minute(self, blink_count: int, 
                            total_frames: int, fps: float) -> float:
        """
        Calcula número de piscadas por minuto.
        
        Args:
            blink_count: Número de piscadas
            total_frames: Total de frames
            fps: Frames por segundo do vídeo
            
        Returns:
            Piscadas por minuto
        """
        if fps <= 0 or total_frames <= 0:
            return 0.0
        
        duration_seconds = total_frames / fps
        duration_minutes = duration_seconds / 60.0
        
        if duration_minutes == 0:
            return 0.0
        
        return blink_count / duration_minutes


if __name__ == "__main__":
    # Exemplo de uso
    ear_detector = EyeAspectRatio(ear_threshold=0.18)
    
    # Teste com dados aleatórios
    dummy_eye = np.random.rand(6, 2) * 100
    ear = ear_detector.calculate_eye_aspect_ratio(dummy_eye)
    
    print(f"Teste EAR: {ear:.4f}")
