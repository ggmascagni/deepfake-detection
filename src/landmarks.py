"""
Módulo para detecção de landmarks faciais usando MediaPipe.

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Tuple, List


class FacialLandmarkDetector:
    """
    Detector de landmarks faciais usando MediaPipe Face Mesh.
    """
    
    # Índices de pontos importantes (conforme MediaPipe)
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    
    LEFT_EYEBROW_INDICES = [70, 63, 105, 66, 107]
    RIGHT_EYEBROW_INDICES = [336, 296, 334, 293, 300]
    
    MOUTH_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146]
    
    NOSE_TIP_INDEX = 1
    NOSE_BASE_INDEX = 2
    
    FACE_OUTLINE_INDICES = list(range(0, 17))
    
    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Inicializa o detector de landmarks.
        
        Args:
            min_detection_confidence: Confiança mínima para detecção
            min_tracking_confidence: Confiança mínima para rastreamento
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
    
    def detect_landmarks(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Detecta landmarks faciais em um frame.
        
        Args:
            frame: Frame BGR do OpenCV
            
        Returns:
            Array de landmarks (468, 2) com coordenadas (x, y) ou None
            se nenhum rosto for detectado
        """
        # Converter BGR para RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detectar landmarks
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        # Pegar o primeiro rosto detectado
        face_landmarks = results.multi_face_landmarks[0]
        
        # Converter para array (x, y)
        height, width, _ = frame.shape
        landmarks = []
        
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            landmarks.append([x, y])
        
        return np.array(landmarks, dtype=np.int32)
    
    def detect_landmarks_normalized(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Detecta landmarks com coordenadas normalizadas [0, 1].
        
        Args:
            frame: Frame BGR do OpenCV
            
        Returns:
            Array de landmarks (468, 2) com coordenadas normalizadas ou None
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        face_landmarks = results.multi_face_landmarks[0]
        landmarks = []
        
        for landmark in face_landmarks.landmark:
            landmarks.append([landmark.x, landmark.y])
        
        return np.array(landmarks, dtype=np.float32)
    
    def get_eyes_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrai landmarks dos olhos.
        
        Args:
            landmarks: Array de landmarks completo
            
        Returns:
            Tupla (left_eye, right_eye) com formato (6, 2)
        """
        left_eye = landmarks[self.LEFT_EYE_INDICES]
        right_eye = landmarks[self.RIGHT_EYE_INDICES]
        
        return left_eye, right_eye
    
    def get_mouth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extrai landmarks da boca.
        
        Args:
            landmarks: Array de landmarks completo
            
        Returns:
            Array com landmarks da boca
        """
        return landmarks[self.MOUTH_INDICES]
    
    def get_eyebrow_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrai landmarks das sobrancelhas.
        
        Args:
            landmarks: Array de landmarks completo
            
        Returns:
            Tupla (left_eyebrow, right_eyebrow)
        """
        left_eyebrow = landmarks[self.LEFT_EYEBROW_INDICES]
        right_eyebrow = landmarks[self.RIGHT_EYEBROW_INDICES]
        
        return left_eyebrow, right_eyebrow
    
    def get_nose_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrai landmarks do nariz.
        
        Args:
            landmarks: Array de landmarks completo
            
        Returns:
            Tupla (nose_tip, nose_base)
        """
        nose_tip = landmarks[self.NOSE_TIP_INDEX:self.NOSE_TIP_INDEX+1]
        nose_base = landmarks[self.NOSE_BASE_INDEX:self.NOSE_BASE_INDEX+1]
        
        return nose_tip, nose_base
    
    def get_face_outline(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extrai landmarks do contorno do rosto.
        
        Args:
            landmarks: Array de landmarks completo
            
        Returns:
            Array com contorno do rosto
        """
        return landmarks[self.FACE_OUTLINE_INDICES]
    
    def draw_landmarks(self, frame: np.ndarray, 
                      landmarks: np.ndarray,
                      color: Tuple[int, int, int] = (0, 255, 0),
                      radius: int = 2) -> np.ndarray:
        """
        Desenha landmarks no frame.
        
        Args:
            frame: Frame original
            landmarks: Array de landmarks
            color: Cor BGR (padrão: verde)
            radius: Raio dos círculos
            
        Returns:
            Frame com landmarks desenhados
        """
        frame_copy = frame.copy()
        
        for (x, y) in landmarks:
            cv2.circle(frame_copy, (int(x), int(y)), radius, color, -1)
        
        return frame_copy
    
    def draw_face_mesh(self, frame: np.ndarray, 
                      landmarks: np.ndarray) -> np.ndarray:
        """
        Desenha malha facial conectando os landmarks.
        
        Args:
            frame: Frame original
            landmarks: Array de landmarks
            
        Returns:
            Frame com malha desenhada
        """
        frame_copy = frame.copy()
        
        # Desenhar contorno do rosto
        face_outline = self.get_face_outline(landmarks)
        for i in range(len(face_outline) - 1):
            pt1 = tuple(face_outline[i])
            pt2 = tuple(face_outline[i + 1])
            cv2.line(frame_copy, pt1, pt2, (0, 255, 0), 1)
        
        # Desenhar contorno dos olhos
        left_eye, right_eye = self.get_eyes_landmarks(landmarks)
        for eye in [left_eye, right_eye]:
            for i in range(len(eye)):
                pt1 = tuple(eye[i])
                pt2 = tuple(eye[(i + 1) % len(eye)])
                cv2.line(frame_copy, pt1, pt2, (255, 0, 0), 1)
        
        # Desenhar contorno da boca
        mouth = self.get_mouth_landmarks(landmarks)
        for i in range(len(mouth)):
            pt1 = tuple(mouth[i])
            pt2 = tuple(mouth[(i + 1) % len(mouth)])
            cv2.line(frame_copy, pt1, pt2, (0, 0, 255), 1)
        
        return frame_copy
    
    def is_detection_valid(self, landmarks: Optional[np.ndarray]) -> bool:
        """
        Verifica se a detecção é válida.
        
        Args:
            landmarks: Array de landmarks ou None
            
        Returns:
            True se landmarks foram detectados
        """
        return landmarks is not None and len(landmarks) == 468
    
    def close(self) -> None:
        """Fecha o detector."""
        self.face_mesh.close()
    
    def __del__(self):
        """Destrutor."""
        self.close()


if __name__ == "__main__":
    # Exemplo de uso
    import argparse
    
    parser = argparse.ArgumentParser(description="Teste do detector de landmarks")
    parser.add_argument("video_path", help="Caminho do vídeo")
    args = parser.parse_args()
    
    from video_loader import VideoLoader
    
    try:
        detector = FacialLandmarkDetector()
        loader = VideoLoader(args.video_path)
        
        print(f"Processando: {args.video_path}")
        
        frame_count = 0
        success_count = 0
        
        for frame_num, frame in loader:
            landmarks = detector.detect_landmarks(frame)
            
            if landmarks is not None:
                success_count += 1
                
                if frame_count == 0:
                    frame_with_landmarks = detector.draw_face_mesh(frame, landmarks)
                    cv2.imshow("Landmarks", frame_with_landmarks)
                    cv2.waitKey(1)
            
            frame_count += 1
            
            if frame_count >= 10:
                break
        
        print(f"Detecção bem-sucedida em {success_count}/{frame_count} frames")
        
        detector.close()
        loader.close()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Erro: {e}")
