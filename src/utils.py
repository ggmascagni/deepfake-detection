"""
Módulo de funções auxiliares para o projeto de detecção de deepfakes.

Autores: Projeto Acadêmico UNIFESP
Data: 2025
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any
import json
import logging


# Configurar logging
def setup_logging(log_file: str = "deepfake_detection.log") -> logging.Logger:
    """
    Configura logging para o projeto.
    
    Args:
        log_file: Caminho do arquivo de log
        
    Returns:
        Logger configurado
    """
    logger = logging.getLogger("deepfake_detection")
    logger.setLevel(logging.DEBUG)
    
    # Handler para arquivo
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    
    # Handler para console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formato
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def get_video_properties(video_path: str) -> Dict[str, Any]:
    """
    Extrai propriedades básicas de um vídeo.
    
    Args:
        video_path: Caminho do vídeo
        
    Returns:
        Dicionário com propriedades (fps, frame_count, width, height, duration)
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        'fps': fps,
        'frame_count': frame_count,
        'width': width,
        'height': height,
        'duration': duration
    }


def euclidean_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """
    Calcula distância euclidiana entre dois pontos.
    
    Args:
        point1: Primeiro ponto [x, y]
        point2: Segundo ponto [x, y]
        
    Returns:
        Distância euclidiana
    """
    return np.sqrt(np.sum((point1 - point2) ** 2))


def distance_ratio(p1: np.ndarray, p2: np.ndarray, 
                  p3: np.ndarray, p4: np.ndarray) -> float:
    """
    Calcula razão de distâncias: ||p1-p2|| / ||p3-p4||.
    
    Útil para calcular ratios como EAR (Eye Aspect Ratio).
    
    Args:
        p1, p2, p3, p4: Pontos [x, y]
        
    Returns:
        Razão entre distâncias
    """
    dist1 = euclidean_distance(p1, p2)
    dist2 = euclidean_distance(p3, p4)
    
    if dist2 == 0:
        return 0.0
    
    return dist1 / dist2


def get_face_bounding_box(landmarks: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Calcula caixa delimitadora do rosto a partir de landmarks.
    
    Args:
        landmarks: Array de landmarks faciais (n_points, 2)
        
    Returns:
        Tupla (x_min, y_min, x_max, y_max)
    """
    x_min = int(np.min(landmarks[:, 0]))
    y_min = int(np.min(landmarks[:, 1]))
    x_max = int(np.max(landmarks[:, 0]))
    y_max = int(np.max(landmarks[:, 1]))
    
    return x_min, y_min, x_max, y_max


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normaliza landmarks para intervalo [0, 1].
    
    Args:
        landmarks: Array de landmarks (n_points, 2)
        
    Returns:
        Landmarks normalizados
    """
    x_min = np.min(landmarks[:, 0])
    y_min = np.min(landmarks[:, 1])
    x_max = np.max(landmarks[:, 0])
    y_max = np.max(landmarks[:, 1])
    
    width = x_max - x_min if x_max > x_min else 1
    height = y_max - y_min if y_max > y_min else 1
    
    normalized = landmarks.copy()
    normalized[:, 0] = (landmarks[:, 0] - x_min) / width
    normalized[:, 1] = (landmarks[:, 1] - y_min) / height
    
    return normalized


def save_json(data: Dict, filepath: str) -> None:
    """
    Salva dados em arquivo JSON.
    
    Args:
        data: Dados a salvar
        filepath: Caminho do arquivo
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str) -> Dict:
    """
    Carrega dados de arquivo JSON.
    
    Args:
        filepath: Caminho do arquivo
        
    Returns:
        Dados carregados
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def smooth_landmarks(landmarks_sequence: List[np.ndarray], 
                    window_size: int = 5) -> List[np.ndarray]:
    """
    Suaviza sequência de landmarks usando média móvel.
    
    Args:
        landmarks_sequence: Lista de landmarks por frame
        window_size: Tamanho da janela de suavização
        
    Returns:
        Landmarks suavizados
    """
    smoothed = []
    half_window = window_size // 2
    
    for i in range(len(landmarks_sequence)):
        start = max(0, i - half_window)
        end = min(len(landmarks_sequence), i + half_window + 1)
        
        window = landmarks_sequence[start:end]
        avg_landmarks = np.mean(window, axis=0)
        smoothed.append(avg_landmarks)
    
    return smoothed


def create_results_structure(base_path: str = "results") -> Dict[str, str]:
    """
    Cria estrutura de diretórios para resultados.
    
    Args:
        base_path: Caminho base para resultados
        
    Returns:
        Dicionário com caminhos dos diretórios
    """
    paths = {
        'tables': Path(base_path) / 'tables',
        'figures': Path(base_path) / 'figures',
        'features': Path(base_path) / 'features',
        'models': Path(base_path) / 'models'
    }
    
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    
    return {k: str(v) for k, v in paths.items()}


def get_files_with_extension(directory: str, extension: str) -> List[str]:
    """
    Lista arquivos com extensão específica em um diretório.
    
    Args:
        directory: Caminho do diretório
        extension: Extensão desejada (ex: '.mp4')
        
    Returns:
        Lista de caminhos dos arquivos
    """
    path = Path(directory)
    if not path.exists():
        return []
    
    return [str(f) for f in path.glob(f'*{extension}')]


if __name__ == "__main__":
    logger = setup_logging()
    logger.info("Módulo utils carregado com sucesso")
