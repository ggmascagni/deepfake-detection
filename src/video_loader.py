"""
Módulo para leitura de vídeos e extração de frames.

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import cv2
import numpy as np
from typing import Generator, Tuple, Optional
from pathlib import Path


class VideoLoader:
    """
    Classe para carregar e processar vídeos.
    """
    
    def __init__(self, video_path: str):
        """
        Inicializa VideoLoader.
        
        Args:
            video_path: Caminho do vídeo
            
        Raises:
            ValueError: Se o vídeo não puder ser aberto
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")
        
        # Obter propriedades
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.frame_count / self.fps if self.fps > 0 else 0
    
    def __iter__(self):
        """Torna a classe iterável para leitura de frames."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return self
    
    def __next__(self) -> Tuple[int, np.ndarray]:
        """
        Retorna próximo frame.
        
        Returns:
            Tupla (frame_number, frame)
            
        Raises:
            StopIteration: Quando não há mais frames
        """
        ret, frame = self.cap.read()
        
        if not ret:
            raise StopIteration
        
        frame_number = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        return frame_number, frame
    
    def get_frame(self, frame_number: int) -> np.ndarray:
        """
        Obtém um frame específico.
        
        Args:
            frame_number: Número do frame (0-indexed)
            
        Returns:
            Frame como array NumPy
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        
        if not ret:
            raise ValueError(f"Não foi possível ler frame {frame_number}")
        
        return frame
    
    def get_frames_range(self, start: int, end: int) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Gera frames em um intervalo.
        
        Args:
            start: Frame inicial (inclusive)
            end: Frame final (exclusive)
            
        Yields:
            Tupla (frame_number, frame)
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        
        for frame_num in range(start, min(end, self.frame_count)):
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame_num, frame
    
    def extract_frames_step(self, step: int = 1) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Extrai frames com um passo definido.
        
        Args:
            step: Passo (ex: 2 = a cada 2 frames)
            
        Yields:
            Tupla (frame_number, frame)
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        frame_number = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            if frame_number % step == 0:
                yield frame_number, frame
            
            frame_number += 1
    
    def get_all_frames(self) -> np.ndarray:
        """
        Carrega todos os frames do vídeo em memória.
        
        ⚠️  Use com cuidado para vídeos pequenos!
        
        Returns:
            Array de frames (frame_count, height, width, 3)
        """
        frames = []
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            frames.append(frame)
        
        return np.array(frames)
    
    def resize_frames(self, width: int, height: int) -> None:
        """
        Define altura e largura para redimensionamento automático.
        
        Args:
            width: Nova largura
            height: Nova altura
        """
        self.target_width = width
        self.target_height = height
    
    def close(self) -> None:
        """Fecha o vídeo."""
        self.cap.release()
    
    def __del__(self):
        """Destrutor para liberar recurso."""
        self.close()


def load_video_frames(video_path: str, max_frames: Optional[int] = None) -> np.ndarray:
    """
    Função auxiliar para carregar todos os frames de um vídeo.
    
    Args:
        video_path: Caminho do vídeo
        max_frames: Número máximo de frames a carregar (None = todos)
        
    Returns:
        Array de frames (n_frames, height, width, 3)
    """
    loader = VideoLoader(video_path)
    frames = []
    
    for frame_num, frame in loader:
        frames.append(frame)
        if max_frames and len(frames) >= max_frames:
            break
    
    loader.close()
    
    return np.array(frames)


if __name__ == "__main__":
    # Exemplo de uso
    import argparse
    
    parser = argparse.ArgumentParser(description="Teste do VideoLoader")
    parser.add_argument("video_path", help="Caminho do vídeo")
    args = parser.parse_args()
    
    try:
        loader = VideoLoader(args.video_path)
        print(f"Vídeo: {args.video_path}")
        print(f"FPS: {loader.fps}")
        print(f"Total de frames: {loader.frame_count}")
        print(f"Resolução: {loader.width}x{loader.height}")
        print(f"Duração: {loader.duration:.2f}s")
    except Exception as e:
        print(f"Erro: {e}")
