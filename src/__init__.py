"""
Pacote src - Módulos de detecção de deepfakes.

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

from .utils import setup_logging, get_video_properties, euclidean_distance
from .video_loader import VideoLoader
from .landmarks import FacialLandmarkDetector
from .ear import EyeAspectRatio
from .jitter import LandmarkJitter
from .optical_flow import OpticalFlowAnalyzer
from .feature_extractor import FeatureExtractor
from .classifier import ThresholdClassifier, MLClassifier

__version__ = '1.0.0'
__author__ = 'Projeto Acadêmico UNIFESP'

__all__ = [
    'setup_logging',
    'get_video_properties',
    'euclidean_distance',
    'VideoLoader',
    'FacialLandmarkDetector',
    'EyeAspectRatio',
    'LandmarkJitter',
    'OpticalFlowAnalyzer',
    'FeatureExtractor',
    'ThresholdClassifier',
    'MLClassifier'
]
