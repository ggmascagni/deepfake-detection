"""
Módulo para classificação de deepfakes usando threshold e ML.

Autor: Projeto Acadêmico UNIFESP
Data: 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from pathlib import Path
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

from utils import setup_logging, save_json


class ThresholdClassifier:
    """
    Classificador baseado em thresholds.
    
    Combina os três métodos (EAR, Jitter, Optical Flow) usando
    votação majoritária.
    """
    
    def __init__(self, logger=None):
        """
        Inicializa o classificador de threshold.
        
        Args:
            logger: Logger para mensagens
        """
        self.logger = logger or setup_logging()
        
        # Thresholds para cada método (tunable)
        self.thresholds = {
            'ear': {
                'blinks_count_threshold': 5,  # Poucos piscadas = fake
            },
            'jitter': {
                'jitter_mean_threshold': 2.0,  # Jitter alto = fake
                'temporal_coherence_threshold': 0.6  # Coerência baixa = fake
            },
            'flow': {
                'background_consistency_threshold': 0.5  # Inconsistência = fake
            }
        }
    
    def predict(self, features: Dict) -> Tuple[str, float]:
        """
        Classifica um vídeo baseado em features.
        
        Args:
            features: Dicionário de features extraídas
            
        Returns:
            Tupla (classe, confiança)
        """
        votes = {'real': 0, 'fake': 0}
        
        # Voto 1: EAR
        ear_vote = self._ear_vote(features)
        votes[ear_vote] += 1
        
        # Voto 2: Jitter
        jitter_vote = self._jitter_vote(features)
        votes[jitter_vote] += 1
        
        # Voto 3: Optical Flow
        flow_vote = self._flow_vote(features)
        votes[flow_vote] += 1
        
        # Maioria
        if votes['fake'] > votes['real']:
            prediction = 'fake'
        else:
            prediction = 'real'
        
        # Confiança = razão do voto vencedor
        total_votes = sum(votes.values())
        confidence = votes[prediction] / total_votes if total_votes > 0 else 0.5
        
        return prediction, confidence
    
    def _ear_vote(self, features: Dict) -> str:
        """Voto baseado em EAR."""
        blinks = features.get('ear_blinks_count', 0)
        
        # Poucos piscadas (< threshold) = fake
        if blinks < self.thresholds['ear']['blinks_count_threshold']:
            return 'fake'
        else:
            return 'real'
    
    def _jitter_vote(self, features: Dict) -> str:
        """Voto baseado em Jitter."""
        jitter_mean = features.get('jitter_mean', 0)
        temporal_coherence = features.get('temporal_coherence', 0)
        
        # Jitter alto = fake
        if jitter_mean > self.thresholds['jitter']['jitter_mean_threshold']:
            return 'fake'
        
        # Coerência temporal baixa = fake
        if temporal_coherence < self.thresholds['jitter']['temporal_coherence_threshold']:
            return 'fake'
        
        return 'real'
    
    def _flow_vote(self, features: Dict) -> str:
        """Voto baseado em Optical Flow."""
        bg_consistency = features.get('background_consistency', 0)
        
        # Inconsistência de fundo = fake
        if bg_consistency < self.thresholds['flow']['background_consistency_threshold']:
            return 'fake'
        
        return 'real'
    
    def set_thresholds(self, ear_threshold: int = 5,
                      jitter_threshold: float = 2.0,
                      coherence_threshold: float = 0.6,
                      consistency_threshold: float = 0.5) -> None:
        """
        Define novos thresholds.
        
        Args:
            ear_threshold: Threshold para blinks
            jitter_threshold: Threshold para jitter
            coherence_threshold: Threshold para coerência temporal
            consistency_threshold: Threshold para consistência de fundo
        """
        self.thresholds['ear']['blinks_count_threshold'] = ear_threshold
        self.thresholds['jitter']['jitter_mean_threshold'] = jitter_threshold
        self.thresholds['jitter']['temporal_coherence_threshold'] = coherence_threshold
        self.thresholds['flow']['background_consistency_threshold'] = consistency_threshold


class MLClassifier:
    """
    Classificador de Machine Learning (Random Forest ou SVM).
    """
    
    def __init__(self, model_type: str = 'random_forest', logger=None):
        """
        Inicializa o classificador ML.
        
        Args:
            model_type: 'random_forest' ou 'svm'
            logger: Logger
        """
        self.logger = logger or setup_logging()
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Inicializa o modelo."""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            )
        else:
            raise ValueError(f"Tipo de modelo desconhecido: {self.model_type}")
    
    def train(self, df: pd.DataFrame, feature_columns: List[str],
             cv_folds: int = 5) -> Dict:
        """
        Treina o classificador com validação cruzada.
        
        Args:
            df: DataFrame com features e labels
            feature_columns: Nomes das colunas de features
            cv_folds: Número de folds para CV
            
        Returns:
            Dicionário com resultados de CV
        """
        # Preparar dados
        X = df[feature_columns].values
        y = (df['label'] == 'fake').astype(int).values
        
        self.feature_names = feature_columns
        
        # Normalizar
        X_scaled = self.scaler.fit_transform(X)
        
        # Validação cruzada
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        cv_results = {
            'accuracy_scores': [],
            'precision_scores': [],
            'recall_scores': [],
            'f1_scores': [],
            'roc_auc_scores': []
        }
        
        for train_idx, val_idx in skf.split(X_scaled, y):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Treinar
            self.model.fit(X_train, y_train)
            
            # Predizer
            y_pred = self.model.predict(X_val)
            y_proba = self.model.predict_proba(X_val)[:, 1]
            
            # Calcular métricas
            cv_results['accuracy_scores'].append(accuracy_score(y_val, y_pred))
            cv_results['precision_scores'].append(precision_score(y_val, y_pred, zero_division=0))
            cv_results['recall_scores'].append(recall_score(y_val, y_pred, zero_division=0))
            cv_results['f1_scores'].append(f1_score(y_val, y_pred, zero_division=0))
            cv_results['roc_auc_scores'].append(roc_auc_score(y_val, y_proba))
        
        # Treinar modelo final com todos os dados
        self.model.fit(X_scaled, y)
        
        # Consolidar resultados
        summary = {
            'accuracy_mean': float(np.mean(cv_results['accuracy_scores'])),
            'accuracy_std': float(np.std(cv_results['accuracy_scores'])),
            'precision_mean': float(np.mean(cv_results['precision_scores'])),
            'precision_std': float(np.std(cv_results['precision_scores'])),
            'recall_mean': float(np.mean(cv_results['recall_scores'])),
            'recall_std': float(np.std(cv_results['recall_scores'])),
            'f1_mean': float(np.mean(cv_results['f1_scores'])),
            'f1_std': float(np.std(cv_results['f1_scores'])),
            'roc_auc_mean': float(np.mean(cv_results['roc_auc_scores'])),
            'roc_auc_std': float(np.std(cv_results['roc_auc_scores']))
        }
        
        self.logger.info(f"Treinamento concluído ({self.model_type})")
        self.logger.info(f"  Acurácia: {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}")
        self.logger.info(f"  Precisão: {summary['precision_mean']:.4f} ± {summary['precision_std']:.4f}")
        self.logger.info(f"  Recall: {summary['recall_mean']:.4f} ± {summary['recall_std']:.4f}")
        self.logger.info(f"  F1-score: {summary['f1_mean']:.4f} ± {summary['f1_std']:.4f}")
        
        return summary
    
    def predict(self, features: Dict) -> Tuple[str, float]:
        """
        Prediz classe para um conjunto de features.
        
        Args:
            features: Dicionário de features
            
        Returns:
            Tupla (classe, probabilidade)
        """
        if self.model is None:
            raise ValueError("Modelo não foi treinado")
        
        if self.feature_names is None:
            raise ValueError("Feature names não definidos")
        
        # Extrair valores na ordem correta
        x = np.array([[features.get(col, 0) for col in self.feature_names]])
        
        # Normalizar
        x_scaled = self.scaler.transform(x)
        
        # Predizer
        y_pred = self.model.predict(x_scaled)[0]
        y_proba = self.model.predict_proba(x_scaled)[0]
        
        # Mapear para classe
        class_name = 'fake' if y_pred == 1 else 'real'
        probability = y_proba[y_pred]
        
        return class_name, float(probability)
    
    def predict_batch(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prediz para múltiplas instâncias.
        
        Args:
            df: DataFrame com features
            
        Returns:
            Tupla (predições, probabilidades)
        """
        X = df[self.feature_names].values
        X_scaled = self.scaler.transform(X)
        
        y_pred = self.model.predict(X_scaled)
        y_proba = self.model.predict_proba(X_scaled)[:, 1]
        
        return y_pred, y_proba
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Retorna importância das features (para Random Forest).
        
        Returns:
            DataFrame com importância
        """
        if self.model_type != 'random_forest':
            raise ValueError("Feature importance só disponível para Random Forest")
        
        importances = self.model.feature_importances_
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return df
    
    def save_model(self, filepath: str) -> None:
        """
        Salva modelo em arquivo.
        
        Args:
            filepath: Caminho do arquivo
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'model_type': self.model_type
            }, f)
        
        self.logger.info(f"Modelo salvo em {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Carrega modelo de arquivo.
        
        Args:
            filepath: Caminho do arquivo
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.model_type = data['model_type']
        
        self.logger.info(f"Modelo carregado de {filepath}")


if __name__ == "__main__":
    # Exemplo de uso
    logger = setup_logging()
    
    # Threshold classifier
    threshold_clf = ThresholdClassifier(logger=logger)
    print("Threshold Classifier criado")
    
    # ML classifier
    ml_clf = MLClassifier(model_type='random_forest', logger=logger)
    print("ML Classifier criado")
