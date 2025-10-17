"""
Калькулятор метрик для классификации.
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support, 
    confusion_matrix,
    classification_report
)
from loguru import logger


class ClassificationMetricsCalculator:
    """Калькулятор метрик для классификации"""
    
    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        """Сбрасывает накопленные метрики"""
        self.all_predictions = []
        self.all_targets = []
        self.all_probabilities = []
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor, probabilities: Optional[torch.Tensor] = None):
        """Обновляет накопленные метрики"""
        # Конвертируем в numpy
        preds = predictions.cpu().numpy()
        targets = targets.cpu().numpy()
        
        self.all_predictions.extend(preds)
        self.all_targets.extend(targets)
        
        if probabilities is not None:
            probs = probabilities.cpu().numpy()
            self.all_probabilities.extend(probs)
    
    def compute_metrics(self) -> Dict[str, float]:
        """Вычисляет все метрики"""
        if not self.all_predictions:
            return {}
        
        predictions = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        
        # Основные метрики
        accuracy = accuracy_score(targets, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            targets, predictions, average='weighted', zero_division=0
        )
        
        # Метрики по классам
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            targets, predictions, average=None, zero_division=0
        )
        
        # Матрица ошибок
        cm = confusion_matrix(targets, predictions)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'support': support
        }
        
        return metrics
    
    def get_classification_report(self) -> str:
        """Возвращает детальный отчет по классификации"""
        if not self.all_predictions:
            return "Нет данных для отчета"
        
        predictions = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        
        return classification_report(
            targets, predictions, 
            target_names=self.class_names,
            zero_division=0
        )

