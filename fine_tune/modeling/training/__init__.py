"""
Модуль обучения моделей.

Содержит тренеры, утилиты обучения и CLI интерфейсы.
"""

from .trainer import ModelTrainer
from .training_utils import train_single_model

__all__ = [
    "ModelTrainer",
    "train_single_model",
]











